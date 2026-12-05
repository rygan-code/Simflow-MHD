use crate::case_directory::write_case_directory_bundle;
use crate::model::CaseBundle;
use std::process::{Child, Command, ExitStatus};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

pub(crate) fn exit_status_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    -1
}

struct OutputCompletion {
    state: Arc<(Mutex<usize>, Condvar)>,
}

impl OutputCompletion {
    fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(0), Condvar::new())),
        }
    }

    fn register(&self) -> OutputDrainGuard {
        if let Ok(mut remaining) = self.state.0.lock() {
            *remaining += 1;
        }
        OutputDrainGuard {
            state: Arc::clone(&self.state),
        }
    }

    fn remaining(&self) -> usize {
        self.state.0.lock().map(|guard| *guard).unwrap_or(0)
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut remaining) = self.state.0.lock() else {
            return true;
        };
        while *remaining > 0 {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if left.is_zero() {
                return false;
            }
            let (next, result) = match self.state.1.wait_timeout(remaining, left) {
                Ok(pair) => pair,
                Err(_) => return true,
            };
            remaining = next;
            if *remaining > 0 && result.timed_out() {
                return false;
            }
        }
        true
    }
}

struct OutputDrainGuard {
    state: Arc<(Mutex<usize>, Condvar)>,
}

impl Drop for OutputDrainGuard {
    fn drop(&mut self) {
        if let Ok(mut remaining) = self.state.0.lock() {
            *remaining = remaining.saturating_sub(1);
            self.state.1.notify_all();
        }
    }
}

pub(crate) struct OutputDrain {
    completion: OutputCompletion,
    handles: Vec<thread::JoinHandle<()>>,
}

impl OutputDrain {
    pub(crate) fn new() -> Self {
        Self {
            completion: OutputCompletion::new(),
            handles: Vec::new(),
        }
    }

    pub(crate) fn push_stream<F>(&mut self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let guard = self.completion.register();
        self.handles.push(thread::spawn(move || {
            let _guard = guard;
            task();
        }));
    }

    pub(crate) fn wait_timeout(&self, timeout: Duration) -> bool {
        self.completion.wait_timeout(timeout)
    }

    pub(crate) fn finish(self) {
        if self.completion.remaining() == 0 {
            for handle in self.handles {
                let _ = handle.join();
            }
        }
    }
}

pub fn validation_case_dir(bundle: &CaseBundle) -> Result<TempDir, String> {
    let dir = tempfile::Builder::new()
        .prefix("simflow-workbench-validation-")
        .tempdir()
        .map_err(|error| error.to_string())?;
    write_case_directory_bundle(dir.path(), bundle)?;
    Ok(dir)
}

pub struct ManagedChild {
    pub child: Child,
    #[cfg(windows)]
    pub job: Option<WindowsJobObject>,
}

#[cfg(any(not(windows), test))]
pub fn configure_solver_process(command: &mut Command) {
    configure_hidden_process(command);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
}

#[cfg(windows)]
#[repr(C)]
struct ThreadEntry32 {
    dw_size: u32,
    cnt_usage: u32,
    th32_thread_id: u32,
    th32_owner_process_id: u32,
    tp_base_pri: i32,
    tp_delta_pri: i32,
    dw_flags: u32,
}

#[cfg(windows)]
fn resume_process_threads(pid: u32) -> Result<(), String> {
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> isize;
        fn Thread32First(h_snapshot: isize, lpte: *mut ThreadEntry32) -> i32;
        fn Thread32Next(h_snapshot: isize, lpte: *mut ThreadEntry32) -> i32;
        fn OpenThread(dw_desired_access: u32, b_inherit_handle: i32, dw_thread_id: u32) -> isize;
        fn ResumeThread(h_thread: isize) -> u32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(format!(
            "failed to snapshot threads for solver process {pid}: {}",
            std::io::Error::last_os_error()
        ));
    }

    let mut entry = ThreadEntry32 {
        dw_size: std::mem::size_of::<ThreadEntry32>() as u32,
        cnt_usage: 0,
        th32_thread_id: 0,
        th32_owner_process_id: 0,
        tp_base_pri: 0,
        tp_delta_pri: 0,
        dw_flags: 0,
    };

    let mut resumed = 0usize;
    let mut resume_err: Option<String> = None;

    if unsafe { Thread32First(snapshot, &mut entry) } != 0 {
        loop {
            if entry.dw_size >= std::mem::size_of::<ThreadEntry32>() as u32
                && entry.th32_owner_process_id == pid
            {
                let thread_handle =
                    unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32_thread_id) };
                if thread_handle == 0 || thread_handle == INVALID_HANDLE_VALUE {
                    resume_err = Some(format!(
                        "failed to open thread {} of solver process {pid}: {}",
                        entry.th32_thread_id,
                        std::io::Error::last_os_error()
                    ));
                    break;
                }
                let prev = unsafe { ResumeThread(thread_handle) };
                let last_err = if prev == u32::MAX {
                    Some(std::io::Error::last_os_error().to_string())
                } else {
                    None
                };
                unsafe {
                    CloseHandle(thread_handle);
                }
                if let Some(err) = last_err {
                    resume_err = Some(format!(
                        "failed to resume thread {} of solver process {pid}: {err}",
                        entry.th32_thread_id
                    ));
                    break;
                }
                resumed += 1;
            }
            entry.dw_size = std::mem::size_of::<ThreadEntry32>() as u32;
            if unsafe { Thread32Next(snapshot, &mut entry) } == 0 {
                break;
            }
        }
    }

    unsafe {
        CloseHandle(snapshot);
    }

    if let Some(err) = resume_err {
        return Err(err);
    }
    if resumed == 0 {
        return Err(format!("no threads found to resume for solver process {pid}"));
    }
    Ok(())
}

#[cfg(windows)]
pub fn spawn_solver_process(command: &mut Command) -> Result<ManagedChild, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_SUSPENDED: u32 = 0x0000_0004;

    command.creation_flags(CREATE_NO_WINDOW | CREATE_SUSPENDED);
    let mut child = command
        .spawn()
        .map_err(|error| format!("failed to start solver: {error}"))?;
    let job = attach_process_job(&child);
    if let Err(err) = resume_process_threads(child.id()) {
        let _ = terminate_managed_process(&mut child, job.as_ref());
        return Err(err);
    }
    Ok(ManagedChild { child, job })
}

#[cfg(not(windows))]
pub fn spawn_solver_process(command: &mut Command) -> Result<ManagedChild, String> {
    configure_solver_process(command);
    let child = command
        .spawn()
        .map_err(|error| format!("failed to start solver: {error}"))?;
    Ok(ManagedChild { child })
}

#[cfg(windows)]
pub fn configure_hidden_process(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    command.creation_flags(0x08000000);
}

#[cfg(not(windows))]
pub fn configure_hidden_process(_: &mut Command) {}

#[cfg(windows)]
pub struct WindowsJobObject(isize);

#[cfg(windows)]
unsafe impl Send for WindowsJobObject {}

#[cfg(windows)]
impl Drop for WindowsJobObject {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn CloseHandle(h_object: isize) -> i32;
        }
        if self.0 != 0 && self.0 != -1 {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

#[cfg(windows)]
#[repr(C)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[cfg(windows)]
#[repr(C)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[cfg(windows)]
#[repr(C)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[cfg(windows)]
impl WindowsJobObject {
    pub fn create_kill_on_close() -> Option<Self> {
        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateJobObjectW(
                lp_job_attributes: *const std::ffi::c_void,
                lp_name: *const u16,
            ) -> isize;
            fn SetInformationJobObject(
                h_job: isize,
                job_object_information_class: u32,
                lp_job_object_information: *const std::ffi::c_void,
                cb_job_object_information_length: u32,
            ) -> i32;
            fn CloseHandle(h_object: isize) -> i32;
        }

        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle == 0 || handle == -1 {
            return None;
        }

        let mut info: JobObjectExtendedLimitInformation = unsafe { std::mem::zeroed() };
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&info as *const JobObjectExtendedLimitInformation).cast::<std::ffi::c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }
        Some(Self(handle))
    }

    pub fn assign_child(&self, child: &Child) -> Result<(), String> {
        use std::os::windows::io::AsRawHandle;

        #[link(name = "kernel32")]
        extern "system" {
            fn AssignProcessToJobObject(h_job: isize, h_process: isize) -> i32;
        }

        let process_handle = child.as_raw_handle() as isize;
        if unsafe { AssignProcessToJobObject(self.0, process_handle) } == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(())
    }

    pub fn terminate(&self) -> Result<(), String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn TerminateJobObject(h_job: isize, u_exit_code: u32) -> i32;
        }

        if unsafe { TerminateJobObject(self.0, 1) } == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(())
    }
}

#[cfg(windows)]
pub fn attach_process_job(child: &Child) -> Option<WindowsJobObject> {
    let job = WindowsJobObject::create_kill_on_close()?;
    job.assign_child(child).ok()?;
    Some(job)
}

#[cfg(windows)]
pub fn terminate_managed_process(
    child: &mut Child,
    job: Option<&WindowsJobObject>,
) -> Result<(), String> {
    if let Some(job) = job {
        if job.terminate().is_ok() {
            let _ = child.wait();
            return Ok(());
        }
    }
    terminate_process_tree(child)
}

#[cfg(not(windows))]
pub fn terminate_managed_process(child: &mut Child) -> Result<(), String> {
    terminate_process_tree(child)
}

#[cfg(windows)]
fn windows_descendant_pids(root_pid: u32) -> Vec<u32> {
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> isize;
        fn Process32FirstW(h_snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }

    let mut pairs = Vec::new();
    let mut entry = ProcessEntry32W {
        dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0; 260],
    };

    if unsafe { Process32FirstW(snapshot, &mut entry) } != 0 {
        loop {
            pairs.push((entry.th32_process_id, entry.th32_parent_process_id));
            if unsafe { Process32NextW(snapshot, &mut entry) } == 0 {
                break;
            }
        }
    }
    unsafe {
        CloseHandle(snapshot);
    }

    let mut visited = std::collections::HashSet::from([root_pid]);
    let mut queue = std::collections::VecDeque::from([root_pid]);
    let mut descendants = Vec::new();
    while let Some(parent) = queue.pop_front() {
        for &(pid, ppid) in &pairs {
            if ppid == parent && visited.insert(pid) {
                descendants.push(pid);
                queue.push_back(pid);
            }
        }
    }
    descendants
}

#[cfg(windows)]
fn taskkill_tree(pid: u32) -> Result<std::process::Output, String> {
    let mut command = Command::new("taskkill");
    command.args(["/PID", &pid.to_string(), "/T", "/F"]);
    configure_hidden_process(&mut command);
    command.output().map_err(|error| error.to_string())
}

#[cfg(windows)]
pub fn terminate_process_tree(child: &mut Child) -> Result<(), String> {
    let root_pid = child.id();
    let descendants = windows_descendant_pids(root_pid);
    let output = taskkill_tree(root_pid)?;
    if !output.status.success() {
        let exited_now = child.try_wait().map_err(|error| error.to_string())?.is_some();
        let code = output.status.code();
        let already_exited = exited_now || code == Some(128);
        if !already_exited {
            return Err(format!(
                "failed to terminate solver process tree: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
    }
    for pid in descendants {
        let desc_output = taskkill_tree(pid)?;
        if !desc_output.status.success() && !matches!(desc_output.status.code(), Some(1) | Some(128)) {
            return Err(format!(
                "failed to terminate solver descendant {pid}: {}",
                String::from_utf8_lossy(&desc_output.stderr)
            ));
        }
    }
    child.wait().map(|_| ()).map_err(|error| error.to_string())
}

#[cfg(unix)]
pub fn terminate_process_tree(child: &mut Child) -> Result<(), String> {
    let group = i32::try_from(child.id()).map_err(|error| error.to_string())?;
    let result = unsafe { libc::kill(-group, libc::SIGKILL) };
    if result == -1 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Err(error.to_string());
        }
    }
    child.wait().map(|_| ()).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    #[test]
    fn review2_concurrent_validation_dirs_are_independent_and_cleaned() {
        let workers: Vec<_> = (0..16)
            .map(|index| {
                std::thread::spawn(move || {
                    let mut files = BTreeMap::new();
                    let master = format!("name='case_{index}'\n[modules]\nenabled=['hydro']\n");
                    let hydro = format!("[numerics]\norder={index}\n");
                    files.insert("case.toml".to_string(), master.clone());
                    files.insert("hydro.toml".to_string(), hydro.clone());
                    let dir = validation_case_dir(&CaseBundle { files }).unwrap();
                    assert_eq!(std::fs::read_to_string(dir.path().join("case.toml")).unwrap(), master);
                    assert_eq!(std::fs::read_to_string(dir.path().join("hydro.toml")).unwrap(), hydro);
                    dir
                })
            })
            .collect();
        let dirs: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();
        let paths: std::collections::HashSet<_> =
            dirs.iter().map(|dir| dir.path().to_path_buf()).collect();
        assert_eq!(paths.len(), 16);
        drop(dirs);
        assert!(paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn terminate_process_tree_succeeds_after_natural_exit() {
        #[cfg(windows)]
        let mut command = {
            let mut cmd = Command::new("cmd");
            cmd.args(["/C", "exit", "0"]);
            cmd
        };
        #[cfg(unix)]
        let mut command = Command::new("true");

        configure_solver_process(&mut command);
        let mut child = command.spawn().unwrap();
        let _ = child.wait().unwrap();
        assert!(terminate_process_tree(&mut child).is_ok());
    }

    #[test]
    fn review2_stop_reaps_launcher_and_terminates_descendant() {
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("powershell.exe");
            command.args(["-NoProfile", "-Command", "$child = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep 60' -WindowStyle Hidden -PassThru; Write-Output $child.Id; Start-Sleep 60"]);
            command
        };
        #[cfg(unix)]
        let mut command = {
            let mut command = Command::new("sh");
            command.args(["-c", "sleep 60 & echo $!; wait"]);
            command
        };
        configure_solver_process(&mut command);
        let mut child = command.stdout(Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let descendant: u32 = line.trim().parse().unwrap();
        terminate_process_tree(&mut child).unwrap();
        assert!(child.try_wait().unwrap().is_some());
        for _attempt in 0..40 {
            if !descendant_running(descendant) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("descendant {descendant} survived process tree termination");
    }

    #[test]
    fn terminate_process_tree_kills_orphan_after_launcher_early_exit() {
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("powershell.exe");
            command.args([
                "-NoProfile",
                "-Command",
                "$child = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep 60' -WindowStyle Hidden -PassThru; Write-Output $child.Id",
            ]);
            command
        };
        #[cfg(unix)]
        let mut command = {
            let mut command = Command::new("sh");
            command.args(["-c", "sleep 60 & echo $!"]);
            command
        };
        configure_solver_process(&mut command);
        let mut child = command.stdout(Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let descendant: u32 = line.trim().parse().unwrap();
        for _attempt in 0..40 {
            if child.try_wait().unwrap().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(child.try_wait().unwrap().is_some(), "launcher did not exit early");
        terminate_process_tree(&mut child).unwrap();
        for _attempt in 0..40 {
            if !descendant_running(descendant) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("orphan descendant {descendant} survived terminate_process_tree after launcher exit");
    }

    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn windows_job_extended_limit_info_matches_win64_abi_size() {
        assert_eq!(std::mem::size_of::<JobObjectExtendedLimitInformation>(), 144);
    }

    #[cfg(windows)]
    #[test]
    fn thread_entry32_matches_win32_abi_size() {
        assert_eq!(std::mem::size_of::<ThreadEntry32>(), 28);
    }

    #[cfg(windows)]
    #[test]
    fn spawn_solver_process_attaches_job_before_resuming_and_terminates_descendants() {
        let mut command = Command::new("powershell.exe");
        command.args([
            "-NoProfile",
            "-Command",
            "$child = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep 60' -WindowStyle Hidden -PassThru; Write-Output $child.Id; Start-Sleep 60",
        ]);
        let mut managed = spawn_solver_process(command.stdout(Stdio::piped())).unwrap();
        assert!(managed.job.is_some());
        let mut line = String::new();
        BufReader::new(managed.child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let descendant: u32 = line.trim().parse().unwrap();
        terminate_managed_process(&mut managed.child, managed.job.as_ref()).unwrap();
        for _attempt in 0..40 {
            if !descendant_running(descendant) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("descendant {descendant} survived suspended-spawn managed termination");
    }

    #[cfg(windows)]
    #[test]
    fn windows_job_object_terminates_orphan_after_launcher_early_exit() {
        let mut command = Command::new("powershell.exe");
        command.args([
            "-NoProfile",
            "-Command",
            "$child = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep 60' -WindowStyle Hidden -PassThru; Write-Output $child.Id",
        ]);
        configure_solver_process(&mut command);
        let mut child = command.stdout(Stdio::piped()).spawn().unwrap();
        let job = attach_process_job(&child);
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let descendant: u32 = line.trim().parse().unwrap();
        for _attempt in 0..40 {
            if child.try_wait().unwrap().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(child.try_wait().unwrap().is_some(), "launcher did not exit early");
        terminate_managed_process(&mut child, job.as_ref()).unwrap();
        for _attempt in 0..40 {
            if !descendant_running(descendant) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("orphan descendant {descendant} survived managed job termination");
    }

    #[cfg(windows)]
    fn descendant_running(pid: u32) -> bool {
        let mut command = Command::new("tasklist");
        configure_hidden_process(&mut command);
        let output = command
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&output.stdout).contains(&format!("\"{pid}\""))
    }

    #[cfg(unix)]
    fn descendant_running(pid: u32) -> bool {
        let output = Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        let state = String::from_utf8_lossy(&output.stdout);
        !state.trim().is_empty() && !state.trim().starts_with('Z')
    }
}
