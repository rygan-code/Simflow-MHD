use crate::case_directory::{build_julia_command, build_mpi_solver_command};
use crate::model::{
    AppState, CaseBundle, CommandResult, ProcessSlot, RunOutputEvent, RunProcess, RunSnapshot,
};
use crate::process_support::{configure_hidden_process, spawn_solver_process, validation_case_dir};
use crate::workspace::now_seconds;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
#[cfg(test)]
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;
#[cfg(test)]
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager};

pub(crate) use crate::process_support::{exit_status_code, OutputDrain};

pub fn validate_case_bundle(root: &Path, bundle: &CaseBundle) -> Result<CommandResult, String> {
    let temporary = validation_case_dir(bundle)?;
    let output = julia_command(root)?
        .arg(temporary.path())
        .arg("--validate-only")
        .output()
        .map_err(|error| format!("failed to start Julia: {error}"))?;
    Ok(CommandResult {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: Some(exit_status_code(output.status)),
    })
}

pub fn start_case_run(
    app: &AppHandle,
    root: &Path,
    case_path: &Path,
    case_name: String,
    mpi_ranks: u16,
    julia_threads: u16,
) -> Result<RunSnapshot, String> {
    ensure_run_parameters(mpi_ranks, julia_threads)?;
    let state = app.state::<AppState>();
    let mut slot = state.process.lock().map_err(|error| error.to_string())?;
    match &*slot {
        ProcessSlot::Idle => {}
        ProcessSlot::Running(_) | ProcessSlot::Stopping { .. } => {
            return Err("a solver process is already running".to_string());
        }
    }
    let mut command = solver_command(root, case_path, mpi_ranks)?;
    command
        .env("JULIA_NUM_THREADS", julia_threads.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut managed = spawn_solver_process(&mut command)?;
    let stdout = managed.child.stdout.take();
    let stderr = managed.child.stderr.take();
    let run_id = state.next_run_id.fetch_add(1, Ordering::Relaxed) + 1;
    let snapshot = RunSnapshot {
        running: true,
        stopping: false,
        run_id: Some(run_id),
        pid: Some(managed.child.id()),
        case_name: Some(case_name.clone()),
        started_at: Some(now_seconds()),
        exit_code: None,
    };
    let mut drain = OutputDrain::new();
    stream_output(&mut drain, app.clone(), run_id, stdout, "stdout");
    stream_output(&mut drain, app.clone(), run_id, stderr, "stderr");
    *slot = ProcessSlot::Running(RunProcess {
        run_id,
        child: managed.child,
        case_name,
        started_at: snapshot.started_at.unwrap_or_default(),
        #[cfg(windows)]
        job: managed.job,
        output_drain: Some(drain),
    });
    state.process_cv.notify_all();
    let _ = app.emit("run-status", snapshot.clone());
    drop(slot);
    monitor_process(app.clone(), run_id);
    Ok(snapshot)
}

pub(crate) enum StopAcquire {
    Acquired(RunProcess),
    AlreadyIdle,
    WaitedForStop,
}

pub(crate) fn acquire_running_for_stop_outcome(state: &AppState) -> Result<StopAcquire, String> {
    let mut slot = state.process.lock().map_err(|error| error.to_string())?;
    let mut waited_run_id: Option<u64> = None;
    loop {
        match &*slot {
            ProcessSlot::Idle => {
                return Ok(if waited_run_id.is_some() {
                    StopAcquire::WaitedForStop
                } else {
                    StopAcquire::AlreadyIdle
                });
            }
            ProcessSlot::Stopping { run_id, .. } => {
                waited_run_id.get_or_insert(*run_id);
                slot = state
                    .process_cv
                    .wait(slot)
                    .map_err(|error| error.to_string())?;
            }
            ProcessSlot::Running(p) => {
                if let Some(target_id) = waited_run_id {
                    if p.run_id != target_id {
                        return Ok(StopAcquire::WaitedForStop);
                    }
                }
                let placeholder = ProcessSlot::Stopping {
                    run_id: p.run_id,
                    case_name: p.case_name.clone(),
                    pid: p.child.id(),
                    started_at: p.started_at,
                };
                let ProcessSlot::Running(process) = std::mem::replace(&mut *slot, placeholder)
                else {
                    unreachable!();
                };
                state.process_cv.notify_all();
                return Ok(StopAcquire::Acquired(process));
            }
        }
    }
}

fn finish_stop_attempt(
    state: &AppState,
    mut process: RunProcess,
    app: Option<&AppHandle>,
) -> Result<RunSnapshot, String> {
    let pid = Some(process.child.id());
    if let Err(error) = process.terminate() {
        let alive = matches!(process.child.try_wait(), Ok(None));
        let mut slot = state.process.lock().map_err(|err| err.to_string())?;
        if alive && matches!(&*slot, ProcessSlot::Stopping { run_id, .. } if *run_id == process.run_id)
        {
            let run_id = process.run_id;
            *slot = ProcessSlot::Running(process);
            state.process_cv.notify_all();
            drop(slot);
            if let Some(app_handle) = app {
                monitor_process(app_handle.clone(), run_id);
            }
        } else {
            let needs_clear = matches!(&*slot, ProcessSlot::Stopping { run_id, .. } if *run_id == process.run_id);
            drop(slot);
            if let Some(drain) = process.output_drain.take() {
                let _ = drain.wait_timeout(Duration::from_millis(200));
                drain.finish();
            }
            let cleared_stopping = if needs_clear {
                if let Ok(mut slot) = state.process.lock() {
                    if matches!(&*slot, ProcessSlot::Stopping { run_id, .. } if *run_id == process.run_id) {
                        *slot = ProcessSlot::Idle;
                        state.process_cv.notify_all();
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if cleared_stopping {
                if let Some(app_handle) = app {
                    let _ = app_handle.emit(
                        "run-status",
                        RunSnapshot {
                            running: false,
                            stopping: false,
                            run_id: Some(process.run_id),
                            pid,
                            case_name: Some(process.case_name),
                            started_at: Some(process.started_at),
                            exit_code: None,
                        },
                    );
                }
            }
        }
        return Err(error);
    }

    if let Some(drain) = process.output_drain.take() {
        let _ = drain.wait_timeout(Duration::from_millis(200));
        drain.finish();
    }
    if let Ok(mut slot) = state.process.lock() {
        if matches!(&*slot, ProcessSlot::Stopping { run_id, .. } if *run_id == process.run_id) {
            *slot = ProcessSlot::Idle;
            state.process_cv.notify_all();
        }
    }

    let snapshot = RunSnapshot {
        running: false,
        stopping: false,
        run_id: Some(process.run_id),
        pid,
        case_name: Some(process.case_name),
        started_at: Some(process.started_at),
        exit_code: None,
    };
    if let Some(app_handle) = app {
        let _ = app_handle.emit("run-status", snapshot.clone());
    }
    Ok(snapshot)
}

pub fn stop_case_run(app: &AppHandle) -> Result<RunSnapshot, String> {
    let state = app.state::<AppState>();
    match acquire_running_for_stop_outcome(&state)? {
        StopAcquire::Acquired(process) => finish_stop_attempt(&state, process, Some(app)),
        StopAcquire::WaitedForStop => run_snapshot(&state),
        StopAcquire::AlreadyIdle => Err("no solver process is running".to_string()),
    }
}

pub(crate) fn stop_all_active_runs_with<F>(state: &AppState, mut stop_fn: F) -> Result<(), String>
where
    F: FnMut(RunProcess) -> Result<(), String>,
{
    loop {
        match acquire_running_for_stop_outcome(state)? {
            StopAcquire::Acquired(process) => {
                stop_fn(process)?;
            }
            StopAcquire::WaitedForStop => continue,
            StopAcquire::AlreadyIdle => return Ok(()),
        }
    }
}

pub fn stop_active_run_if_running(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    stop_all_active_runs_with(&state, |process| {
        finish_stop_attempt(&state, process, Some(app)).map(|_| ())
    })
}

pub fn shutdown_active_run(state: &AppState) {
    let _ = stop_all_active_runs_with(state, |process| {
        finish_stop_attempt(state, process, None).map(|_| ())
    });
}

pub fn run_snapshot(state: &AppState) -> Result<RunSnapshot, String> {
    let slot = state.process.lock().map_err(|error| error.to_string())?;
    Ok(match &*slot {
        ProcessSlot::Running(process) => RunSnapshot {
            running: true,
            stopping: false,
            run_id: Some(process.run_id),
            pid: Some(process.child.id()),
            case_name: Some(process.case_name.clone()),
            started_at: Some(process.started_at),
            exit_code: None,
        },
        ProcessSlot::Stopping {
            run_id,
            case_name,
            pid,
            started_at,
        } => RunSnapshot {
            running: true,
            stopping: true,
            run_id: Some(*run_id),
            pid: Some(*pid),
            case_name: Some(case_name.clone()),
            started_at: Some(*started_at),
            exit_code: None,
        },
        ProcessSlot::Idle => RunSnapshot {
            running: false,
            stopping: false,
            run_id: None,
            pid: None,
            case_name: None,
            started_at: None,
            exit_code: None,
        },
    })
}

fn solver_command(root: &Path, case_path: &Path, mpi_ranks: u16) -> Result<Command, String> {
    let mut command = build_mpi_solver_command(root, mpi_ranks, case_path)?;
    configure_hidden_process(&mut command);
    Ok(command)
}

fn julia_command(root: &Path) -> Result<Command, String> {
    let mut command = build_julia_command(
        root,
        &[
            "--project=.",
            "--startup-file=no",
            "--history-file=no",
            "bin/run_case.jl",
        ],
    )?;
    configure_hidden_process(&mut command);
    Ok(command)
}

fn ensure_run_parameters(mpi_ranks: u16, julia_threads: u16) -> Result<(), String> {
    if !(1..=256).contains(&mpi_ranks) {
        return Err("MPI ranks must be between 1 and 256".to_string());
    }
    if !(1..=256).contains(&julia_threads) {
        return Err("Julia threads must be between 1 and 256".to_string());
    }
    Ok(())
}

fn read_lossy_lines<R: std::io::Read>(stream: R, mut emit: impl FnMut(String)) {
    let mut reader = BufReader::new(stream);
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        match reader.read_until(b'\n', &mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                while matches!(buffer.last(), Some(b'\n' | b'\r')) {
                    buffer.pop();
                }
                emit(String::from_utf8_lossy(&buffer).into_owned());
            }
        }
    }
}

fn finish_output_drain(drain: OutputDrain, timeout: Duration, on_timeout: impl FnOnce()) {
    if !drain.wait_timeout(timeout) {
        on_timeout();
        let _ = drain.wait_timeout(Duration::from_millis(200));
    }
    drain.finish();
}

fn stream_output<R>(drain: &mut OutputDrain, app: AppHandle, run_id: u64, stream: Option<R>, name: &'static str)
where
    R: std::io::Read + Send + 'static,
{
    let Some(stream) = stream else {
        return;
    };
    drain.push_stream(move || {
        read_lossy_lines(stream, |line| {
            let _ = app.emit(
                "run-output",
                RunOutputEvent {
                    run_id,
                    stream: name.to_string(),
                    line,
                    timestamp: now_seconds(),
                },
            );
        });
    });
}

fn monitor_process(app: AppHandle, run_id: u64) {
    thread::spawn(move || {
        let outcome = loop {
            thread::sleep(Duration::from_millis(250));
            let state = app.state::<AppState>();
            let mut slot = match state.process.lock() {
                Ok(value) => value,
                Err(_) => break None,
            };
            match &mut *slot {
                ProcessSlot::Running(process) if process.run_id == run_id => {
                    match process.child.try_wait() {
                        Ok(Some(status)) => {
                            let code = exit_status_code(status);
                            let placeholder = ProcessSlot::Stopping {
                                run_id: process.run_id,
                                case_name: process.case_name.clone(),
                                pid: process.child.id(),
                                started_at: process.started_at,
                            };
                            let ProcessSlot::Running(process) =
                                std::mem::replace(&mut *slot, placeholder)
                            else {
                                unreachable!()
                            };
                            state.process_cv.notify_all();
                            break Some((process, Some(code)));
                        }
                        Ok(None) => {}
                        Err(_) => {
                            let placeholder = ProcessSlot::Stopping {
                                run_id: process.run_id,
                                case_name: process.case_name.clone(),
                                pid: process.child.id(),
                                started_at: process.started_at,
                            };
                            let ProcessSlot::Running(process) =
                                std::mem::replace(&mut *slot, placeholder)
                            else {
                                unreachable!()
                            };
                            state.process_cv.notify_all();
                            break Some((process, None));
                        }
                    }
                }
                _ => break None,
            }
        };
        if let Some((mut process, exit_code)) = outcome {
            if let Some(drain) = process.output_drain.take() {
                finish_output_drain(drain, Duration::from_secs(1), || {
                    let _ = process.terminate();
                });
            }
            let state = app.state::<AppState>();
            if let Ok(mut slot) = state.process.lock() {
                if matches!(&*slot, ProcessSlot::Stopping { run_id, .. } if *run_id == process.run_id) {
                    *slot = ProcessSlot::Idle;
                    state.process_cv.notify_all();
                }
            }
            let _ = app.emit(
                "run-status",
                RunSnapshot {
                    running: false,
                    stopping: false,
                    run_id: Some(process.run_id),
                    pid: Some(process.child.id()),
                    case_name: Some(process.case_name.clone()),
                    started_at: Some(process.started_at),
                    exit_code,
                },
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn julia_validates_the_workspace_smoke_case() {
        let root = repo_root();
        let bundle = crate::workspace::read_case_bundle(&root, "unstructured_smoke").unwrap();
        let result = validate_case_bundle(&root, &bundle).unwrap();
        assert!(result.ok, "{}\n{}", result.stdout, result.stderr);
        assert!(result.stdout.contains("CASE_CONFIG_VALID"));
    }

    #[test]
    fn julia_rejects_unknown_key_in_bundle_verbatim() {
        let root = repo_root();
        let mut bundle = crate::workspace::read_case_bundle(&root, "unstructured_smoke").unwrap();
        let master = bundle.files.get_mut("case.toml").unwrap();
        master.push_str("\nbogus_unknown_key = 123\n");
        let result = validate_case_bundle(&root, &bundle).unwrap();
        assert!(!result.ok, "unknown key should fail Julia validation");
    }

    #[test]
    fn julia_validates_rmhd_uniform_without_template_seeding() {
        let root = repo_root();
        let mut files = BTreeMap::new();
        files.insert(
            "case.toml".to_string(),
            r#"
name = "rmhd_uniform_desktop_test"
initializer = "RMHDUniform"
[modules]
enabled = ["relativistic_mhd"]
[backend]
mesh_type = "structured"
device = "cpu"
[mesh]
kind = "cartesian"
cells = [4, 1, 1]
lower = [0.0, 0.0, 0.0]
upper = [1.0, 1.0, 1.0]
[mesh.boundaries]
xlo = "periodic"
xhi = "periodic"
ylo = "periodic"
yhi = "periodic"
zlo = "periodic"
zhi = "periodic"
[structured]
precision = "float64"
ghost_width = 2
periodic = [true, true, true]
[time]
final_time = 0.01
max_steps = 1
output_interval = 10
[output]
directory = "PLT/rmhd_uniform_desktop_test"
write = false
"#
            .to_string(),
        );
        files.insert(
            "relativistic_mhd.toml".to_string(),
            r#"
[physics]
equations = "RMHD"
ct = true
gamma = 1.6666666666666667
[numerics]
order = 1
riemann = "hll"
cfl = 0.3
density_floor = 0.0
pressure_floor = 0.0
[structured.parameters]
rmhd_density = 1.0
rmhd_pressure = 1.0
rmhd_bx = 1.0
"#
            .to_string(),
        );
        let result = validate_case_bundle(&root, &CaseBundle { files }).unwrap();
        assert!(result.ok, "{}\n{}", result.stdout, result.stderr);
        assert!(result.stdout.contains("CASE_CONFIG_VALID"));
    }

    #[test]
    fn read_lossy_lines_survives_non_utf8_and_crlf() {
        let raw = b"line1\r\n\xc4\xe3\xba\xc3\nline3";
        let mut lines = Vec::new();
        read_lossy_lines(std::io::Cursor::new(raw), |line| lines.push(line));
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "line1");
        assert!(lines[1].contains('\u{FFFD}'));
        assert_eq!(lines[2], "line3");
    }

    #[test]
    fn join_output_threads_drains_all_lines_before_returning() {
        use std::io::Write;

        let collected = Arc::new(Mutex::new(Vec::<String>::new()));
        let (reader_out, mut writer_out) = std::io::pipe().unwrap();
        let (reader_err, mut writer_err) = std::io::pipe().unwrap();
        let mut drain = OutputDrain::new();
        let c1 = Arc::clone(&collected);
        drain.push_stream(move || {
            read_lossy_lines(reader_out, |line| {
                c1.lock().unwrap().push(format!("out:{line}"));
            });
        });
        let c2 = Arc::clone(&collected);
        drain.push_stream(move || {
            read_lossy_lines(reader_err, |line| {
                c2.lock().unwrap().push(format!("err:{line}"));
            });
        });

        writeln!(writer_out, "Step 1").unwrap();
        writeln!(writer_err, "Warning 1").unwrap();
        thread::sleep(Duration::from_millis(20));
        writeln!(writer_out, "CASE_COMPLETE steps=1 time=0.1").unwrap();
        drop(writer_out);
        drop(writer_err);

        let mut timed_out = false;
        finish_output_drain(drain, Duration::from_secs(2), || {
            timed_out = true;
        });
        assert!(!timed_out);
        let lines = collected.lock().unwrap();
        assert!(lines.contains(&"out:Step 1".to_string()));
        assert!(lines.contains(&"err:Warning 1".to_string()));
        assert!(lines.contains(&"out:CASE_COMPLETE steps=1 time=0.1".to_string()));
    }

    #[test]
    fn bounded_output_drain_returns_after_timeout_when_pipe_stays_open() {
        use std::io::Write;

        let collected = Arc::new(Mutex::new(Vec::<String>::new()));
        let (reader_out, mut writer_out) = std::io::pipe().unwrap();
        let mut drain = OutputDrain::new();
        let c1 = Arc::clone(&collected);
        drain.push_stream(move || {
            read_lossy_lines(reader_out, |line| {
                c1.lock().unwrap().push(line);
            });
        });

        writeln!(writer_out, "orphan line").unwrap();
        let start = Instant::now();
        let mut timed_out = false;
        finish_output_drain(drain, Duration::from_millis(120), || {
            timed_out = true;
        });
        let elapsed = start.elapsed();
        drop(writer_out);

        assert!(timed_out);
        assert!(elapsed < Duration::from_secs(1), "drain hung for {:?}", elapsed);
    }

    #[test]
    fn stopping_slot_serializes_concurrent_acquire_and_reports_stopping_snapshot() {
        use std::sync::atomic::AtomicU64;

        let state = Arc::new(AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Stopping {
                run_id: 7,
                case_name: "test_case".to_string(),
                pid: 4242,
                started_at: 100,
            }),
            process_cv: Condvar::new(),
            next_run_id: AtomicU64::new(7),
        });
        let snap = run_snapshot(&state).unwrap();
        assert!(snap.running);
        assert!(snap.stopping);
        assert_eq!(snap.run_id, Some(7));
        assert_eq!(snap.case_name.as_deref(), Some("test_case"));
        assert_eq!(snap.pid, Some(4242));
        assert_eq!(snap.started_at, Some(100));

        let idle_state = AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Idle),
            process_cv: Condvar::new(),
            next_run_id: AtomicU64::new(0),
        };
        assert!(matches!(
            acquire_running_for_stop_outcome(&idle_state).unwrap(),
            StopAcquire::AlreadyIdle
        ));

        let waiter_state = Arc::clone(&state);
        let waiter = thread::spawn(move || acquire_running_for_stop_outcome(&waiter_state));
        thread::sleep(Duration::from_millis(40));
        {
            let mut slot = state.process.lock().unwrap();
            *slot = ProcessSlot::Idle;
            state.process_cv.notify_all();
        }
        assert!(matches!(
            waiter.join().unwrap().unwrap(),
            StopAcquire::WaitedForStop
        ));
    }

    #[test]
    fn exit_status_code_preserves_zero_and_nonzero_exit_status() {
        #[cfg(windows)]
        let status = Command::new("cmd").args(["/C", "exit", "42"]).status().unwrap();
        #[cfg(unix)]
        let status = Command::new("sh").args(["-c", "exit 42"]).status().unwrap();
        assert_eq!(exit_status_code(status), 42);
    }

    #[test]
    fn stop_after_exit_clears_slot_and_stop_loop_handles_concurrent_restart() {
        use std::sync::atomic::AtomicU64;

        #[cfg(windows)]
        let mut dead_child = Command::new("cmd")
            .args(["/C", "exit", "0"])
            .spawn()
            .unwrap();
        #[cfg(unix)]
        let mut dead_child = Command::new("sh").args(["-c", "exit 0"]).spawn().unwrap();
        let _ = dead_child.wait();

        let state = Arc::new(AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Stopping {
                run_id: 1,
                case_name: "done_case".to_string(),
                pid: dead_child.id(),
                started_at: 10,
            }),
            process_cv: Condvar::new(),
            next_run_id: AtomicU64::new(1),
        });
        let dead_proc = RunProcess {
            run_id: 1,
            child: dead_child,
            case_name: "done_case".to_string(),
            started_at: 10,
            #[cfg(windows)]
            job: None,
            output_drain: Some(OutputDrain::new()),
        };
        let _ = finish_stop_attempt(&state, dead_proc, None);
        let snap = run_snapshot(&state).unwrap();
        assert!(!snap.running);
        assert!(!snap.stopping);

        // Verify stop_all_active_runs_with waits through Stopping and also stops a newly started run
        let loop_state = Arc::new(AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Stopping {
                run_id: 1,
                case_name: "c1".to_string(),
                pid: 100,
                started_at: 1,
            }),
            process_cv: Condvar::new(),
            next_run_id: AtomicU64::new(2),
        });
        let st_clone = Arc::clone(&loop_state);
        let starter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            #[cfg(windows)]
            let mut next_child = Command::new("cmd").args(["/C", "exit", "0"]).spawn().unwrap();
            #[cfg(unix)]
            let mut next_child = Command::new("sh").args(["-c", "exit 0"]).spawn().unwrap();
            let _ = next_child.wait();
            let mut slot = st_clone.process.lock().unwrap();
            *slot = ProcessSlot::Running(RunProcess {
                run_id: 2,
                child: next_child,
                case_name: "c2".to_string(),
                started_at: 2,
                #[cfg(windows)]
                job: None,
                output_drain: None,
            });
            st_clone.process_cv.notify_all();
        });
        let stopped_ids = Arc::new(Mutex::new(Vec::<u64>::new()));
        let ids_ref = Arc::clone(&stopped_ids);
        stop_all_active_runs_with(&loop_state, |p| {
            ids_ref.lock().unwrap().push(p.run_id);
            let mut slot = loop_state.process.lock().unwrap();
            *slot = ProcessSlot::Idle;
            loop_state.process_cv.notify_all();
            Ok(())
        })
        .unwrap();
        starter.join().unwrap();
        assert_eq!(*stopped_ids.lock().unwrap(), vec![2]);
        assert!(!run_snapshot(&loop_state).unwrap().running);
    }

    #[test]
    fn stop_all_active_runs_with_propagates_termination_error() {
        #[cfg(windows)]
        let mut child = Command::new("cmd").args(["/C", "exit", "0"]).spawn().unwrap();
        #[cfg(not(windows))]
        let mut child = Command::new("true").spawn().unwrap();
        let _ = child.wait();

        let state = AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Running(RunProcess {
                run_id: 1,
                child,
                case_name: "err_case".to_string(),
                started_at: 10,
                #[cfg(windows)]
                job: None,
                output_drain: None,
            })),
            process_cv: Condvar::new(),
            next_run_id: std::sync::atomic::AtomicU64::new(2),
        };

        let err = stop_all_active_runs_with(&state, |_| Err("terminate failed".to_string()))
            .unwrap_err();
        assert_eq!(err, "terminate failed");
    }

    #[test]
    fn finish_stop_attempt_keeps_stopping_until_output_drain_finishes() {
        #[cfg(windows)]
        let mut child = Command::new("cmd").args(["/C", "exit", "0"]).spawn().unwrap();
        #[cfg(not(windows))]
        let mut child = Command::new("true").spawn().unwrap();
        let _ = child.wait();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let mut drain = OutputDrain::new();
        drain.push_stream(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        entered_rx.recv().unwrap();

        let state = Arc::new(AppState {
            workspace: Mutex::new(Some(PathBuf::from("."))),
            process: Mutex::new(ProcessSlot::Stopping {
                run_id: 7,
                case_name: "drain_case".to_string(),
                pid: child.id(),
                started_at: 7,
            }),
            process_cv: Condvar::new(),
            next_run_id: std::sync::atomic::AtomicU64::new(8),
        });
        let proc = RunProcess {
            run_id: 7,
            child,
            case_name: "drain_case".to_string(),
            started_at: 7,
            #[cfg(windows)]
            job: None,
            output_drain: Some(drain),
        };

        let state_bg = Arc::clone(&state);
        let handle = thread::spawn(move || finish_stop_attempt(&state_bg, proc, None));
        thread::sleep(Duration::from_millis(40));
        let mid_snap = run_snapshot(&state).unwrap();
        assert!(mid_snap.running);
        assert!(mid_snap.stopping);
        assert_eq!(mid_snap.run_id, Some(7));

        let _ = release_tx.send(());
        let final_snap = handle.join().unwrap().unwrap();
        assert!(!final_snap.running);
        assert!(!final_snap.stopping);
        let after_snap = run_snapshot(&state).unwrap();
        assert!(!after_snap.running);
        assert!(!after_snap.stopping);
    }
}
