pub mod algorithm_capabilities;
use algorithm_capabilities as capability_query;
mod case_directory;
mod model;
mod process;
mod process_support;
mod solver_modules;
mod workspace;

use model::{AppState, CaseBundle, CaseFile, CommandResult, EnvironmentStatus, ResultFile, RunSnapshot};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicU64;
use std::sync::Mutex;
use tauri::{AppHandle, Manager, RunEvent, State};

#[tauri::command]
async fn workspace_status(state: State<'_, AppState>) -> Result<EnvironmentStatus, String> {
    let root = workspace_root(&state)?;
    tauri::async_runtime::spawn_blocking(move || workspace::environment_status(&root))
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn set_workspace(
    path: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<EnvironmentStatus, String> {
    let root = tauri::async_runtime::spawn_blocking(move || {
        workspace::validate_workspace(PathBuf::from(path).as_path())
    })
    .await
    .map_err(|error| error.to_string())??;
    let app_for_stop = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        process::stop_active_run_if_running(&app_for_stop)
    })
    .await
    .map_err(|error| error.to_string())??;
    *state.workspace.lock().map_err(|error| error.to_string())? = Some(root.clone());
    tauri::async_runtime::spawn_blocking(move || workspace::environment_status(&root))
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn list_cases(state: State<'_, AppState>) -> Result<Vec<CaseFile>, String> {
    workspace::list_case_files(&workspace_root(&state)?)
}

#[tauri::command]
fn read_case(file_name: String, state: State<'_, AppState>) -> Result<CaseBundle, String> {
    let root = workspace_root(&state)?;
    workspace::read_case_bundle(&root, &file_name)
}

#[tauri::command]
fn create_case(
    file_name: String,
    bundle: CaseBundle,
    state: State<'_, AppState>,
) -> Result<CaseFile, String> {
    workspace::create_case_bundle(&workspace_root(&state)?, &file_name, &bundle)
}

#[tauri::command]
fn save_case(
    file_name: String,
    bundle: CaseBundle,
    state: State<'_, AppState>,
) -> Result<CaseFile, String> {
    workspace::save_case_bundle(&workspace_root(&state)?, &file_name, &bundle)
}

#[tauri::command]
async fn validate_case(
    bundle: CaseBundle,
    state: State<'_, AppState>,
) -> Result<CommandResult, String> {
    let root = workspace_root(&state)?;
    tauri::async_runtime::spawn_blocking(move || process::validate_case_bundle(&root, &bundle))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn algorithm_capabilities(state: State<'_, AppState>) -> Result<CommandResult, String> {
    let root = workspace_root(&state)?;
    tauri::async_runtime::spawn_blocking(move || capability_query::query(&root))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn query_modules(state: State<'_, AppState>) -> Result<CommandResult, String> {
    let root = workspace_root(&state)?;
    tauri::async_runtime::spawn_blocking(move || solver_modules::query(&root))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
fn start_run(
    file_name: String,
    mpi_ranks: u16,
    julia_threads: u16,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RunSnapshot, String> {
    let root = workspace_root(&state)?;
    let case_path = workspace::resolve_existing_case_dir(&root, &file_name)?;
    let case_name = case_directory::normalize_case_stem(&file_name)?.to_string();
    process::start_case_run(&app, &root, &case_path, case_name, mpi_ranks, julia_threads)
}

#[tauri::command]
async fn stop_run(app: AppHandle) -> Result<RunSnapshot, String> {
    tauri::async_runtime::spawn_blocking(move || process::stop_case_run(&app))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
fn run_status(state: State<'_, AppState>) -> Result<RunSnapshot, String> {
    process::run_snapshot(&state)
}

#[tauri::command]
fn list_results(
    file_name: Option<String>,
    state: State<'_, AppState>,
) -> Result<Vec<ResultFile>, String> {
    workspace::list_result_files(&workspace_root(&state)?, file_name.as_deref())
}

#[tauri::command]
fn open_result(
    relative_path: String,
    application: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let root = workspace_root(&state)?;
    let path = workspace::resolve_workspace_path(&root, &relative_path)?;
    launch_result(&path, &application)
}

fn workspace_root(state: &State<'_, AppState>) -> Result<PathBuf, String> {
    state
        .workspace
        .lock()
        .map_err(|error| error.to_string())?
        .clone()
        .ok_or_else(|| "Simflow workspace not selected; choose the repository directory".to_string())
}

pub(crate) use case_directory::clean_windows_path_str;

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_explorer_select_raw_arg(clean_path: &str) -> String {
    format!("/select,\"{clean_path}\"")
}

#[cfg(windows)]
fn launch_result(path: &std::path::Path, application: &str) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    let clean = clean_windows_path_str(&path.display().to_string());
    let mut command = if application == "paraview" {
        let mut command = Command::new("paraview");
        command.arg(&clean);
        command
    } else {
        let mut command = Command::new("explorer");
        command.raw_arg(windows_explorer_select_raw_arg(&clean));
        command
    };
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[cfg(unix)]
fn spawn_and_reap(command: &mut Command) -> Result<(), String> {
    let mut child = command.spawn().map_err(|error| error.to_string())?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(target_os = "macos")]
fn launch_result(path: &std::path::Path, application: &str) -> Result<(), String> {
    let mut command = Command::new("open");
    if application == "paraview" {
        command.args(["-a", "ParaView"]).arg(path);
    } else {
        command.arg("-R").arg(path);
    }
    spawn_and_reap(&mut command)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn launch_result(path: &std::path::Path, application: &str) -> Result<(), String> {
    let mut command = if application == "paraview" {
        let mut cmd = Command::new("paraview");
        cmd.arg(path);
        cmd
    } else {
        let mut cmd = Command::new("xdg-open");
        cmd.arg(path.parent().unwrap_or(path));
        cmd
    };
    spawn_and_reap(&mut command)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let workspace = workspace::default_workspace().ok();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            workspace: Mutex::new(workspace),
            process: Mutex::new(model::ProcessSlot::Idle),
            process_cv: std::sync::Condvar::new(),
            next_run_id: AtomicU64::new(0),
        })
        .invoke_handler(tauri::generate_handler![
            workspace_status,
            set_workspace,
            list_cases,
            read_case,
            create_case,
            save_case,
            validate_case,
            algorithm_capabilities,
            query_modules,
            start_run,
            stop_run,
            run_status,
            list_results,
            open_result,
        ])
        .build(tauri::generate_context!())
        .expect("failed to build Simflow Workbench");
    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            process::shutdown_active_run(&app_handle.state::<AppState>());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{clean_windows_path_str, windows_explorer_select_raw_arg};

    #[test]
    fn clean_windows_path_preserves_unc_and_strips_verbatim_prefix() {
        assert_eq!(clean_windows_path_str(r"\\?\E:\repo\PLT\a.vtu"), r"E:\repo\PLT\a.vtu");
        assert_eq!(clean_windows_path_str(r"\\?\UNC\server\share\a.vtu"), r"\\server\share\a.vtu");
        assert_eq!(clean_windows_path_str(r"E:\plain\path.h5"), r"E:\plain\path.h5");
    }

    #[test]
    fn windows_explorer_select_raw_arg_quotes_spaced_and_comma_paths() {
        assert_eq!(
            windows_explorer_select_raw_arg(r"E:\my runs\PLT\run,1\a b.vtu"),
            r#"/select,"E:\my runs\PLT\run,1\a b.vtu""#
        );
        assert_eq!(
            windows_explorer_select_raw_arg(r"E:\repo\PLT\run,1\plt-1.h5"),
            r#"/select,"E:\repo\PLT\run,1\plt-1.h5""#
        );
    }
}
