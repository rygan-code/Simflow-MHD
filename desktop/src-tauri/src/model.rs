use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::AtomicU64;
use std::sync::{Condvar, Mutex};

pub enum ProcessSlot {
    Idle,
    Running(RunProcess),
    Stopping {
        run_id: u64,
        case_name: String,
        pid: u32,
        started_at: u64,
    },
}

pub struct AppState {
    pub workspace: Mutex<Option<PathBuf>>,
    pub process: Mutex<ProcessSlot>,
    pub process_cv: Condvar,
    pub next_run_id: AtomicU64,
}

pub struct RunProcess {
    pub run_id: u64,
    pub child: Child,
    pub case_name: String,
    pub started_at: u64,
    #[cfg(windows)]
    pub job: Option<crate::process_support::WindowsJobObject>,
    pub output_drain: Option<crate::process_support::OutputDrain>,
}

impl RunProcess {
    #[cfg(windows)]
    pub fn terminate(&mut self) -> Result<(), String> {
        crate::process_support::terminate_managed_process(&mut self.child, self.job.as_ref())
    }

    #[cfg(not(windows))]
    pub fn terminate(&mut self) -> Result<(), String> {
        crate::process_support::terminate_managed_process(&mut self.child)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaseBundle {
    pub files: BTreeMap<String, String>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaseFile {
    pub name: String,
    pub file_name: String,
    pub relative_path: String,
    pub modified: u64,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultFile {
    pub name: String,
    pub relative_path: String,
    pub kind: String,
    pub extension: String,
    pub size: u64,
    pub modified: u64,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentStatus {
    pub workspace: String,
    pub julia: Option<String>,
    pub mpi: Option<String>,
    pub cuda: Option<String>,
    pub paraview: Option<String>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CommandResult {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunSnapshot {
    pub running: bool,
    pub stopping: bool,
    pub run_id: Option<u64>,
    pub pid: Option<u32>,
    pub case_name: Option<String>,
    pub started_at: Option<u64>,
    pub exit_code: Option<i32>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunOutputEvent {
    pub run_id: u64,
    pub stream: String,
    pub line: String,
    pub timestamp: u64,
}
