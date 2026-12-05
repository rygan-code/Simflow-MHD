#[cfg(test)]
use crate::case_directory::build_custom_julia_query;
use crate::case_directory::build_julia_command;
use crate::model::CommandResult;
use crate::process_support::configure_hidden_process;
#[cfg(test)]
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

pub fn query(root: &Path) -> Result<CommandResult, String> {
    let command = build_julia_command(
        root,
        &[
            "--project=.",
            "--startup-file=no",
            "--history-file=no",
            "--compiled-modules=existing",
            "bin/run_case.jl",
            "--modules",
            "--format",
            "json",
        ],
    )?;
    execute_query(command)
}

#[cfg(test)]
pub(crate) fn query_with_program(root: &Path, program: &OsStr) -> Result<CommandResult, String> {
    let command = build_custom_julia_query(
        root,
        program,
        &[
            "--project=.",
            "--startup-file=no",
            "--history-file=no",
            "--compiled-modules=existing",
            "bin/run_case.jl",
            "--modules",
            "--format",
            "json",
        ],
    );
    execute_query(command)
}

fn execute_query(mut command: Command) -> Result<CommandResult, String> {
    configure_hidden_process(&mut command);
    let output = command
        .output()
        .map_err(|error| format!("failed to query Julia solver modules: {error}"))?;
    Ok(CommandResult {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: Some(crate::process_support::exit_status_code(output.status)),
    })
}

#[cfg(test)]
mod tests {
    use super::query_with_program;
    use std::ffi::OsStr;
    use std::path::Path;

    #[test]
    fn query_with_missing_program_reports_error() {
        let result = query_with_program(
            Path::new("."),
            OsStr::new("__missing_julia_binary_for_test__"),
        );
        let Err(error) = result else {
            panic!("missing julia binary must return an error");
        };
        assert!(error.contains("failed to query Julia solver modules"));
    }
}
