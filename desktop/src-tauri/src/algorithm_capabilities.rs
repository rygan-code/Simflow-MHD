use crate::case_directory::build_julia_command;
use crate::model::CommandResult;
use crate::process_support::configure_hidden_process;
use std::path::Path;
use std::process::Command;

// One read-only CLI report is used by desktop and documentation. No case file,
// validation temporary file, MPI launcher, or solver run is constructed here.
pub fn query(root: &Path) -> Result<CommandResult, String> {
    let command = build_julia_command(
        root,
        &[
            "--project=.",
            "--startup-file=no",
            "--history-file=no",
            "--compiled-modules=existing",
            "bin/run_case.jl",
            "--capabilities",
            "--format",
            "markdown",
        ],
    )?;
    execute_query(command)
}

fn execute_query(mut command: Command) -> Result<CommandResult, String> {
    configure_hidden_process(&mut command);
    let output = command
        .output()
        .map_err(|error| format!("failed to query Julia capabilities: {error}"))?;
    Ok(CommandResult {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: Some(crate::process_support::exit_status_code(output.status)),
    })
}
