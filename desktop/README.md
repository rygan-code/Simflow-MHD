# Simflow Workbench

Simflow Workbench is the local desktop frontend for this repository. It uses
Tauri 2 and React while keeping `bin/run_case.jl` and the TOML case loader as
the authoritative solver interface.

The display name and executable use Simflow. The internal application identifier
`org.opencfd.workbench` and `OPENCFD_ROOT` remain unchanged for compatibility.
See [the naming policy](../docs/naming.md) for the retained historical interfaces.

## Capabilities

- Read the workspace's named algorithm scope, current parser defaults and unverified limits in the **能力** view.
  Tauri invokes the same read-only `bin/run_case.jl --capabilities` report used by
  [the generated documentation](../docs/classic_algorithm_capabilities.md). It does not mark the active case verified or apply defaults.
  Browser preview has no Julia query and shows an explicit unavailable message, not mock qualifications.

- Browse, search, create, edit, save, and validate multi-file case directories under `config/cases/<case>/` (`case.toml` + per-module `<module>.toml` files).
- Edit common mesh, physics, numerical, time, module, diagnostics, and output settings with forms that write directly to their owning TOML file, or edit each file's TOML source directly via file tabs while preserving parked disabled module files on disk.
- Start one Julia solver process, optionally through MPI, and terminate its
  complete process tree.
- Stream stdout and stderr, parse structured and unstructured progress lines,
  and plot time-step history.
- Scan `PLT/` and `CHK/`, reveal a result in Explorer, or open it in ParaView.
- Select a different Simflow workspace after validating its repository layout.

The browser development view uses local mock data so frontend work does not
start solver processes. Filesystem and process operations are enabled only in
the Tauri desktop runtime.

## Prerequisites

- Node.js 20 or newer
- Rust stable and the Tauri 2 platform prerequisites
- Microsoft Edge WebView2 Runtime on Windows
- Julia available as `julia` on `PATH`
- `mpiexec` on `PATH` for runs with more than one rank
- ParaView on `PATH` for the Open in ParaView action

The selected workspace must contain both `Project.toml` and
`bin/run_case.jl`.

## Development

Install dependencies once:

```powershell
cd desktop
npm install
```

Start the actual desktop application:

```powershell
npm run tauri dev
```

Start only the browser mock at `http://127.0.0.1:1420/`:

```powershell
npm run dev
```

## Build

Build an unpackaged executable:

```powershell
cd desktop
npm run tauri build -- --no-bundle
```

The Windows output is
`src-tauri/target/release/simflow-workbench.exe`. A normal Tauri installation
uses the MSVC Rust target. This repository also supports the GNU target when a
matching MSYS2 MinGW runtime is used consistently during compilation.

## Verification

```powershell
cd desktop
npm test
npm run build
npm audit

cd src-tauri
cargo test --lib -- --nocapture
```

The Rust tests include real Julia validation calls against the
`config/cases/unstructured_smoke` directory and synthetic bundles through `bin/run_case.jl`.

## Operational Boundaries

- TOML validation remains in Julia; the form editor is not a second solver
  configuration implementation.
- Case directory names must use safe ASCII characters (with internal `.`, `_`, `-` permitted and no traversal) and result paths must
  resolve inside the selected workspace.
- New Case uses exclusive directory creation; a name conflict preserves existing files.
  Failed saves keep the current editor open with its unsaved multi-file bundle.
  Save and validation responses are tied to the editor revision. Editing during
  a save keeps newer text dirty and cancels dependent navigation or launch.
  Workspace transitions lock the editor and invalidate the old case identity;
  an empty or unreadable new workspace cannot save or run the previous case.
  Invalid TOML in any file must be repaired in the TOML source tab before form editing resumes.
- Results follow the selected case's `output.directory`, `checkpoint.directory` /
  `structured.parameters.checkpoint_dir`, and `diagnostics_monitors.toml` `time_average.average_directory` (defaults `PLT`, `CHK`, and `AVG`). Internal
  absolute paths are supported; paths outside the workspace are rejected.
  Geometry HDF5 files and configuration sidecars are excluded from the result
  list and remain on disk for XDMF readers.
- Only one solver run can be active per workbench process.
- Stopping a run terminates the spawned process tree, including MPI children.
  Unix launches use an isolated process group, which stop kills and reaps;
  descendants must remain in that group. Windows uses hidden tree-level
  taskkill (treating natural exit/code 128 cleanly) and shuts down active solver
  trees when the workbench exits.
  Concurrent validations use independently created, automatically cleaned
  temporary case directories.
- The workbench does not modify mesh data, checkpoints, or CFD kernels.

The Rust backend unit tests live directly in `src-tauri/src/` and run cleanly
with `cargo test --lib -- --nocapture`; the Unix process-group branch requires `libc`.
