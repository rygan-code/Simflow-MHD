use crate::case_directory::{
    build_julia_version_command, normalize_case_stem, read_case_directory_bundle,
    write_case_directory_bundle, write_case_directory_bundle_preserving_parked,
};
use crate::model::{CaseBundle, CaseFile, EnvironmentStatus, ResultFile};
use crate::process_support::configure_hidden_process;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use walkdir::WalkDir;

pub fn default_workspace() -> Result<PathBuf, String> {
    if let Ok(configured) = env::var("SIMFLOW_ROOT").or_else(|_| env::var("OPENCFD_ROOT")) {
        return validate_workspace(Path::new(&configured));
    }
    let current = env::current_dir().map_err(|error| error.to_string())?;
    if let Some(root) = find_workspace_ancestor(&current) {
        return validate_workspace(&root);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = find_workspace_ancestor(&manifest)
        .ok_or_else(|| "Simflow workspace not found; select the repository directory".to_string())?;
    validate_workspace(&root)
}

pub fn validate_workspace(path: &Path) -> Result<PathBuf, String> {
    let root = path.canonicalize().map_err(|error| error.to_string())?;
    #[cfg(windows)]
    let root = PathBuf::from(crate::case_directory::clean_windows_path_str(
        &root.display().to_string(),
    ));
    let has_project = root.join("Project.toml").is_file();
    let has_runner = root.join("bin").join("run_case.jl").is_file();
    if has_project && has_runner {
        Ok(root)
    } else {
        Err("selected directory is not a Simflow workspace".to_string())
    }
}

fn find_workspace_ancestor(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|candidate| {
            candidate.join("Project.toml").is_file()
                && candidate.join("bin").join("run_case.jl").is_file()
        })
        .map(Path::to_path_buf)
}

fn ensure_safe_cases_root(root: &Path, create_if_missing: bool) -> Result<(PathBuf, PathBuf), String> {
    let canonical_root = root.canonicalize().map_err(|error| error.to_string())?;
    let config_dir = root.join("config");
    crate::case_directory::ensure_not_symlink(&config_dir, "config directory")?;
    if let Ok(meta) = fs::symlink_metadata(&config_dir) {
        if !meta.is_dir() {
            return Err(format!("config path is not a directory: {}", config_dir.display()));
        }
    }
    let cases_dir = config_dir.join("cases");
    crate::case_directory::ensure_not_symlink(&cases_dir, "cases directory")?;
    if let Ok(meta) = fs::symlink_metadata(&cases_dir) {
        if !meta.is_dir() {
            return Err(format!("cases path is not a directory: {}", cases_dir.display()));
        }
    }
    if create_if_missing {
        fs::create_dir_all(&cases_dir).map_err(|error| error.to_string())?;
    }
    if cases_dir.exists() {
        let canonical_cases = cases_dir.canonicalize().map_err(|error| error.to_string())?;
        if !canonical_cases.starts_with(&canonical_root) {
            return Err("case directory escapes the workspace".to_string());
        }
    }
    Ok((canonical_root, cases_dir))
}

pub fn resolve_existing_case_dir(root: &Path, file_name: &str) -> Result<PathBuf, String> {
    let stem = normalize_case_stem(file_name)?;
    let (_canonical_root, cases_dir) = ensure_safe_cases_root(root, false)?;
    if !cases_dir.is_dir() {
        return Err(format!(
            "case directory does not exist: {}",
            cases_dir.join(stem).display()
        ));
    }
    let canonical_cases = cases_dir.canonicalize().map_err(|error| error.to_string())?;
    let dir = cases_dir.join(stem);
    let meta = fs::symlink_metadata(&dir).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            format!("case directory does not exist: {}", dir.display())
        } else {
            error.to_string()
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlinked case directory: {}", dir.display()));
    }
    if !meta.is_dir() {
        return Err(format!("case directory does not exist: {}", dir.display()));
    }
    let canonical_dir = dir.canonicalize().map_err(|error| error.to_string())?;
    if !canonical_dir.starts_with(&canonical_cases) {
        return Err("case directory escapes the workspace".to_string());
    }
    let master = dir.join("case.toml");
    let master_meta = fs::symlink_metadata(&master).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            format!("case directory is missing case.toml: {}", dir.display())
        } else {
            error.to_string()
        }
    })?;
    if master_meta.file_type().is_symlink() {
        return Err(format!("refusing symlinked case file: {}", master.display()));
    }
    if !master_meta.is_file() {
        return Err(format!("case directory is missing case.toml: {}", dir.display()));
    }
    Ok(dir)
}

pub fn list_case_files(root: &Path) -> Result<Vec<CaseFile>, String> {
    let (_, case_dir) = ensure_safe_cases_root(root, false)?;
    if !case_dir.is_dir() {
        return Ok(Vec::new());
    }
    let canonical_cases = case_dir.canonicalize().map_err(|error| error.to_string())?;
    let entries = fs::read_dir(&case_dir).map_err(|error| error.to_string())?;
    let mut by_stem: BTreeMap<String, CaseFile> = BTreeMap::new();
    for entry in entries.filter_map(Result::ok) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let path = entry.path();
        let Some(dir_name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if normalize_case_stem(dir_name).ok().as_deref() != Some(dir_name) {
            continue;
        }
        let Ok(canonical_dir) = path.canonicalize() else {
            continue;
        };
        if !canonical_dir.starts_with(&canonical_cases) {
            continue;
        }
        let master = path.join("case.toml");
        let Ok(master_meta) = fs::symlink_metadata(&master) else {
            continue;
        };
        if master_meta.file_type().is_symlink() || !master_meta.is_file() {
            continue;
        }
        if let Ok(cf) = case_dir_metadata(root, path) {
            #[cfg(windows)]
            let dedup_key = cf.name.to_lowercase();
            #[cfg(not(windows))]
            let dedup_key = cf.name.clone();
            by_stem.insert(dedup_key, cf);
        }
    }
    let mut cases: Vec<CaseFile> = by_stem.into_values().collect();
    cases.sort_by_key(|case| case.name.to_lowercase());
    Ok(cases)
}

fn case_dir_metadata(root: &Path, dir: PathBuf) -> Result<CaseFile, String> {
    let stem = dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "case directory name is not valid UTF-8".to_string())?
        .to_string();
    let master = dir.join("case.toml");
    let metadata = fs::metadata(&master)
        .or_else(|_| fs::metadata(&dir))
        .map_err(|error| error.to_string())?;
    Ok(CaseFile {
        name: stem.clone(),
        relative_path: relative_string(root, &dir),
        file_name: stem,
        modified: modified_seconds(&metadata),
    })
}

#[allow(dead_code)]
pub fn case_path(root: &Path, file_name: &str) -> Result<PathBuf, String> {
    let stem = normalize_case_stem(file_name)?;
    Ok(root.join("config").join("cases").join(stem))
}

pub fn read_case_bundle(root: &Path, file_name: &str) -> Result<CaseBundle, String> {
    let dir = resolve_existing_case_dir(root, file_name)?;
    read_case_directory_bundle(&dir)
}

pub fn create_case_bundle(
    root: &Path,
    file_name: &str,
    bundle: &CaseBundle,
) -> Result<CaseFile, String> {
    let stem = normalize_case_stem(file_name)?;
    let (_, cases_dir) = ensure_safe_cases_root(root, true)?;
    let canonical_cases = cases_dir.canonicalize().map_err(|error| error.to_string())?;
    let dir = cases_dir.join(stem);
    crate::case_directory::ensure_not_symlink(&dir, "case directory")?;
    fs::create_dir(&dir).map_err(|error| error.to_string())?;
    let canonical_dir = match dir.canonicalize() {
        Ok(c) if c.starts_with(&canonical_cases) => c,
        _ => {
            let _ = fs::remove_dir_all(&dir);
            return Err("case directory escapes the workspace".to_string());
        }
    };
    let _ = canonical_dir;
    if let Err(error) = write_case_directory_bundle(&dir, bundle) {
        let _ = fs::remove_dir_all(&dir);
        return Err(error);
    }
    case_dir_metadata(root, dir)
}

pub fn save_case_bundle(
    root: &Path,
    file_name: &str,
    bundle: &CaseBundle,
) -> Result<CaseFile, String> {
    let dir = resolve_existing_case_dir(root, file_name)?;
    write_case_directory_bundle_preserving_parked(&dir, bundle)?;
    case_dir_metadata(root, dir)
}

fn is_diagnostics_module_enabled(master: &toml::Value) -> bool {
    let Some(modules) = master.get("modules").and_then(toml::Value::as_table) else {
        return false;
    };
    if let Some(enabled) = modules.get("diagnostics_monitors").and_then(toml::Value::as_bool) {
        return enabled;
    }
    modules
        .get("enabled")
        .and_then(toml::Value::as_array)
        .map(|items| {
            items.iter().any(|item| {
                item.as_str()
                    .map(|s| s.trim().eq_ignore_ascii_case("diagnostics_monitors"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn configured_dir_or_default<'a>(explicit: Option<&'a str>, default: &'a str) -> Option<&'a str> {
    match explicit {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        None => Some(default),
    }
}

pub fn list_result_files(root: &Path, file_name: Option<&str>) -> Result<Vec<ResultFile>, String> {
    let (document, diag_document) = match file_name {
        Some(name) => {
            let dir = resolve_existing_case_dir(root, name)?;
            let master_source =
                fs::read_to_string(dir.join("case.toml")).map_err(|error| error.to_string())?;
            let master = toml::from_str::<toml::Value>(&master_source)
                .map_err(|error| error.to_string())?;
            let diag = if is_diagnostics_module_enabled(&master) {
                let diag_path = dir.join("diagnostics_monitors.toml");
                crate::case_directory::ensure_not_symlink(&diag_path, "case file")?;
                match fs::read_to_string(&diag_path) {
                    Ok(text) => toml::from_str::<toml::Value>(&text).ok(),
                    Err(_) => None,
                }
            } else {
                None
            };
            (master, diag)
        }
        None => (toml::Value::Table(Default::default()), None),
    };
    let output = configured_dir_or_default(
        document
            .get("output")
            .and_then(|table| table.get("directory"))
            .and_then(toml::Value::as_str),
        "PLT",
    );
    let checkpoint = configured_dir_or_default(
        document
            .get("checkpoint")
            .and_then(|table| table.get("directory"))
            .and_then(toml::Value::as_str)
            .or_else(|| {
                document
                    .get("structured")
                    .and_then(|table| table.get("parameters"))
                    .and_then(|table| table.get("checkpoint_dir"))
                    .and_then(toml::Value::as_str)
            }),
        "CHK",
    );
    let average = configured_dir_or_default(
        diag_document
            .as_ref()
            .and_then(|doc| doc.get("time_average"))
            .and_then(|table| table.get("average_directory"))
            .and_then(toml::Value::as_str)
            .or_else(|| {
                document
                    .get("structured")
                    .and_then(|table| table.get("parameters"))
                    .and_then(|table| table.get("average_directory"))
                    .and_then(toml::Value::as_str)
            }),
        "AVG",
    );
    let mut files = Vec::new();
    for (kind, maybe_dir) in [("PLT", output), ("CHK", checkpoint), ("AVG", average)] {
        if let Some(directory) = maybe_dir {
            files.extend(scan_result_directory(root, directory, kind)?);
        }
    }
    let mut seen = std::collections::HashSet::new();
    files.retain(|file| seen.insert(file.relative_path.clone()));
    files.sort_by_key(|file| std::cmp::Reverse(file.modified));
    files.truncate(300);
    Ok(files)
}

fn scan_result_directory(
    root: &Path,
    directory: &str,
    kind: &str,
) -> Result<Vec<ResultFile>, String> {
    let trimmed = directory.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let result_root = root.join(trimmed);
    if !result_root.is_dir() {
        return Ok(Vec::new());
    }
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let result_root = result_root
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if result_root == root {
        return Ok(Vec::new());
    }
    let relative = result_root
        .strip_prefix(&root)
        .map_err(|_| "path escapes the workspace".to_string())?;
    let result_root = resolve_workspace_path(&root, &relative.to_string_lossy())?;
    WalkDir::new(&result_root)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file())
        .filter(|entry| is_result_data(entry.path(), kind))
        .map(|entry| result_metadata(&root, kind, entry.path()))
        .collect()
}

fn is_result_data(path: &Path, kind: &str) -> bool {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    match kind {
        "CHK" => name.starts_with("chk-") && extension == "h5",
        "AVG" => name.starts_with("avg-") && matches!(extension, "h5" | "xmf" | "xdmf"),
        "PLT" => {
            ((name.starts_with("plt-") || name.starts_with("rmhd-"))
                && matches!(extension, "h5" | "xmf" | "xdmf"))
                || matches!(extension, "vtu" | "pvtu" | "vtk" | "vts" | "vtm" | "pvd")
        }
        _ => false,
    }
}

fn result_metadata(root: &Path, kind: &str, path: &Path) -> Result<ResultFile, String> {
    let metadata = fs::metadata(path).map_err(|error| error.to_string())?;
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_lowercase();
    Ok(ResultFile {
        name: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string(),
        relative_path: relative_string(root, path),
        kind: kind.to_string(),
        extension,
        size: metadata.len(),
        modified: modified_seconds(&metadata),
    })
}

pub fn resolve_workspace_path(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let relative_path = Path::new(relative);
    if relative_path.is_absolute()
        || relative_path
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("path must remain inside the workspace".to_string());
    }
    let path = root.join(relative_path);
    let canonical = path.canonicalize().map_err(|error| error.to_string())?;
    if !canonical.starts_with(&root) {
        return Err("path escapes the workspace".to_string());
    }
    Ok(canonical)
}

pub fn environment_status(root: &Path) -> EnvironmentStatus {
    EnvironmentStatus {
        workspace: root.display().to_string(),
        julia: build_julia_version_command(root)
            .ok()
            .and_then(|mut command| output_first_line(&mut command)),
        mpi: command_first_line("mpiexec", &["--version"]),
        cuda: command_first_line(
            "nvidia-smi",
            &["--query-gpu=name,driver_version", "--format=csv,noheader"],
        ),
        paraview: command_first_line("paraview", &["--version"]),
    }
}

fn command_first_line(command: &str, arguments: &[&str]) -> Option<String> {
    let mut cmd = Command::new(command);
    cmd.args(arguments);
    output_first_line(&mut cmd)
}

fn output_first_line(command: &mut Command) -> Option<String> {
    configure_hidden_process(command);
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    if let Some(line) = stdout.lines().find(|line| !line.trim().is_empty()) {
        return Some(line.trim().to_string());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    stderr
        .lines()
        .find(|line| !line.trim().is_empty())
        .map(|line| line.trim().to_string())
}

fn relative_string(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn modified_seconds(metadata: &fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or_else(now_seconds)
}

pub fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_canonical_workspace(path: &Path) -> PathBuf {
        let canonical = path.canonicalize().unwrap();
        #[cfg(windows)]
        let canonical = PathBuf::from(crate::case_directory::clean_windows_path_str(
            &canonical.display().to_string(),
        ));
        canonical
    }

    #[test]
    fn review2_default_workspace_paths_open_without_manual_selection() {
        let root = default_workspace().unwrap();
        assert_eq!(root, expected_canonical_workspace(&root));
        #[cfg(windows)]
        assert!(!root.to_string_lossy().starts_with(r"\\?\"));
        assert!(resolve_workspace_path(&root, "Project.toml").is_ok());
        let raw = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        assert!(resolve_workspace_path(&raw, "Project.toml").is_ok());
        assert!(resolve_workspace_path(&raw, "../outside").is_err());
    }

    struct TestWorkspace(PathBuf);

    impl TestWorkspace {
        fn new() -> Self {
            let root = env::temp_dir().join(format!(
                "simflow-review-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(root.join("config/cases")).unwrap();
            Self(root.canonicalize().unwrap())
        }
    }

    impl Drop for TestWorkspace {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn simple_bundle(master: &str, hydro: &str) -> CaseBundle {
        let mut files = BTreeMap::new();
        files.insert("case.toml".to_string(), master.to_string());
        files.insert("hydro.toml".to_string(), hydro.to_string());
        CaseBundle { files }
    }

    #[test]
    fn review_create_is_exclusive_dotted_names_work_and_parked_modules_survive() {
        let fixture = TestWorkspace::new();
        let initial = simple_bundle(
            "name='case_v1.2'\n[modules]\nenabled=['hydro']\n",
            "[physics]\nequations='compressible'\n",
        );
        let created = create_case_bundle(&fixture.0, "case_v1.2", &initial).unwrap();
        assert_eq!(created.file_name, "case_v1.2");
        assert!(create_case_bundle(&fixture.0, "case_v1.2", &initial).is_err());
        assert!(create_case_bundle(&fixture.0, "case_v1.2.toml", &initial).is_err());

        let listed = list_case_files(&fixture.0).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].file_name, "case_v1.2");

        let dir = case_path(&fixture.0, "case_v1.2").unwrap();
        let parked = dir.join("viscous_turbulence.toml");
        fs::write(&parked, "[physics]\nviscous = true\nprandtl = 0.9\n").unwrap();

        let edited = simple_bundle(
            "name='updated'\n[modules]\nenabled=['hydro']\n",
            "[physics]\nequations='compressible'\n",
        );
        save_case_bundle(&fixture.0, "case_v1.2", &edited).unwrap();
        assert!(parked.is_file());
        assert!(fs::read_to_string(&parked).unwrap().contains("prandtl = 0.9"));

        let reloaded = read_case_bundle(&fixture.0, "case_v1.2").unwrap();
        assert_eq!(reloaded.files.get("case.toml").unwrap(), "name='updated'\n[modules]\nenabled=['hydro']\n");
    }

    #[test]
    fn list_case_files_ignores_flat_toml_files() {
        let fixture = TestWorkspace::new();
        fs::write(fixture.0.join("config/cases/flat_legacy.toml"), "name='flat'\n").unwrap();
        assert!(list_case_files(&fixture.0).unwrap().is_empty());
        assert!(read_case_bundle(&fixture.0, "flat_legacy").is_err());
    }

    #[test]
    fn review_results_follow_configured_directories() {
        let fixture = TestWorkspace::new();
        for (directory, name) in [
            ("outputs/flow", "plt-1-b0.h5"),
            ("restart/states", "chk-1-b0.h5"),
            ("averages/states", "avg-1-b0.h5"),
            ("PLT", "state-1.vtu"),
        ] {
            fs::create_dir_all(fixture.0.join(directory)).unwrap();
            fs::write(fixture.0.join(directory).join(name), b"fixture").unwrap();
        }
        fs::write(fixture.0.join("outputs/flow/geometry-b0.h5"), b"geometry").unwrap();
        fs::write(
            fixture.0.join("outputs/flow/effective_case.toml"),
            b"configuration",
        )
        .unwrap();

        let mut files = BTreeMap::new();
        files.insert(
            "case.toml".to_string(),
            "[modules]\nenabled=['hydro','diagnostics_monitors']\n[output]\ndirectory='outputs/flow'\n[structured.parameters]\ncheckpoint_dir='restart/states'\n".to_string(),
        );
        files.insert(
            "diagnostics_monitors.toml".to_string(),
            "[time_average]\naverage = true\naverage_directory = 'averages/states'\n".to_string(),
        );
        create_case_bundle(&fixture.0, "custom", &CaseBundle { files }).unwrap();
        let results = list_result_files(&fixture.0, Some("custom")).unwrap();
        assert_eq!(results.len(), 3);
        assert!(results
            .iter()
            .any(|file| file.relative_path == "outputs/flow/plt-1-b0.h5" && file.kind == "PLT"));
        assert!(results
            .iter()
            .any(|file| file.relative_path == "restart/states/chk-1-b0.h5" && file.kind == "CHK"));
        assert!(results
            .iter()
            .any(|file| file.relative_path == "averages/states/avg-1-b0.h5" && file.kind == "AVG"));
        assert_eq!(
            fs::read(fixture.0.join("outputs/flow/geometry-b0.h5")).unwrap(),
            b"geometry"
        );
        assert_eq!(list_result_files(&fixture.0, None).unwrap().len(), 1);
    }

    #[test]
    fn review_results_allow_internal_absolute_paths_and_reject_escape() {
        let fixture = TestWorkspace::new();
        let outside = TestWorkspace::new();
        fs::create_dir_all(fixture.0.join("outputs")).unwrap();
        fs::write(fixture.0.join("outputs/plt-1-b0.h5"), b"fixture").unwrap();
        let absolute = fixture.0.join("outputs").display().to_string();
        let bundle = simple_bundle(&format!("[output]\ndirectory='{absolute}'\n"), "");
        create_case_bundle(&fixture.0, "absolute", &bundle).unwrap();
        assert_eq!(
            list_result_files(&fixture.0, Some("absolute"))
                .unwrap()
                .len(),
            1
        );
        let escape_bundle = simple_bundle(&format!("[output]\ndirectory='{}'\n", outside.0.display()), "");
        create_case_bundle(&fixture.0, "escape", &escape_bundle).unwrap();
        assert!(list_result_files(&fixture.0, Some("escape")).is_err());
    }

    #[test]
    fn case_paths_reject_directory_traversal() {
        let root = Path::new("C:/workspace");
        assert!(case_path(root, "sod").is_ok());
        assert!(case_path(root, "sod.toml").is_ok());
        assert!(case_path(root, "mach0.8").is_ok());
        assert!(case_path(root, "../sod.toml").is_err());
        assert!(case_path(root, "sod.jl").is_ok());
        assert!(case_path(root, "foo..toml").is_err());
        assert!(case_path(root, "bad/name.toml").is_err());
    }

    #[test]
    fn repository_is_a_valid_workspace() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let validated = validate_workspace(&root).unwrap();
        assert_eq!(validated, expected_canonical_workspace(&root));
        #[cfg(windows)]
        assert!(!validated.to_string_lossy().starts_with(r"\\?\"));
    }

    #[test]
    fn results_discover_rmhd_outputs_and_ignore_geometry() {
        let fixture = TestWorkspace::new();
        fs::create_dir_all(fixture.0.join("outputs/rmhd")).unwrap();
        fs::write(fixture.0.join("outputs/rmhd/rmhd-000001.h5"), b"h5").unwrap();
        fs::write(fixture.0.join("outputs/rmhd/rmhd-000001.xdmf"), b"xdmf").unwrap();
        fs::write(fixture.0.join("outputs/rmhd/geometry-b0.h5"), b"geom").unwrap();

        let bundle = simple_bundle(
            "[modules]\nenabled=['relativistic_mhd']\n[output]\ndirectory='outputs/rmhd'\n",
            "",
        );
        create_case_bundle(&fixture.0, "rmhd_out", &bundle).unwrap();
        let results = list_result_files(&fixture.0, Some("rmhd_out")).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results
            .iter()
            .any(|f| f.relative_path == "outputs/rmhd/rmhd-000001.h5" && f.kind == "PLT"));
        assert!(results
            .iter()
            .any(|f| f.relative_path == "outputs/rmhd/rmhd-000001.xdmf" && f.kind == "PLT"));
    }

    #[test]
    fn results_skip_empty_or_root_dirs_and_ignore_parked_diagnostics_file() {
        let fixture = TestWorkspace::new();
        for (dir, name) in [
            ("PLT", "plt-1-b0.h5"),
            ("CHK", "chk-1-b0.h5"),
            ("averages/parked", "avg-1-b0.h5"),
            ("nested", "plt-9-b0.h5"),
        ] {
            fs::create_dir_all(fixture.0.join(dir)).unwrap();
            fs::write(fixture.0.join(dir).join(name), b"data").unwrap();
        }

        // Case A: empty output/checkpoint dirs + disabled diagnostics_monitors with escaping parked path
        let mut files_a = BTreeMap::new();
        files_a.insert(
            "case.toml".to_string(),
            "[modules]\nenabled=['hydro']\n[output]\ndirectory=''\n[checkpoint]\ndirectory='   '\n".to_string(),
        );
        files_a.insert(
            "diagnostics_monitors.toml".to_string(),
            "[time_average]\naverage_directory='../outside'\n".to_string(),
        );
        create_case_bundle(&fixture.0, "case_a", &CaseBundle { files: files_a }).unwrap();
        assert!(list_result_files(&fixture.0, Some("case_a")).unwrap().is_empty());

        // Case B: dot root dirs
        let bundle_b = simple_bundle(
            "[modules]\nenabled=['hydro']\n[output]\ndirectory='.'\n[checkpoint]\ndirectory='.'\n",
            "",
        );
        create_case_bundle(&fixture.0, "case_b", &bundle_b).unwrap();
        assert!(list_result_files(&fixture.0, Some("case_b")).unwrap().is_empty());

        // Case C: explicit diagnostics_monitors = false overrides enabled = ["diagnostics_monitors"]
        let mut files_c = BTreeMap::new();
        files_c.insert(
            "case.toml".to_string(),
            "[modules]\nenabled=['hydro','diagnostics_monitors']\ndiagnostics_monitors=false\n[output]\ndirectory='none1'\n[checkpoint]\ndirectory='none2'\n".to_string(),
        );
        files_c.insert(
            "diagnostics_monitors.toml".to_string(),
            "[time_average]\naverage_directory='averages/parked'\n".to_string(),
        );
        create_case_bundle(&fixture.0, "case_c", &CaseBundle { files: files_c }).unwrap();
        assert!(list_result_files(&fixture.0, Some("case_c")).unwrap().is_empty());

        // Case D: boolean diagnostics_monitors = true enables diagnostics_monitors.toml lookup
        let mut files_d = BTreeMap::new();
        files_d.insert(
            "case.toml".to_string(),
            "[modules]\nhydro=true\ndiagnostics_monitors=true\n[output]\ndirectory='none1'\n[checkpoint]\ndirectory='none2'\n".to_string(),
        );
        files_d.insert(
            "diagnostics_monitors.toml".to_string(),
            "[time_average]\naverage_directory='averages/parked'\n".to_string(),
        );
        create_case_bundle(&fixture.0, "case_d", &CaseBundle { files: files_d }).unwrap();
        let results_d = list_result_files(&fixture.0, Some("case_d")).unwrap();
        assert_eq!(results_d.len(), 1);
        assert_eq!(results_d[0].relative_path, "averages/parked/avg-1-b0.h5");
    }

    #[test]
    fn list_case_files_skips_invalid_case_directory_names() {
        let fixture = TestWorkspace::new();
        let valid_dir = fixture.0.join("config").join("cases").join("valid_case");
        let space_dir = fixture.0.join("config").join("cases").join("bad name");
        let dot_dir = fixture.0.join("config").join("cases").join(".hidden");
        for dir in [&valid_dir, &space_dir, &dot_dir] {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("case.toml"), "name='x'\n").unwrap();
        }
        let cases = list_case_files(&fixture.0).unwrap();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].name, "valid_case");
    }

    #[test]
    fn output_first_line_rejects_nonzero_exit_and_list_cases_handles_missing_dir() {
        #[cfg(windows)]
        let mut fail_cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "echo fake error 1>&2 & echo fake stdout & exit 1"]);
            c
        };
        #[cfg(unix)]
        let mut fail_cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "echo fake error >&2; echo fake stdout; exit 1"]);
            c
        };
        assert_eq!(output_first_line(&mut fail_cmd), None);

        #[cfg(windows)]
        let mut ok_stderr_cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "echo ok_stderr>&2&exit 0"]);
            c
        };
        #[cfg(unix)]
        let mut ok_stderr_cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "echo ok_stderr >&2"]);
            c
        };
        assert_eq!(output_first_line(&mut ok_stderr_cmd).as_deref(), Some("ok_stderr"));

        let missing_cases_ws = TestWorkspace::new();
        fs::remove_dir_all(missing_cases_ws.0.join("config")).unwrap();
        assert!(list_case_files(&missing_cases_ws.0).unwrap().is_empty());
    }

    #[test]
    fn save_case_bundle_preserves_parked_module_file_with_stale_bundle_copy() {
        let fixture = TestWorkspace::new();
        let initial = simple_bundle(
            "name='park_test'\n[modules]\nenabled=['hydro']\n",
            "[physics]\nequations='compressible'\n",
        );
        create_case_bundle(&fixture.0, "park_test", &initial).unwrap();
        let dir = case_path(&fixture.0, "park_test").unwrap();
        let parked_path = dir.join("viscous_turbulence.toml");
        fs::write(&parked_path, "[physics]\nviscous = true\nprandtl = 0.72\n").unwrap();

        let mut bundle = read_case_bundle(&fixture.0, "park_test").unwrap();
        assert!(bundle.files.contains_key("viscous_turbulence.toml"));

        let disk_edited = "# external parked edit\n[physics]\nviscous = true\nprandtl = 0.91\n";
        fs::write(&parked_path, disk_edited).unwrap();
        bundle.files.insert(
            "case.toml".to_string(),
            "name='park_test_v2'\n[modules]\nenabled=['hydro']\n".to_string(),
        );

        save_case_bundle(&fixture.0, "park_test", &bundle).unwrap();
        assert_eq!(fs::read_to_string(&parked_path).unwrap(), disk_edited);
        assert_eq!(
            fs::read_to_string(dir.join("case.toml")).unwrap(),
            "name='park_test_v2'\n[modules]\nenabled=['hydro']\n"
        );
    }

    fn try_symlink_dir(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        let res = std::os::unix::fs::symlink(target, link);
        #[cfg(windows)]
        let res = std::os::windows::fs::symlink_dir(target, link);
        match res {
            Ok(()) => true,
            Err(err)
                if err.kind() == std::io::ErrorKind::PermissionDenied
                    || err.raw_os_error() == Some(1314) =>
            {
                false
            }
            Err(err) => panic!("unexpected symlink error: {err}"),
        }
    }

    #[test]
    fn uppercase_diagnostics_monitors_key_does_not_enable_lookup_and_symlinks_are_refused() {
        let fixture = TestWorkspace::new();
        fs::create_dir_all(fixture.0.join("averages/parked")).unwrap();
        fs::write(fixture.0.join("averages/parked/avg-1-b0.h5"), b"data").unwrap();
        let mut files = BTreeMap::new();
        files.insert(
            "case.toml".to_string(),
            "[modules]\nhydro=true\nDIAGNOSTICS_MONITORS=true\n[output]\ndirectory='none1'\n[checkpoint]\ndirectory='none2'\n".to_string(),
        );
        files.insert(
            "diagnostics_monitors.toml".to_string(),
            "[time_average]\naverage_directory='averages/parked'\n".to_string(),
        );
        create_case_bundle(&fixture.0, "upper_key", &CaseBundle { files }).unwrap();
        assert!(list_result_files(&fixture.0, Some("upper_key")).unwrap().is_empty());

        let outside = TestWorkspace::new();
        let outside_dir = outside.0.join("outside_case");
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(outside_dir.join("case.toml"), "name='escaped'\n").unwrap();
        let sym_case = fixture.0.join("config/cases/linked_case");
        if try_symlink_dir(&outside_dir, &sym_case) {
            let listed = list_case_files(&fixture.0).unwrap();
            assert!(!listed.iter().any(|c| c.file_name == "linked_case"));
            let err = resolve_existing_case_dir(&fixture.0, "linked_case").unwrap_err();
            assert!(err.contains("symlinked") || err.contains("escapes"), "unexpected error: {err}");
        } else {
            #[cfg(windows)]
            {
                let status = Command::new("cmd")
                    .arg("/C")
                    .arg("mklink")
                    .arg("/J")
                    .arg(&sym_case)
                    .arg(&outside_dir)
                    .status();
                if matches!(status, Ok(s) if s.success()) {
                    let listed = list_case_files(&fixture.0).unwrap();
                    assert!(!listed.iter().any(|c| c.file_name == "linked_case"));
                    let err = resolve_existing_case_dir(&fixture.0, "linked_case").unwrap_err();
                    assert!(
                        err.contains("symlinked") || err.contains("escapes"),
                        "unexpected junction error: {err}"
                    );
                    let _ = fs::remove_dir(&sym_case);
                }
            }
        }
    }
}
