use crate::model::CaseBundle;
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use toml::Value;

#[derive(Debug)]
pub struct JuliaRuntimeSpec {
    pub program: PathBuf,
    pub env_set: Vec<(String, String)>,
    pub env_remove: Vec<String>,
}

pub fn resolve_julia_runtime(root: &Path) -> Result<JuliaRuntimeSpec, String> {
    resolve_julia_runtime_with_env(root, |key| env::var_os(key), cfg!(windows))
}

#[allow(dead_code)]
pub(crate) fn clean_windows_path_str(raw: &str) -> String {
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw.to_string()
    }
}

fn clean_os_path_str(path: &Path, is_windows: bool) -> String {
    let raw = path.display().to_string();
    if is_windows {
        clean_windows_path_str(&raw).replace('/', r"\")
    } else {
        raw
    }
}

fn normalize_os_path(path: PathBuf, is_windows: bool) -> PathBuf {
    if is_windows {
        PathBuf::from(clean_os_path_str(&path, true))
    } else {
        path
    }
}

fn join_relative_components(base: &Path, rel: &str, is_windows: bool) -> PathBuf {
    let mut out = normalize_os_path(base.to_path_buf(), is_windows);
    for part in rel.split(['/', '\\']).filter(|p| !p.is_empty() && *p != ".") {
        out.push(part);
    }
    normalize_os_path(out, is_windows)
}

fn expand_tilde<F: Fn(&str) -> Option<OsString>>(
    raw: &str,
    env_get: &F,
    is_windows: bool,
) -> PathBuf {
    let home = if is_windows {
        env_get("USERPROFILE").or_else(|| env_get("HOME"))
    } else {
        env_get("HOME").or_else(|| env_get("USERPROFILE"))
    };
    if raw == "~" {
        if let Some(dir) = home {
            return normalize_os_path(PathBuf::from(dir), is_windows);
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(dir) = home {
            return join_relative_components(&PathBuf::from(dir), rest, is_windows);
        }
    }
    normalize_os_path(PathBuf::from(raw), is_windows)
}

fn default_cache_base<F: Fn(&str) -> Option<OsString>>(
    root: &Path,
    cache_rel: &str,
    env_get: &F,
    is_windows: bool,
) -> PathBuf {
    if is_windows {
        join_relative_components(root, cache_rel, true)
    } else if let Some(home) = env_get("HOME").filter(|value| !value.is_empty()) {
        join_relative_components(&PathBuf::from(home), cache_rel, false)
    } else {
        join_relative_components(root, cache_rel, false)
    }
}

fn resolve_path_against(path: PathBuf, base_dir: &Path, is_windows: bool) -> PathBuf {
    if path.is_relative() {
        let mut out = normalize_os_path(base_dir.to_path_buf(), is_windows);
        out.push(path);
        normalize_os_path(out, is_windows)
    } else {
        normalize_os_path(path, is_windows)
    }
}

pub(crate) fn resolve_julia_runtime_with_env<F>(
    root: &Path,
    env_get: F,
    is_windows: bool,
) -> Result<JuliaRuntimeSpec, String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let cwd = env::current_dir().ok();
    resolve_julia_runtime_with_env_and_cwd(root, cwd.as_deref(), env_get, is_windows)
}

pub(crate) fn resolve_julia_runtime_with_env_and_cwd<F>(
    root: &Path,
    cwd: Option<&Path>,
    env_get: F,
    is_windows: bool,
) -> Result<JuliaRuntimeSpec, String>
where
    F: Fn(&str) -> Option<OsString>,
{
    for key in ["JULIA_MPI_HAS_CUDA", "JULIA_MPI_HAS_ROCM"] {
        if env_get(key).is_some() {
            return Err("MPI accelerator capability overrides are forbidden".to_string());
        }
    }

    let clean_root = normalize_os_path(root.to_path_buf(), is_windows);
    let fallback_cwd = cwd.unwrap_or(&clean_root);

    if let Some(explicit) = env_get("SIMFLOW_JULIA_BIN") {
        let trimmed = explicit.to_string_lossy().trim().to_string();
        if !trimmed.is_empty() {
            let bin_path = expand_tilde(&trimmed, &env_get, is_windows);
            let resolved = if bin_path.is_relative() && bin_path.components().count() > 1 {
                resolve_path_against(bin_path, fallback_cwd, is_windows)
            } else {
                normalize_os_path(bin_path, is_windows)
            };
            return Ok(JuliaRuntimeSpec {
                program: resolved,
                env_set: Vec::new(),
                env_remove: Vec::new(),
            });
        }
    }

    let catalog_path = clean_root.join("environments").join("stable").join("catalog.toml");
    if let Ok(text) = fs::read_to_string(&catalog_path) {
        if let Ok(Value::Table(catalog)) = toml::from_str::<Value>(&text) {
            let os_key = if is_windows { "windows" } else { "linux" };
            let prefs_rel = catalog
                .get("preferences")
                .and_then(Value::as_str)
                .unwrap_or("environments/stable/preferences-cuda124");
            if let Some(os_table) = catalog.get(os_key).and_then(Value::as_table) {
                if let (Some(cache_rel), Some(runtime_rel), Some(depot_rel)) = (
                    os_table.get("cache").and_then(Value::as_str),
                    os_table.get("runtime").and_then(Value::as_str),
                    os_table.get("depot").and_then(Value::as_str),
                ) {
                    let base = env_get("SIMFLOW_STABLE_HOME")
                        .map(|value| value.to_string_lossy().trim().to_string())
                        .filter(|value| !value.is_empty())
                        .map(|trimmed| {
                            resolve_path_against(
                                expand_tilde(&trimmed, &env_get, is_windows),
                                fallback_cwd,
                                is_windows,
                            )
                        })
                        .unwrap_or_else(|| {
                            resolve_path_against(
                                default_cache_base(&clean_root, cache_rel, &env_get, is_windows),
                                fallback_cwd,
                                is_windows,
                            )
                        });
                    let julia_bin = join_relative_components(&base, runtime_rel, is_windows);
                    let depot = join_relative_components(&base, depot_rel, is_windows);
                    let prefs = join_relative_components(&clean_root, prefs_rel, is_windows);
                    if julia_bin.is_file() && depot.is_dir() && prefs.is_dir() {
                        let sep = if is_windows { ";" } else { ":" };
                        let prefs_str = clean_os_path_str(&prefs, is_windows);
                        let depot_str = clean_os_path_str(&depot, is_windows);
                        let load_path = format!("@{sep}{prefs_str}{sep}@stdlib");
                        let mut env_set = vec![
                            ("JULIA_DEPOT_PATH".to_string(), depot_str),
                            ("JULIA_LOAD_PATH".to_string(), load_path),
                            ("JULIA_PKG_PRECOMPILE_AUTO".to_string(), "0".to_string()),
                            ("JULIA_PKG_OFFLINE".to_string(), "true".to_string()),
                        ];
                        let cuda_rel = os_table
                            .get("cuda_cache")
                            .and_then(Value::as_str)
                            .unwrap_or("cache-cuda124");
                        let cuda_cache = join_relative_components(&base, cuda_rel, is_windows);
                        let _ = fs::create_dir_all(&cuda_cache);
                        if cuda_cache.is_dir() {
                            env_set.push((
                                "CUDA_CACHE_PATH".to_string(),
                                clean_os_path_str(&cuda_cache, is_windows),
                            ));
                        }
                        let tmp_rel = os_table
                            .get("tmp")
                            .and_then(Value::as_str)
                            .or_else(|| if is_windows { None } else { Some("tmp") });
                        if let Some(tmp_rel) = tmp_rel {
                            let tmp_dir = if is_windows {
                                join_relative_components(&clean_root, tmp_rel, true)
                            } else {
                                join_relative_components(&base, tmp_rel, false)
                            };
                            let _ = fs::create_dir_all(&tmp_dir);
                            if tmp_dir.is_dir() {
                                let tmp_str = clean_os_path_str(&tmp_dir, is_windows);
                                if is_windows {
                                    env_set.push(("TEMP".to_string(), tmp_str.clone()));
                                    env_set.push(("TMP".to_string(), tmp_str));
                                } else {
                                    env_set.push(("TMPDIR".to_string(), tmp_str));
                                }
                            }
                        }
                        let env_remove = vec![
                            "JULIA_PROJECT".to_string(),
                            "JULIA_CUDA_VERSION".to_string(),
                            "JULIA_CUDA_USE_BINARYBUILDER".to_string(),
                            "JULIA_CUDA_USE_COMPAT".to_string(),
                        ];
                        return Ok(JuliaRuntimeSpec {
                            program: julia_bin,
                            env_set,
                            env_remove,
                        });
                    }
                }
            }
        }
    }

    Ok(JuliaRuntimeSpec {
        program: PathBuf::from("julia"),
        env_set: Vec::new(),
        env_remove: Vec::new(),
    })
}

pub fn apply_julia_env(command: &mut Command, spec: &JuliaRuntimeSpec) {
    for key in &spec.env_remove {
        command.env_remove(key);
    }
    for (key, value) in &spec.env_set {
        command.env(key, value);
    }
}

pub fn build_julia_command(root: &Path, args: &[&str]) -> Result<Command, String> {
    let clean_root = normalize_os_path(root.to_path_buf(), cfg!(windows));
    let spec = resolve_julia_runtime(&clean_root)?;
    let mut command = Command::new(&spec.program);
    command.current_dir(&clean_root);
    apply_julia_env(&mut command, &spec);
    command.args(args);
    Ok(command)
}

pub(crate) fn build_julia_version_command_with_env<F>(
    root: &Path,
    env_get: F,
    is_windows: bool,
) -> Result<Command, String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let clean_root = normalize_os_path(root.to_path_buf(), is_windows);
    let spec = resolve_julia_runtime_with_env(&clean_root, env_get, is_windows)?;
    let mut command = Command::new(&spec.program);
    command.arg("--version");
    Ok(command)
}

pub fn build_julia_version_command(root: &Path) -> Result<Command, String> {
    build_julia_version_command_with_env(root, |key| env::var_os(key), cfg!(windows))
}

pub fn build_mpi_solver_command(
    root: &Path,
    mpi_ranks: u16,
    case_path: &Path,
) -> Result<Command, String> {
    let clean_root = normalize_os_path(root.to_path_buf(), cfg!(windows));
    let clean_case = normalize_os_path(case_path.to_path_buf(), cfg!(windows));
    let spec = resolve_julia_runtime(&clean_root)?;
    if mpi_ranks > 1 {
        let mut command = Command::new("mpiexec");
        command.current_dir(&clean_root);
        apply_julia_env(&mut command, &spec);
        command
            .arg("-n")
            .arg(mpi_ranks.to_string())
            .arg(&spec.program)
            .arg("--project=.")
            .arg("--startup-file=no")
            .arg("--history-file=no")
            .arg("bin/run_case.jl")
            .arg(&clean_case);
        Ok(command)
    } else {
        let mut command = Command::new(&spec.program);
        command.current_dir(&clean_root);
        apply_julia_env(&mut command, &spec);
        command
            .arg("--project=.")
            .arg("--startup-file=no")
            .arg("--history-file=no")
            .arg("bin/run_case.jl")
            .arg(&clean_case);
        Ok(command)
    }
}

#[cfg(test)]
pub fn build_custom_julia_query(root: &Path, program: &OsStr, args: &[&str]) -> Command {
    let mut command = Command::new(program);
    command.current_dir(root).args(args);
    command.env("JULIA_PKG_OFFLINE", "true");
    command
}

pub fn normalize_case_stem(file_name: &str) -> Result<&str, String> {
    let mut stem = file_name;
    while let Some(stripped) = stem.strip_suffix(".toml") {
        stem = stripped;
    }
    let valid_chars = !stem.is_empty()
        && stem
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "._-".contains(character));
    if !valid_chars || stem.contains("..") || stem.starts_with('.') || stem.ends_with('.') {
        return Err(
            "case name must use ASCII letters, numbers, '.', '_' or '-' without leading/trailing '.' or path traversal"
                .to_string(),
        );
    }
    Ok(stem)
}

pub fn validate_bundle_filename(name: &str) -> Result<&str, String> {
    let Some(stem) = name.strip_suffix(".toml") else {
        return Err(format!("invalid case file name '{name}': expected <module>.toml"));
    };
    if stem.is_empty()
        || !stem
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_' || character == '-')
    {
        return Err(format!(
            "invalid case file name '{name}': stem must use ASCII letters, numbers, '_' or '-'"
        ));
    }
    Ok(name)
}

pub(crate) fn ensure_not_symlink(path: &Path, label: &str) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlinked {label}: {}", path.display()));
        }
    }
    Ok(())
}

pub fn read_case_directory_bundle(dir: &Path) -> Result<CaseBundle, String> {
    ensure_not_symlink(dir, "case directory")?;
    if !dir.is_dir() {
        return Err(format!("case directory does not exist: {}", dir.display()));
    }
    let master_path = dir.join("case.toml");
    ensure_not_symlink(&master_path, "case file")?;
    if !master_path.is_file() {
        return Err(format!(
            "case directory is missing case.toml: {}",
            dir.display()
        ));
    }
    let mut files = BTreeMap::new();
    let entries = fs::read_dir(dir).map_err(|error| error.to_string())?;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(OsStr::to_str) != Some("toml") {
            continue;
        }
        let Some(name) = path.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if validate_bundle_filename(name).is_err() {
            continue;
        }
        let ft = entry.file_type().map_err(|error| error.to_string())?;
        if ft.is_symlink() {
            return Err(format!("refusing symlinked case file: {}", path.display()));
        }
        if !ft.is_file() {
            continue;
        }
        let content = fs::read_to_string(&path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        files.insert(name.to_string(), content);
    }
    Ok(CaseBundle { files })
}

#[derive(Deserialize)]
struct DesktopContract {
    case_master_file: String,
    module_order: Vec<String>,
    module_dependencies: BTreeMap<String, Vec<String>>,
}

fn desktop_contract() -> &'static DesktopContract {
    static CONTRACT: OnceLock<DesktopContract> = OnceLock::new();
    CONTRACT.get_or_init(|| {
        serde_json::from_str(include_str!("../../../config/desktop_contract.json"))
            .expect("valid embedded config/desktop_contract.json")
    })
}

fn is_known_module_filename(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".toml") else {
        return false;
    };
    desktop_contract().module_order.iter().any(|id| id == stem)
}

fn active_module_files_from_master(master_source: &str) -> Option<HashSet<String>> {
    let contract = desktop_contract();
    let parsed = toml::from_str::<Value>(master_source).ok()?;
    let modules = parsed.get("modules")?.as_table()?;
    if modules.is_empty() {
        return None;
    }

    let mut requested: HashSet<String> = HashSet::new();
    let mut explicit_disabled: HashSet<String> = HashSet::new();
    let used_enabled = modules.contains_key("enabled");

    if let Some(enabled_value) = modules.get("enabled") {
        let entries = enabled_value.as_array()?;
        for entry in entries {
            let raw = entry.as_str()?.trim().to_ascii_lowercase();
            if !contract.module_order.iter().any(|id| id == &raw) {
                return None;
            }
            requested.insert(raw);
        }
    }

    for (key, value) in modules {
        if key == "enabled" {
            continue;
        }
        if !contract.module_order.iter().any(|id| id == key) {
            return None;
        }
        let flag = value.as_bool()?;
        if flag {
            requested.insert(key.clone());
            explicit_disabled.remove(key);
        } else {
            explicit_disabled.insert(key.clone());
            requested.remove(key);
        }
    }

    if !used_enabled {
        let mut queue: Vec<String> = requested.iter().cloned().collect();
        while let Some(id) = queue.pop() {
            if let Some(deps) = contract.module_dependencies.get(&id) {
                for dep in deps {
                    if explicit_disabled.contains(dep.as_str()) {
                        return None;
                    }
                    if requested.insert(dep.clone()) {
                        queue.push(dep.clone());
                    }
                }
            }
        }
    }

    if requested.is_empty() {
        return None;
    }

    let mut files = HashSet::with_capacity(requested.len() + 1);
    files.insert(contract.case_master_file.clone());
    for id in requested {
        files.insert(format!("{id}.toml"));
    }
    Some(files)
}

fn write_bundle_files_atomically(dir: &Path, entries: &[(&str, &str)]) -> Result<(), String> {
    ensure_not_symlink(dir, "case directory")?;
    for &(name, _) in entries {
        ensure_not_symlink(&dir.join(name), "case file")?;
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(entries.len());
    for &(name, content) in entries {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!(".simflow-tmp-{pid}-{seq}-{name}"));
        let target_path = dir.join(name);
        if let Err(error) = fs::write(&tmp_path, content) {
            for (created_tmp, _) in &staged {
                let _ = fs::remove_file(created_tmp);
            }
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to write {}: {error}", target_path.display()));
        }
        staged.push((tmp_path, target_path));
    }
    for (idx, (tmp_path, target_path)) in staged.iter().enumerate() {
        if let Err(error) = ensure_not_symlink(target_path, "case file") {
            for (rem_tmp, _) in &staged[idx..] {
                let _ = fs::remove_file(rem_tmp);
            }
            return Err(error);
        }
        if let Err(error) = fs::rename(tmp_path, target_path) {
            for (rem_tmp, _) in &staged[idx..] {
                let _ = fs::remove_file(rem_tmp);
            }
            return Err(format!("failed to commit {}: {error}", target_path.display()));
        }
    }
    Ok(())
}

pub fn write_case_directory_bundle(dir: &Path, bundle: &CaseBundle) -> Result<(), String> {
    if !bundle.files.contains_key("case.toml") {
        return Err("case bundle must contain case.toml".to_string());
    }
    for name in bundle.files.keys() {
        validate_bundle_filename(name)?;
    }
    ensure_not_symlink(dir, "case directory")?;
    fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    let entries: Vec<(&str, &str)> = bundle
        .files
        .iter()
        .map(|(name, content)| (name.as_str(), content.as_str()))
        .collect();
    write_bundle_files_atomically(dir, &entries)
}

pub fn write_case_directory_bundle_preserving_parked(
    dir: &Path,
    bundle: &CaseBundle,
) -> Result<(), String> {
    let Some(master_source) = bundle.files.get("case.toml") else {
        return Err("case bundle must contain case.toml".to_string());
    };
    for name in bundle.files.keys() {
        validate_bundle_filename(name)?;
    }
    ensure_not_symlink(dir, "case directory")?;
    fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    let active_files = active_module_files_from_master(master_source);
    let entries: Vec<(&str, &str)> = bundle
        .files
        .iter()
        .filter(|(name, _)| match &active_files {
            Some(active) if is_known_module_filename(name) => active.contains(name.as_str()),
            _ => true,
        })
        .map(|(name, content)| (name.as_str(), content.as_str()))
        .collect();
    write_bundle_files_atomically(dir, &entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::TempDir;

    #[test]
    fn bundle_round_trip_preserves_unknown_keys_non_tables_and_parked_files() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("case_a");
        fs::create_dir_all(&dir).unwrap();
        let parked_text = "# parked file comment\n[physics]\nviscous = true\nprandtl = 0.9\n";
        fs::write(dir.join("viscous_turbulence.toml"), parked_text).unwrap();

        let mut files = BTreeMap::new();
        let master = "# keep comment\nname = 'case_a'\nbogus_unknown_key = 42\n[modules]\nenabled = ['hydro']\n";
        let hydro = "physics = 'not_a_table'\n[numerics]\norder = 7\n";
        files.insert("case.toml".to_string(), master.to_string());
        files.insert("hydro.toml".to_string(), hydro.to_string());
        write_case_directory_bundle(&dir, &CaseBundle { files: files.clone() }).unwrap();

        assert_eq!(fs::read_to_string(dir.join("viscous_turbulence.toml")).unwrap(), parked_text);
        let read_back = read_case_directory_bundle(&dir).unwrap();
        assert_eq!(read_back.files.get("case.toml").unwrap(), master);
        assert_eq!(read_back.files.get("hydro.toml").unwrap(), hydro);
        assert_eq!(read_back.files.get("viscous_turbulence.toml").unwrap(), parked_text);
    }

    #[test]
    fn write_bundle_rejects_missing_master_and_invalid_filenames() {
        let tmp = TempDir::new().unwrap();
        let mut no_master = BTreeMap::new();
        no_master.insert("hydro.toml".to_string(), "[numerics]\norder = 2\n".to_string());
        assert!(write_case_directory_bundle(tmp.path(), &CaseBundle { files: no_master }).is_err());

        for bad in ["../evil.toml", "sub/hydro.toml", "notes.txt", ".toml", "a.b.toml"] {
            assert!(validate_bundle_filename(bad).is_err(), "expected {bad} to fail");
            let mut bundle = BTreeMap::new();
            bundle.insert("case.toml".to_string(), "name = 'x'\n".to_string());
            bundle.insert(bad.to_string(), "".to_string());
            assert!(write_case_directory_bundle(tmp.path(), &CaseBundle { files: bundle }).is_err());
        }
        assert_eq!(validate_bundle_filename("case.toml").unwrap(), "case.toml");
        assert_eq!(validate_bundle_filename("diagnostics_monitors.toml").unwrap(), "diagnostics_monitors.toml");
    }

    #[test]
    fn normalize_case_stem_accepts_dotted_names_and_rejects_invalid() {
        assert_eq!(normalize_case_stem("mach0.8").unwrap(), "mach0.8");
        assert_eq!(normalize_case_stem("case_v1.2").unwrap(), "case_v1.2");
        assert_eq!(normalize_case_stem("case_v1.2.toml").unwrap(), "case_v1.2");
        assert_eq!(normalize_case_stem("demo.toml.toml").unwrap(), "demo");
        for bad in ["", ".hidden", "foo.", "foo..toml", "../sod", "a/b", "bad space"] {
            assert!(normalize_case_stem(bad).is_err(), "expected {bad} to fail");
        }
    }

    #[test]
    fn read_bundle_skips_stray_toml_files_and_roundtrips() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("stray_case");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("case.toml"), "name = 'stray_case'\n").unwrap();
        fs::write(dir.join("hydro.toml"), "[physics]\nequations = 'compressible'\n").unwrap();
        fs::write(dir.join("case.bak.toml"), "backup = true\n").unwrap();
        fs::write(dir.join("notes 1.toml"), "note = 'ignored'\n").unwrap();

        let bundle = read_case_directory_bundle(&dir).unwrap();
        assert_eq!(bundle.files.len(), 2);
        assert!(bundle.files.contains_key("case.toml"));
        assert!(bundle.files.contains_key("hydro.toml"));
        assert!(!bundle.files.contains_key("case.bak.toml"));
        assert!(!bundle.files.contains_key("notes 1.toml"));

        write_case_directory_bundle(&dir, &bundle).unwrap();
        assert_eq!(fs::read_to_string(dir.join("case.bak.toml")).unwrap(), "backup = true\n");
        assert_eq!(fs::read_to_string(dir.join("notes 1.toml")).unwrap(), "note = 'ignored'\n");
    }

    #[test]
    fn resolve_julia_runtime_resolves_relative_stable_home_against_cwd() {
        let ws_tmp = TempDir::new().unwrap();
        let cwd_tmp = TempDir::new().unwrap();
        let root = ws_tmp.path();
        let launcher_cwd = cwd_tmp.path();
        let stable_home = launcher_cwd.join("rel_stable");
        let bin_dir = stable_home.join("bin");
        let depot_dir = stable_home.join("depot");
        let prefs_dir = root.join("environments/stable/prefs");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&depot_dir).unwrap();
        fs::create_dir_all(&prefs_dir).unwrap();
        fs::create_dir_all(root.join("environments/stable")).unwrap();
        fs::write(bin_dir.join("julia"), "").unwrap();
        fs::write(
            root.join("environments/stable/catalog.toml"),
            "preferences = 'environments/stable/prefs'\n[linux]\ncache = '.tmp/cache'\nruntime = 'bin/julia'\ndepot = 'depot'\n",
        )
        .unwrap();

        let env_map = HashMap::from([("SIMFLOW_STABLE_HOME", OsString::from("rel_stable"))]);
        let spec = resolve_julia_runtime_with_env_and_cwd(
            root,
            Some(launcher_cwd),
            |key| env_map.get(key).cloned(),
            false,
        )
        .unwrap();
        assert!(spec.program.is_absolute());
        assert_eq!(spec.program, bin_dir.join("julia"));
        assert!(spec
            .env_set
            .iter()
            .any(|(k, v)| k == "JULIA_DEPOT_PATH" && v == &depot_dir.display().to_string()));
    }

    #[test]
    fn resolve_julia_runtime_expands_tilde_and_rejects_mpi_overrides() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        let fake_home = root.join("home_dir");
        let stable_home = fake_home.join("custom_stable");
        let bin_dir = stable_home.join("bin");
        let depot_dir = stable_home.join("depot");
        let prefs_dir = root.join("environments/stable/prefs");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&depot_dir).unwrap();
        fs::create_dir_all(&prefs_dir).unwrap();
        fs::create_dir_all(root.join("environments/stable")).unwrap();
        fs::write(bin_dir.join("julia"), "").unwrap();
        fs::write(
            root.join("environments/stable/catalog.toml"),
            "preferences = 'environments/stable/prefs'\n[linux]\ncache = '.tmp/cache'\nruntime = 'bin/julia'\ndepot = 'depot'\n",
        )
        .unwrap();

        let mut env_map = HashMap::from([
            ("HOME", OsString::from(fake_home.as_os_str())),
            ("SIMFLOW_STABLE_HOME", OsString::from("~/custom_stable")),
        ]);
        let spec = resolve_julia_runtime_with_env(
            root,
            |key| env_map.get(key).cloned(),
            false,
        )
        .unwrap();
        assert_eq!(spec.program, bin_dir.join("julia"));
        assert!(spec
            .env_set
            .iter()
            .any(|(k, v)| k == "TMPDIR" && v == &stable_home.join("tmp").display().to_string()));

        env_map.insert("JULIA_MPI_HAS_CUDA", OsString::from("1"));
        assert!(resolve_julia_runtime_with_env(
            root,
            |key| env_map.get(key).cloned(),
            false,
        )
        .unwrap_err()
        .contains("forbidden"));
    }

    #[test]
    fn resolve_julia_runtime_strips_windows_verbatim_and_forward_slashes() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        let stable = root.join(".tmp").join("p5-stable");
        let bin_dir = stable.join("windows").join("julia").join("bin");
        let depot_dir = stable.join("depot-windows");
        let prefs_dir = root.join("environments").join("stable").join("prefs");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&depot_dir).unwrap();
        fs::create_dir_all(&prefs_dir).unwrap();
        fs::write(bin_dir.join("julia.exe"), "").unwrap();
        fs::write(
            root.join("environments").join("stable").join("catalog.toml"),
            "preferences = 'environments/stable/prefs'\n[windows]\ncache = '.tmp/p5-stable'\nruntime = 'windows/julia/bin/julia.exe'\ndepot = 'depot-windows'\ntmp = 'tmp_runs/stable_tmp'\n",
        )
        .unwrap();

        let verbatim_root = if cfg!(windows) {
            root.canonicalize().unwrap()
        } else {
            root.to_path_buf()
        };
        let empty_env: HashMap<&str, OsString> = HashMap::new();
        let spec = resolve_julia_runtime_with_env(
            &verbatim_root,
            |key| empty_env.get(key).cloned(),
            cfg!(windows),
        )
        .unwrap();
        let program_str = spec.program.display().to_string();
        if cfg!(windows) {
            assert!(!program_str.starts_with(r"\\?\"), "program kept verbatim prefix: {program_str}");
            assert!(!program_str.contains('/'), "program kept forward slash: {program_str}");
            for (k, v) in &spec.env_set {
                assert!(!v.contains(r"\\?\"), "{k} kept verbatim prefix: {v}");
                assert!(!v.contains('/'), "{k} kept forward slash: {v}");
            }
        }
        assert!(spec.env_set.iter().any(|(k, _)| k == "JULIA_DEPOT_PATH"));
        assert!(spec.env_set.iter().any(|(k, _)| k == "JULIA_LOAD_PATH"));
    }

    #[test]
    fn build_julia_version_command_propagates_forbidden_mpi_override_error() {
        let tmp = TempDir::new().unwrap();
        let env_map = HashMap::from([("JULIA_MPI_HAS_CUDA", OsString::from("1"))]);
        let err = build_julia_version_command_with_env(
            tmp.path(),
            |key| env_map.get(key).cloned(),
            false,
        )
        .unwrap_err();
        assert!(err.contains("forbidden"));
    }

    #[test]
    fn write_case_directory_bundle_preserving_parked_skips_inactive_modules_and_leaves_no_temp_files() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("case_parked");
        fs::create_dir_all(&dir).unwrap();
        let disk_parked = "# externally edited on disk\n[physics]\nviscous = true\nprandtl = 0.99\n";
        fs::write(dir.join("viscous_turbulence.toml"), disk_parked).unwrap();

        let mut files = BTreeMap::new();
        files.insert(
            "case.toml".to_string(),
            "name = 'case_parked'\n[modules]\nenabled = ['hydro']\n".to_string(),
        );
        files.insert(
            "hydro.toml".to_string(),
            "[physics]\nequations = 'compressible'\n".to_string(),
        );
        files.insert(
            "viscous_turbulence.toml".to_string(),
            "[physics]\nviscous = true\nprandtl = 0.72\n".to_string(),
        );
        write_case_directory_bundle_preserving_parked(&dir, &CaseBundle { files }).unwrap();

        assert_eq!(fs::read_to_string(dir.join("viscous_turbulence.toml")).unwrap(), disk_parked);
        assert_eq!(
            fs::read_to_string(dir.join("hydro.toml")).unwrap(),
            "[physics]\nequations = 'compressible'\n"
        );
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(".simflow-tmp-"))
            .collect();
        assert!(leftovers.is_empty());
    }

    fn try_symlink_file(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        let res = std::os::unix::fs::symlink(target, link);
        #[cfg(windows)]
        let res = std::os::windows::fs::symlink_file(target, link);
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
    fn active_module_resolution_evaluates_enabled_before_boolean_overrides_regardless_of_key_order() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("two_pass_parked");
        fs::create_dir_all(&dir).unwrap();
        let disk_parked = "# external parked diagnostics\n[runtime_checks]\ndebug_nan = true\n";
        fs::write(dir.join("diagnostics_monitors.toml"), disk_parked).unwrap();

        let mut files = BTreeMap::new();
        // 'diagnostics_monitors' sorts alphabetically before 'enabled' in toml::Map!
        files.insert(
            "case.toml".to_string(),
            "name = 'two_pass'\n[modules]\ndiagnostics_monitors = false\nenabled = ['hydro', 'diagnostics_monitors']\n".to_string(),
        );
        files.insert("hydro.toml".to_string(), "[physics]\nequations = 'compressible'\n".to_string());
        files.insert(
            "diagnostics_monitors.toml".to_string(),
            "[runtime_checks]\ndebug_nan = false\n".to_string(),
        );
        write_case_directory_bundle_preserving_parked(&dir, &CaseBundle { files }).unwrap();
        assert_eq!(fs::read_to_string(dir.join("diagnostics_monitors.toml")).unwrap(), disk_parked);

        // Uppercase boolean key must not treat inactive modules as active (R10-M19)
        let upper_master = "[modules]\nHYDRO = true\n[extra]\n";
        assert!(active_module_files_from_master(upper_master).is_none());
    }

    #[test]
    fn bundle_read_and_write_refuse_symlinks() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sym_case");
        let outside = tmp.path().join("outside.toml");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&outside, "[physics]\nviscous = true\n").unwrap();
        fs::write(dir.join("case.toml"), "name='sym'\n[modules]\nenabled=['hydro']\n").unwrap();
        fs::write(dir.join("hydro.toml"), "[physics]\nequations='compressible'\n").unwrap();

        let linked = dir.join("viscous_turbulence.toml");
        if try_symlink_file(&outside, &linked) {
            let err = read_case_directory_bundle(&dir).unwrap_err();
            assert!(err.contains("symlinked"), "unexpected error: {err}");

            let mut files = BTreeMap::new();
            files.insert("case.toml".to_string(), "name='sym'\n".to_string());
            files.insert("viscous_turbulence.toml".to_string(), "[physics]\n".to_string());
            let werr = write_case_directory_bundle(&dir, &CaseBundle { files }).unwrap_err();
            assert!(werr.contains("symlinked"), "unexpected write error: {werr}");
        }
    }

    #[test]
    fn embedded_desktop_contract_provides_module_order_and_dependencies() {
        let contract = desktop_contract();
        assert_eq!(contract.case_master_file, "case.toml");
        assert!(contract.module_order.iter().any(|id| id == "hydro"));
        assert_eq!(
            contract.module_dependencies.get("resistive_mhd").map(Vec::as_slice),
            Some(&["hydro".to_string(), "electromagnetics".to_string()][..])
        );
    }
}
