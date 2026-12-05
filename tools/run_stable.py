"""Run Simflow with its pinned stable Julia, preferences and private depot."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CATALOG = tomllib.loads((ROOT / "environments/stable/catalog.toml").read_text(encoding="utf-8"))


def _ensure_writable_dir(preferred: Path, fallback_name: str) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / f".probe_{os.getpid()}"
        with probe.open("wb") as handle:
            handle.write(b"ok")
        probe.unlink()
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / fallback_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_runtime(configuration, base, julia):
    if julia.is_file():
        return
    base.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        check = base / f".posix-mode-check-{os.getpid()}-{time.time_ns()}"
        try:
            with check.open("xb") as stream:
                stream.write(b"mode check\n")
            check.chmod(0o644)
            good = check.stat().st_mode & 0o777 == 0o644
        finally:
            check.unlink(missing_ok=True)
        if not good:
            raise RuntimeError("Linux runtime/depot must use a filesystem preserving POSIX modes")
    downloads = base / "downloads"
    downloads.mkdir(exist_ok=True)
    archive = downloads / configuration["archive_url"].rsplit("/", 1)[1]
    if not archive.exists():
        partial = archive.with_name(archive.name + ".partial")
        if partial.exists():
            partial.unlink()
        started = time.monotonic()
        count = 0
        try:
            with urllib.request.urlopen(configuration["archive_url"], timeout=60) as source, partial.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    count += len(chunk)
                    if count > configuration["archive_bytes"] or time.monotonic() - started > 900:
                        raise RuntimeError("bounded official runtime download exceeded its limit")
                    output.write(chunk)
            if count != configuration["archive_bytes"]:
                raise RuntimeError("official runtime archive size differs")
            partial.replace(archive)
        except BaseException:
            if partial.exists():
                partial.unlink()
            raise
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != configuration["archive_sha256"]:
        raise RuntimeError("official Julia archive SHA256 differs")
    target = base / ("windows" if os.name == "nt" else "runtime")
    if target.exists():
        raise RuntimeError("partial runtime directory exists; inspect it before installing")
    target.mkdir()
    if os.name == "nt":
        with zipfile.ZipFile(archive) as package:
            members = package.infolist()
            if sum(member.file_size for member in members) > 2 * 1024 ** 3:
                raise RuntimeError("runtime expanded size exceeds limit")
            for member in members:
                p = PurePosixPath(member.filename)
                if p.is_absolute() or ".." in p.parts or ":" in member.filename or "\\" in member.filename:
                    raise RuntimeError("unsafe runtime archive member")
            package.extractall(target)
    else:
        with tarfile.open(archive) as package:
            if sum(member.size for member in package.getmembers()) > 2 * 1024 ** 3:
                raise RuntimeError("runtime expanded size exceeds limit")
            package.extractall(target, filter="data")
    if not julia.is_file():
        raise RuntimeError("verified runtime did not contain the selected Julia executable")


def normalize_returncode(rc: int) -> int:
    return (128 + (-rc)) if rc < 0 else rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bootstrap", action="store_true", help="install the portable runtime and instantiate the lock")
    mode.add_argument("--info", action="store_true", help="show validated selected versions without initializing CUDA/MPI")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda", "rocm"))
    parser.add_argument("--threads", help="Julia thread count; otherwise retain Julia/environment defaults")
    parser.add_argument("script", nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if (args.info or args.bootstrap) and (args.script or args.arguments):
        parser.error("--info and --bootstrap do not accept a script")
    if platform.machine().lower() not in ("amd64", "x86_64"):
        parser.error("this committed runtime catalog currently covers x86_64 Windows/Linux")
    name = "windows" if os.name == "nt" else "linux"
    if name == "linux" and sys.platform != "linux":
        parser.error("this baseline is validated on Windows and Linux")
    configuration = CATALOG[name]
    base = ROOT / configuration["cache"] if name == "windows" else Path.home() / configuration["cache"]
    if os.environ.get("SIMFLOW_STABLE_HOME"):
        base = Path(os.environ["SIMFLOW_STABLE_HOME"]).expanduser().resolve()
    julia = base / configuration["runtime"]
    if args.bootstrap:
        ensure_runtime(configuration, base, julia)
    if not julia.is_file():
        parser.error("stable Julia runtime is missing; run tools/run_stable.py --bootstrap")
    for key in ("JULIA_MPI_HAS_CUDA", "JULIA_MPI_HAS_ROCM"):
        if key in os.environ:
            parser.error("MPI accelerator capability overrides are forbidden")
    depot = base / configuration["depot"]
    if not depot.is_dir():
        depot.mkdir(parents=True, exist_ok=True)
    temp = _ensure_writable_dir(ROOT / configuration["tmp"] if name == "windows" else base / "tmp", "simflow_stable_tmp")
    cuda_cache = _ensure_writable_dir(base / configuration.get("cuda_cache", "cache"), "simflow_cuda_cache")
    env = dict(os.environ)
    env.update(JULIA_DEPOT_PATH=str(depot),
               JULIA_LOAD_PATH=os.pathsep.join(("@", str(ROOT / CATALOG["preferences"]), "@stdlib")),
               JULIA_PKG_PRECOMPILE_AUTO="0", JULIA_PKG_OFFLINE="false" if args.bootstrap else "true",
               CUDA_CACHE_PATH=str(cuda_cache))
    env.pop("JULIA_PROJECT", None)
    for key in ("JULIA_CUDA_VERSION", "JULIA_CUDA_USE_BINARYBUILDER", "JULIA_CUDA_USE_COMPAT"):
        env.pop(key, None)
    if name == "windows":
        env.update(TEMP=str(temp), TMP=str(temp))
    else:
        env["TMPDIR"] = str(temp)
    if args.backend:
        env["OPENCFD_DEVICE"] = args.backend
    command = [str(julia), "--startup-file=no", "--history-file=no", "--project=" + str(ROOT),
               "--load=" + str(ROOT / "tools/stable_prelude.jl")]
    if args.threads:
        command.append("--threads=" + args.threads)
    if args.bootstrap:
        command.append(str(ROOT / "tools/bootstrap_stable.jl"))
    elif args.info:
        command.extend(["--eval", "using TOML; TOML.print(SimflowStableEnvironment.info(); sorted=true)"])
    elif args.script:
        script = Path(args.script)
        command.extend([str(script if script.is_absolute() else ROOT / script), *args.arguments])
    else:
        command.append("--interactive")
    # Keep normal PROGRAM_FILE/ARGS semantics: -L validates before the actual
    # script, without wrapping or pre-importing CUDA ahead of MPI.Init.
    try:
        return normalize_returncode(subprocess.run(command, cwd=ROOT, env=env).returncode)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
