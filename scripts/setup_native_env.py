"""Install the pinned research stack into a project-owned native Python prefix."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def copy_runtime(source: Path, destination: Path) -> None:
    """Copy runtime contents without NFS extended-attribute metadata operations."""
    for directory, directories, files in os.walk(source, followlinks=False):
        target = destination / Path(directory).relative_to(source)
        target.mkdir(parents=True, exist_ok=True)
        for name in list(directories) + files:
            src, dst = Path(directory) / name, target / name
            if src.is_symlink():
                if not dst.exists() and not dst.is_symlink():
                    dst.symlink_to(os.readlink(src))
                if name in directories:
                    directories.remove(name)
            elif src.is_file():
                shutil.copyfile(src, dst)
                if src.stat().st_mode & 0o111:
                    dst.chmod(0o755)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    env = root / "env"
    lock_dir = Path("/tmp") / f"gpu-dispatch-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    key = hashlib.sha256(str(env).encode()).hexdigest()[:24]
    with (lock_dir / f"env-{key}.lock").open("a") as lock:
        # Native workers hold a shared lock for their whole lifetime.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for relative in ["cache/pip", "tmp/install", "locks"]:
            (env / relative).mkdir(parents=True, exist_ok=True)
        python = env / "bin/python"
        if not python.exists():
            uv = shutil.which("uv")
            if uv is None and (root / ".venv/bin/uv").exists():
                uv = str(root / ".venv/bin/uv")
            if uv is None:
                raise RuntimeError("Install uv first to provision the pinned CPython 3.10.15 runtime")
            with tempfile.TemporaryDirectory(prefix="sgc-python-", dir="/tmp") as staging:
                stage = Path(staging)
                environment = os.environ.copy()
                environment.update(
                    UV_CACHE_DIR=str(stage / "cache"),
                    UV_PYTHON_INSTALL_DIR=str(stage / "python"),
                    UV_PYTHON_BIN_DIR=str(stage / "bin"),
                    TMPDIR=str(stage),
                    UV_SYSTEM_CERTS="true",
                )
                subprocess.run([uv, "python", "install", "3.10.15"], env=environment, check=True)
                candidates = list((stage / "python").glob("cpython-3.10.15-*"))
                if len(candidates) != 1:
                    raise RuntimeError("Expected one standalone CPython 3.10.15")
                copy_runtime(candidates[0], env)
            if not python.exists():
                python.symlink_to("python3.10")
        # The copied interpreter is now our private project prefix, not uv's
        # shared managed installation or the operating system Python.
        actual_prefix = subprocess.check_output(
            [str(python), "-c", "import sys; print(sys.prefix)"], text=True
        ).strip()
        if Path(actual_prefix) != env:
            raise RuntimeError("Refuse to install packages outside the project env")
        marker = env / "lib/python3.10/EXTERNALLY-MANAGED"
        if marker.exists():
            marker.rename(env / "locks/uv-managed-marker.original")
        os.environ.update(
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PIP_CACHE_DIR=str(env / "cache/pip"),
            TMPDIR=str(env / "tmp/install"),
        )
        subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], check=True)
        # Query the CUDA wheel index only for Torch, not for every dependency.
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
                "torch==2.6.0+cu124",
                "torchvision==0.21.0+cu124",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--index-url",
                "https://pypi.org/simple",
                "-r",
                "requirements.lock.txt",
                "-e",
                "third_party/rf-detr[train]",
                "-e",
                ".[dev]",
            ],
            check=True,
        )
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
        freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
        (env / "locks/requirements.native.resolved.txt").write_text(freeze)
        (env / "locks/installation.json").write_text(
            json.dumps(
                {
                    "status": "installed_pending_runtime_checks",
                    "runtime": "native",
                    "python": "env/bin/python",
                    "python_version": "3.10.15",
                },
                indent=2,
            )
            + "\n"
        )
        print("Native environment installed. Use env/bin/python; verify CUDA before dispatching jobs.")


if __name__ == "__main__":
    main()
