"""CS431 runtime storage stays on its NAS; coordination uses kernel sockets, not disk files."""

from __future__ import annotations

import contextlib
import hashlib
import multiprocessing.connection
import os
import socket
from pathlib import Path



@contextlib.contextmanager
def runtime_lock(key: str):
    """Linux abstract Unix socket lock; disappears on exit and creates no filesystem entry."""
    address = "\0cs431-" + str(os.getuid()) + "-" + hashlib.sha256(key.encode()).hexdigest()[:40]
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lock:
        try:
            lock.bind(address)
        except OSError as error:
            raise BlockingIOError(f"Runtime lock already held: {key}") from error
        yield lock


def lock_available(uuid: str, directory=None):
    try:
        with runtime_lock("gpu:" + uuid):
            return True
    except BlockingIOError:
        return False


def configure_ipc():
    # Torch sends file descriptors via AF_UNIX (TCP cannot carry SCM_RIGHTS).
    # Abstract addresses preserve that protocol without a pathname or local file.
    connection = multiprocessing.connection
    if getattr(connection.arbitrary_address, "_cs431_nas", False):
        return
    original = connection.arbitrary_address

    def address(family):
        if family == "AF_UNIX":
            return "\0cs431-ipc-" + str(os.getuid()) + "-" + str(os.getpid()) + "-" + os.urandom(16).hex()
        return original(family)

    address._cs431_nas = True
    connection.arbitrary_address = address


def job_environment(root: Path, job: Path, gpu_uuid: str | None = None) -> dict[str, str]:
    root, job = root.resolve(), job.resolve()
    if not job.is_relative_to(root / ".remote-runs"):
        raise ValueError("Runtime directories must stay in CS431 on NAS")
    temporary = job / "tmp"
    temporary.mkdir(parents=True, mode=0o700, exist_ok=True)
    cache = job / "cache"
    paths = {
        "TMPDIR": temporary,
        "TMP": temporary,
        "TEMP": temporary,
        "XDG_CACHE_HOME": cache,
        "MPLCONFIGDIR": cache / "matplotlib",
        "TORCH_HOME": cache / "torch",
        "TRITON_CACHE_DIR": cache / "triton",
        "TRITON_DUMP_DIR": cache / "triton_dump",
        "TRITON_OVERRIDE_DIR": cache / "triton_override",
        "TORCHINDUCTOR_CACHE_DIR": cache / "torchinductor",
        "TORCH_EXTENSIONS_DIR": cache / "torch_extensions",
        "CUDA_CACHE_PATH": cache / "cuda",
        "PIP_CACHE_DIR": cache / "pip",
        "UV_CACHE_DIR": cache / "uv",
        "NUMBA_CACHE_DIR": cache / "numba",
        "XDG_CONFIG_HOME": cache / "config",
        "XDG_DATA_HOME": cache / "data",
        "XDG_STATE_HOME": cache / "state",
        "XDG_RUNTIME_DIR": temporary,
        "RF_HOME": root / ".cache/weights",
        "HF_HOME": root / ".cache/huggingface",
        "HF_HUB_CACHE": root / ".cache/huggingface/hub",
        "HF_DATASETS_CACHE": cache / "huggingface_datasets",
        "WANDB_DIR": cache / "wandb",
        "WANDB_CACHE_DIR": cache / "wandb_cache",
        "MAMBA_ROOT_PREFIX": root / ".tools/mamba_native_cache",
        "CONDA_PKGS_DIRS": root / ".tools/mamba_native_cache/pkgs",
        "OCTAVE_HOME": root / ".tools/octave",
    }
    return {
        **{name: str(path) for name, path in paths.items()},
        "CUDA_VISIBLE_DEVICES": gpu_uuid or "",
        "PYTHONPATH": f"{root}/src:{root}/third_party/rf-detr/src",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "SERVER_PATH_PREFIX": os.environ.get("SERVER_PATH_PREFIX", ""),
        "SGC_SHARED_ARTIFACTS": "1",
        "OCTAVE_HISTFILE": str(cache / "octave_history"),
        "LESSHISTFILE": "/dev/null",
    }
