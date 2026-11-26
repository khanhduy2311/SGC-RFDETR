"""Atomic artifacts, hashing and reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def write_json(path: str | Path, value: Any) -> None:
    """Atomically replace a JSON artifact; reject NaN/Infinity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    # An explicit shared-server run must make research artifacts readable by the
    # controller's different NAS UID. Private local writes retain their 0600 default.
    if os.environ.get("SGC_SHARED_ARTIFACTS") == "1":
        temporary.chmod(0o644)
    os.replace(temporary, path)


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path: str | Path) -> str:
    """Hash a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict[str, Any]:
    """Capture software and hardware metadata without reading credentials."""
    import torch  # Optional for data conversion; loaded only for a run.

    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        result["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for key, command in {
        "pip_freeze": [sys.executable, "-m", "pip", "freeze"],
        "nvidia_smi": ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv"],
    }.items():
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            result[key] = proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            result[key] = str(exc)
    return result
