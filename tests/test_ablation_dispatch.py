"""Verify GPU permission, memory, and real lock constraints without allocating CUDA."""

import fcntl
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def dispatch(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "ablation_dispatch", directory / "dispatch_ablation_stage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_locked_or_unauthorized_gpu_is_never_selected(dispatch):
    snapshots = [
        {"index": 5, "free_mib": 40000, "lock_available": False, "utilization": 0},
        {"index": 6, "free_mib": 45000, "lock_available": True, "utilization": 0},
        {"index": 7, "free_mib": 7000, "lock_available": True, "utilization": 50},
    ]
    assert dispatch.select_gpu(snapshots, set(), 6144)["index"] == 7
    assert dispatch.select_gpu(snapshots, {7}, 6144) is None
    assert dispatch.select_gpu(snapshots, set(), 8192) is None


def test_native_lock_probe_does_not_steal_existing_lock(dispatch, tmp_path):
    uuid = "GPU-test-fixture"
    with (tmp_path / f"{uuid}.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not dispatch.lock_available(uuid, tmp_path)
    assert dispatch.lock_available(uuid, tmp_path)
