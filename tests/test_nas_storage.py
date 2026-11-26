import importlib
import os
from pathlib import Path

import pytest


@pytest.fixture
def storage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("nas_storage")


def test_all_runtime_storage_is_inside_project(storage, tmp_path):
    job = tmp_path / ".remote-runs/job"
    env = storage.job_environment(tmp_path, job)
    for key, value in env.items():
        if (
            key in ("TMPDIR", "TMP", "TEMP", "RF_HOME", "HF_HOME", "OCTAVE_HOME")
            or "CACHE" in key
            or key.startswith("XDG_")
        ):
            assert Path(value).is_relative_to(tmp_path)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["TMPDIR"] == str(job / "tmp")


def test_runtime_rejects_storage_outside_project(storage, tmp_path):
    with pytest.raises(ValueError):
        storage.job_environment(tmp_path, tmp_path.parent / "outside-project")


def test_lock_exclusivity_and_release_without_files(storage):
    key = "test:" + str(os.getpid())
    with storage.runtime_lock(key):
        with pytest.raises(BlockingIOError):
            with storage.runtime_lock(key):
                pytest.fail("duplicate lock")
    with storage.runtime_lock(key):
        pass


def test_abstract_ipc_remains_unix_for_file_descriptor_transfer(storage, monkeypatch):
    import multiprocessing.connection as connection

    original = connection.arbitrary_address
    monkeypatch.setattr(connection, "arbitrary_address", original)
    storage.configure_ipc()
    address = connection.arbitrary_address("AF_UNIX")
    assert address.startswith("\0cs431-ipc-")
    assert connection.address_type(address) == "AF_UNIX"
    assert len(address.encode()) < 108
    assert connection.default_family == "AF_UNIX"
