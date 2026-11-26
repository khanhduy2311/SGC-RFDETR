"""Protect native runtime identity and the user's scoped GPU6 grant."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    definition = importlib.util.spec_from_file_location("native_worker_test", scripts / "native_worker.py")
    worker = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(worker)
    root = tmp_path
    job = root / ".remote-runs/controls"
    job.mkdir(parents=True)
    (root / "env/locks").mkdir(parents=True)
    (root / "SERVER.md").write_text("default GPUs 5 and 7")
    (root / "env/locks/ready.json").write_text(json.dumps({"status": "verified", "runtime": "native"}))
    (job / "source_manifest.json").write_text(json.dumps({"files": {}}))
    grant = {
        "authorized_job": ".remote-runs/controls",
        "experiments": ["G0", "G2"],
        "additional_physical_gpu": 6,
        "gpu_uuid": "authorized-GPU6",
    }
    (root / "grant.json").write_text(json.dumps(grant))

    def digest(name):
        return hashlib.sha256((root / name).read_bytes()).hexdigest()

    spec = {
        "gpu": 6,
        "gpu_authorization": "grant.json",
        "gpu_authorization_sha256": digest("grant.json"),
        "server_policy_sha256": digest("SERVER.md"),
        "environment_ready_sha256": digest("env/locks/ready.json"),
        "source_manifest_sha256": digest(".remote-runs/controls/source_manifest.json"),
        "argv": [
            "scripts/run_ablation_stage.py",
            "--job",
            ".remote-runs/controls",
            "--experiments",
            "G0",
            "G2",
            "--wait-for-resources",
        ],
    }
    monkeypatch.chdir(root)
    monkeypatch.setattr(worker.sys, "executable", str(root / "env/bin/python"))
    monkeypatch.setattr(worker, "gpu_snapshot", lambda index: {"uuid": "authorized-GPU6"})
    return worker, spec, root, job


def test_native_gpu6_is_limited_to_g0_g2(runtime):
    worker, spec, root, job = runtime
    worker.validate_spec(spec, root, job)
    spec["argv"].insert(-1, "G3")
    with pytest.raises(ValueError, match="does not authorize"):
        worker.validate_spec(spec, root, job)


def test_changed_native_environment_blocks_training(runtime):
    worker, spec, root, job = runtime
    (root / "env/locks/ready.json").write_text("{}")
    with pytest.raises(ValueError, match="runtime identity changed"):
        worker.validate_spec(spec, root, job)


def test_native_worker_requires_project_interpreter(runtime, monkeypatch):
    worker, spec, root, job = runtime
    monkeypatch.setattr(worker.sys, "executable", "/usr/bin/python3")
    with pytest.raises(ValueError, match="env/bin/python"):
        worker.validate_spec(spec, root, job)
