"""Protect seed-paired provenance and fail before dependent GPU work."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

from sgc_rfdetr.io import read_json, sha256, write_json


@pytest.fixture
def stage(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("repeat_seed_stage", scripts / "run_repeat_seed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def review(tmp_path):
    source = tmp_path / "report.json"
    write_json(source, {"fair_comparison": True})
    return {
        "decision": "proceed_to_predeclared_paired_repeats",
        "repeat_seeds": [123, 2026],
        "source_report": str(source),
        "source_report_sha256": sha256(source),
    }


def test_review_rejects_unplanned_seed_or_modified_evidence(stage, review):
    stage.validate_review(review, 123)
    stage.validate_review(review, 2026)
    with pytest.raises(ValueError, match="authorize"):
        stage.validate_review(review, 42)
    write_json(review["source_report"], {"changed": True})
    with pytest.raises(ValueError, match="report changed"):
        stage.validate_review(review, 123)


def test_failed_baseline_blocks_g3_and_evaluation(stage, review, tmp_path, monkeypatch):
    review_path = tmp_path / "review.json"
    write_json(review_path, review)
    write_json(tmp_path / "initialization_reference.json", {"seed": 123, "pretrained": True})
    write_json(tmp_path / "source_manifest.json", {"files": {}})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    monkeypatch.setattr(stage.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(stage.subprocess, "check_output", lambda *a, **k: "7000")
    calls = []

    class FailedChild:
        pid = 123456789
        returncode = 7

        def poll(self):
            return self.returncode

    def launch(command, **kwargs):
        calls.append(command)
        return FailedChild()

    monkeypatch.setattr(stage.subprocess, "Popen", launch)
    with pytest.raises(subprocess.CalledProcessError):
        stage.run_stage(tmp_path, 123, review_path, False)
    assert len(calls) == 1
    command = calls[0]
    assert command[command.index("--seed") + 1] == "123"
    assert "configs/B0.yaml" in command and "--resume" not in command and "--baseline-run" not in command
    state = read_json(tmp_path / "stage_status.json")
    assert state["status"] == "failed"
    assert state["phase"] == "train_B0" and state["completed_phases"] == []


def test_phase_budget_respects_cap_reserve_and_low_memory(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from run_budgeted_gpu_phase import resolve_budget

    policy = {
        "per_gpu_project_vram_caps_bytes": {"161": 24_000_000_000, "152": 16_000_000_000},
        "free_memory_reserve_bytes": 2 * 1024**3,
        "non_pytorch_headroom_bytes": 1024**3,
    }
    for server, cap in policy["per_gpu_project_vram_caps_bytes"].items():
        budget = resolve_budget(policy, server, 40 * 1024**3, 48 * 1024**3)
        assert budget["process_budget_bytes"] == cap
        assert budget["allocator_budget_bytes"] + 1024**3 == cap
    budget = resolve_budget(policy, "161", 6 * 1024**3, 48 * 1024**3)
    assert budget["process_budget_bytes"] == 4 * 1024**3
    with pytest.raises(RuntimeError, match="Insufficient"):
        resolve_budget(policy, "161", 5 * 1024**3, 48 * 1024**3)


def test_repeat_report_uses_each_lanes_seed(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from dispatch_repeat_seeds import aggregate

    plan = {
        "reference_runs": ["old/B0_seed42", "old/G3_seed42"],
        "lanes": [
            {"job": "seed123", "seed": 123, "experiments": ["B0", "G3"]},
            {"job": "seed2026", "seed": 2026, "experiments": ["B0", "G3"]},
        ],
    }
    for path in [
        *plan["reference_runs"],
        "seed123/runs/B0_seed123",
        "seed123/runs/G3_seed123",
        "seed2026/runs/B0_seed2026",
        "seed2026/runs/G3_seed2026",
    ]:
        write_json(
            tmp_path / path / "training_summary.json", {"status": "completed", "selection_succeeded": True}
        )
    controller = tmp_path / "controller"
    controller.mkdir()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("dispatch_repeat_seeds.subprocess.run", run)
    result = aggregate(tmp_path, controller, plan)
    assert result["status"] == "completed"
    assert "seed123/runs/G3_seed123" in calls[0] and "seed2026/runs/G3_seed2026" in calls[0]
    assert not any("seed123/runs/G3_seed42" in value for value in calls[0])
