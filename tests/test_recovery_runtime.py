import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from run_waiting_gpu_phase import wait_for_budget

    spec = importlib.util.spec_from_file_location("recovery_stage", scripts / "run_repeat_recovery.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return wait_for_budget, stage


def test_resource_race_waits_for_three_consecutive_good_samples(modules):
    wait, _ = modules
    policy = {
        "per_gpu_project_vram_caps_bytes": {"161": 24_000_000_000},
        "free_memory_reserve_bytes": 2 * 1024**3,
        "non_pytorch_headroom_bytes": 1024**3,
    }
    samples = iter([8, 5, 8, 8, 8])
    messages, delays = [], []
    result = wait(
        lambda: (next(samples) * 1024**3, 48 * 1024**3), policy, "161", messages.append, delays.append
    )
    assert len(messages) == 1 and messages[0]["status"] == "waiting_for_resources"
    assert delays == [2, 30, 2, 2]
    assert result["process_budget_bytes"] == 6 * 1024**3


def test_recovery_does_not_retrain_completed_b0(modules, monkeypatch, tmp_path):
    _, stage = modules
    from sgc_rfdetr.io import read_json, write_json

    baseline = tmp_path / "old_B0"
    baseline.mkdir()
    job = tmp_path / "new_job"
    job.mkdir()
    write_json(job / "initialization_reference.json", {"seed": 123, "pretrained": True})
    write_json(job / "source_manifest.json", {"files": {}})
    write_json(tmp_path / "review.json", {})
    write_json(baseline / "data_manifest.json", read_json("data/visdrone_coco/meta/manifest.json"))
    write_json(baseline / "training_summary.json", {"status": "completed"})
    monkeypatch.setattr(stage, "validate_review", lambda *a: None)
    validated = []
    monkeypatch.setattr(stage, "validate_baseline", lambda run, *a: validated.append(run))
    monkeypatch.setattr(stage.time, "sleep", lambda *a: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    monkeypatch.setattr(stage.subprocess, "check_output", lambda *a, **k: "8000")
    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        raise OSError("stop before GPU evaluation")

    monkeypatch.setattr(stage.subprocess, "Popen", launch)
    with pytest.raises(OSError):
        stage.run_stage(job, 123, tmp_path / "review.json", True, baseline)
    assert validated == [baseline]
    assert len(calls) == 1 and "evaluate" in calls[0] and "train" not in calls[0]
