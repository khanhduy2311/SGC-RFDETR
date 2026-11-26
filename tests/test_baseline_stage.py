"""Prevent incomplete or failed baselines from triggering dependent GPU work."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

from sgc_rfdetr.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("baseline_stage", ROOT / "scripts/run_baseline_stage.py")
STAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STAGE)


def test_pilot_cannot_start_research_diagnostic(tmp_path):
    config = {"batch_size": 2, "grad_accum_steps": 8, "epochs": 40, "seed": 42}
    write_json(
        tmp_path / "training_summary.json",
        {"status": "pilot_completed", "epochs_completed": 1, "global_step": 100, "selection_succeeded": True},
    )
    write_json(tmp_path / "best_metrics.json", {"pilot": True, "name": "B0", "seed": 42, "images": 548})
    write_json(
        tmp_path / "data_manifest.json", {"splits": {"train": {"images": 6471}, "valid": {"images": 548}}}
    )
    with pytest.raises(ValueError, match="full training"):
        STAGE.validate_baseline(tmp_path, config, {})


def test_failed_training_blocks_all_dependent_commands(tmp_path, monkeypatch):
    calls = []

    def fail(arguments, **kwargs):
        calls.append(arguments)
        raise subprocess.CalledProcessError(7, arguments)

    monkeypatch.setattr(STAGE.subprocess, "run", fail)
    initialization = tmp_path / "reference.json"
    write_json(initialization, {"seed": 42})
    with pytest.raises(subprocess.CalledProcessError):
        STAGE.run_stage(tmp_path, str(ROOT / "configs/B0.yaml"), str(initialization), 200)
    assert len(calls) == 1 and calls[0][3] == "train"
    state = read_json(tmp_path / "stage_status.json")
    assert state["status"] == "failed"
    assert state["phase"] == "train_B0"
    assert state["completed_phases"] == []
