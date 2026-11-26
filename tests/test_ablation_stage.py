"""Protect research provenance and preserve negative selection outcomes."""

import importlib.util
from pathlib import Path

import pytest

from sgc_rfdetr.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ablation_stage", ROOT / "scripts/run_ablation_stage.py")
STAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STAGE)


@pytest.fixture
def completed_unselected(tmp_path):
    run, baseline = tmp_path / "run", tmp_path / "baseline"
    run.mkdir()
    baseline.mkdir()
    config = {
        "name": "G1",
        "seed": 42,
        "batch_size": 2,
        "grad_accum_steps": 8,
        "epochs": 40,
        "baseline_map": 20.35,
        "max_map_drop": 0.5,
    }
    manifest = {"splits": {"train": {"images": 6471}, "valid": {"images": 548}}}
    for path in (run, baseline):
        write_json(path / "data_manifest.json", manifest)
        write_json(path / "initialization.json", {"seed": 42, "model_state_sha256": "same"})
    write_json(run / "config.json", config)
    write_json(
        run / "training_summary.json",
        {
            "status": "completed",
            "epochs_completed": 40,
            "global_step": 16200,
            "selection_succeeded": False,
        },
    )
    (run / "last.ckpt").write_bytes(b"checkpoint presence fixture")
    return run, baseline, config


def test_no_eligible_checkpoint_remains_a_negative_outcome(completed_unselected):
    run, baseline, config = completed_unselected
    assert STAGE.validate_training(run, config, baseline) is False
    assert not (run / "best.pt").exists()


def test_partial_training_cannot_be_reported_as_completed(completed_unselected):
    run, baseline, config = completed_unselected
    summary = read_json(run / "training_summary.json")
    summary["global_step"] = 100
    write_json(run / "training_summary.json", summary)
    with pytest.raises(ValueError, match="full epoch/update"):
        STAGE.validate_training(run, config, baseline)


def test_selection_below_baseline_floor_is_rejected(completed_unselected):
    run, baseline, config = completed_unselected
    summary = read_json(run / "training_summary.json")
    summary["selection_succeeded"] = True
    write_json(run / "training_summary.json", summary)
    write_json(
        run / "best_metrics.json",
        {
            "pilot": False,
            "name": "G1",
            "seed": 42,
            "images": 548,
            "metrics": {"AP": 19.0},
        },
    )
    (run / "best.pt").write_bytes(b"checkpoint presence fixture")
    with pytest.raises(ValueError, match="selection protocol"):
        STAGE.validate_training(run, config, baseline)


def test_unsupported_h1_blocks_all_subprocesses(tmp_path, monkeypatch):
    review = tmp_path / "review.json"
    write_json(review, {"decision": "stop_consistency_direction"})
    calls = []
    monkeypatch.setattr(STAGE.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="H1 review"):
        STAGE.run_stage(tmp_path, tmp_path / "baseline", ["G1"], review, False)
    assert not calls
