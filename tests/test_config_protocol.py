"""Ablation definitions, immutable test protocol and strict experiment options."""

import dataclasses
from pathlib import Path

import pytest

from sgc_rfdetr.config import Experiment, SGCConfig, load_config
from sgc_rfdetr.data import synthetic_dataset
from sgc_rfdetr.io import write_json
from sgc_rfdetr.protocol import baseline_reference, freeze_runs, verify_frozen

ROOT = Path(__file__).resolve().parents[1]


def test_ablation_matrix_is_orthogonal():
    configs = {
        name: load_config(ROOT / "configs" / f"{name}.yaml") for name in ("B0", "G0", "G1", "G2", "G3")
    }
    assert not configs["B0"].sgc.enabled
    assert configs["G0"].sgc.supervised_scale and not configs["G0"].sgc.enabled
    assert dataclasses.replace(configs["G1"].sgc, scale_weighting=True) == configs["G2"].sgc
    assert dataclasses.replace(configs["G2"].sgc, reliability=True) == configs["G3"].sgc
    assert configs["G1"].sgc.warmup_epochs == configs["G3"].sgc.warmup_epochs


def test_unknown_config_key_fails(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("lambda_sgc: 0.1\n")
    with pytest.raises(TypeError):
        load_config(path)


def test_yaml_cycle_fails(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(path)


@pytest.mark.parametrize("change", [{"quality_threshold": 1.1}, {"min_groups": 1}, {"small_area": 0}])
def test_invalid_sgc_options_fail(change):
    with pytest.raises(ValueError):
        SGCConfig(**change)


@pytest.mark.parametrize("kwargs", [{"enabled": "false"}, {"min_groups": 2.5}])
def test_config_rejects_wrong_field_types(kwargs):
    with pytest.raises(TypeError):
        SGCConfig(**kwargs)


def test_config_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        SGCConfig(lambda_max=float("nan"))


def test_freeze_detects_modified_weights(tmp_path):
    dataset = synthetic_dataset(tmp_path / "fixture")
    runs = []
    for name in ("B0", "G3"):
        folder = tmp_path / name
        folder.mkdir()
        config = Experiment(name=name, dataset_dir=str(dataset), output_dir=str(folder))
        write_json(folder / "config.json", config.as_dict())
        write_json(folder / "training_summary.json", {"status": "completed", "selection_succeeded": True})
        (folder / "best.pt").write_bytes(b"test fixture, not a model")
        runs.append(str(folder))
    path = tmp_path / "frozen.json"
    frozen = freeze_runs(runs, path)
    assert verify_frozen(runs[0], path) == frozen["freeze_id"]
    (Path(runs[0]) / "best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_frozen(runs[0], path)


def test_test_dev_requires_freeze():
    with pytest.raises(ValueError, match="requires"):
        verify_frozen("irrelevant", None)


@pytest.mark.parametrize("mismatch", ["seed", "resolution", "data"])
def test_baseline_reference_rejects_unpaired_experiments(tmp_path, mismatch):
    dataset = tmp_path / "dataset"
    write_json(dataset / "meta" / "manifest.json", {"fixture": 1})
    folder = tmp_path / "baseline"
    config = Experiment(dataset_dir=str(dataset), output_dir=str(folder))
    write_json(folder / "config.json", config.as_dict())
    write_json(folder / "best_metrics.json", {"name": "B0", "pilot": False, "metrics": {"AP": 20.0}})
    write_json(folder / "training_summary.json", {"status": "completed", "selection_succeeded": True})
    write_json(folder / "data_manifest.json", {"fixture": 1})
    write_json(
        folder / "initialization.json",
        {"pretrained": True, "model_state_sha256": "fixture", "criterion_source_sha256": "fixture"},
    )
    (folder / "best.pt").write_bytes(b"fixture")
    target = dataclasses.replace(config, name="G3", baseline_map=20.0)
    reference = baseline_reference(folder, target)
    assert reference["AP"] == 20.0 and reference["seed"] == 42
    if mismatch == "data":
        write_json(dataset / "meta" / "manifest.json", {"fixture": 2})
    else:
        target = dataclasses.replace(target, **{mismatch: 123 if mismatch == "seed" else 640})
    with pytest.raises(ValueError, match="Baseline"):
        baseline_reference(folder, target)
