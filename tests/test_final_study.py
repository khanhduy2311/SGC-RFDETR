import copy
import importlib.util
from pathlib import Path

import pytest

from sgc_rfdetr.io import read_json, write_json


@pytest.fixture
def finalizer(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("finalizer", scripts / "finish_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def results(tmp_path):
    pairs = [(name, seed) for seed in (42, 123, 2026) for name in ("B0", "G3")]
    pairs += [(name, 42) for name in ("G0", "G1", "G2")]
    runs, rows = [], []
    for name, seed in pairs:
        folder = tmp_path / f"{name}_{seed}"
        write_json(
            folder / "training_summary.json",
            {
                "status": "completed",
                "selection_succeeded": True,
                "epochs_completed": 40,
                "global_step": 16200,
            },
        )
        write_json(folder / "best_metrics.json", {"pilot": False})
        runs.append(str(folder))
        rows.append({"name": name, "seed": seed, "AP": 20.0, "AP_small": 10.0})
    return {
        "fair_comparison": True,
        "protocol_mismatches": {},
        "rows": rows,
        "paired_G3_minus_B0": [
            {"seed": seed, "delta_AP": -0.2, "delta_AP_small": -0.1} for seed in (42, 123, 2026)
        ],
    }, runs


def test_negative_results_are_frozen_and_reported_without_cherry_picking(finalizer, results):
    report, runs = results
    result = finalizer.review_validation(report, runs)
    assert result["decision"] == "freeze_all_predeclared_B0_G3_pairs"
    assert result["positive_small_AP_seeds"] == 0
    assert result["mean_delta_AP_small"] == pytest.approx(-0.1)


@pytest.mark.parametrize(
    "defect", ["missing_seed", "duplicate_seed", "nonfinite", "protocol", "ap_floor", "incomplete"]
)
def test_invalid_research_evidence_never_reaches_freeze(finalizer, results, defect):
    report, runs = copy.deepcopy(results)
    if defect == "missing_seed":
        report["rows"].pop(0)
    elif defect == "duplicate_seed":
        report["rows"].append(report["rows"][0])
    elif defect == "nonfinite":
        report["rows"][0]["AP_small"] = float("nan")
    elif defect == "protocol":
        report["protocol_mismatches"] = {"resolution": [512, 640]}
    elif defect == "ap_floor":
        report["paired_G3_minus_B0"][0]["delta_AP"] = -0.6
    else:
        path = Path(runs[0]) / "training_summary.json"
        write_json(path, {**read_json(path), "global_step": 100})
    with pytest.raises(ValueError):
        finalizer.review_validation(report, runs)


def test_failed_dependency_cannot_launch_or_freeze(finalizer, tmp_path, monkeypatch):
    job = tmp_path / "final"
    dependency = tmp_path / "dependency.json"
    write_json(dependency, {"status": "completed_with_failed_jobs"})
    write_json(job / "plan.json", {"dependency": str(dependency)})
    monkeypatch.setattr(finalizer, "job_environment", lambda *a: {})
    monkeypatch.setattr(finalizer.subprocess, "run", lambda *a, **kw: pytest.fail("Must not launch work"))
    with pytest.raises(RuntimeError, match="Upstream"):
        finalizer.run(job)
    assert read_json(job / "completion_status.json")["status"] == "failed"
    assert not (job / "freeze.json").exists()


def test_report_exports_all_sections_and_ignores_benchmark_runtime_metadata(tmp_path, monkeypatch):
    """Synthetic fixture stays in pytest tmpdir; never enters a research artifact directory."""
    import importlib
    import xml.etree.ElementTree as ET
    import zipfile

    from PIL import Image

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    module = importlib.import_module("build_study_report")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "verify_frozen", lambda *a: "synthetic-fixture")
    job = Path("fixture_report")
    runs, rows = [], []
    keys = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")
    for seed in (42, 123, 2026):
        for name in ("B0", "G3"):
            folder = Path(f"fixture_{name}_{seed}")
            write_json(folder / "config.json", {"name": name, "seed": seed})
            (folder / "best.pt").write_bytes(b"synthetic fixture, not a model")
            write_json(folder / "evaluation/test/predictions.json", [])
            write_json(folder / "validation/epoch_000.json", {"epoch": 0, "metrics": {"AP_small": 1.0}})
            write_json(
                job / "official" / f"{name}_{seed}.json",
                {"metrics": {k: 1.0 for k in ("AP", "AP50", "AP75", "AR_1", "AR_10", "AR_100", "AR_500")}},
            )
            runs.append(str(folder))
            rows.append({"name": name, "seed": seed, **{k: 1.0 for k in keys}})
    write_json(job / "plan.json", {"final_runs": runs})
    write_json(job / "freeze.json", {"fixture": True})
    write_json(job / "validation_review.json", {"fixture": True})
    aggregate = {name: {k: {"mean": 1.0, "std": 0.0, "n": 3} for k in keys} for name in ("B0", "G3")}
    result = {
        "fair_comparison": True,
        "rows": rows,
        "aggregate": aggregate,
        "paired_G3_minus_B0": [{"seed": s, "delta_AP": 0.0, "delta_AP_small": 0.0} for s in (42, 123, 2026)],
    }
    for split in ("validation", "test"):
        write_json(job / f"{split}_report/results.json", result)
    write_json(job / "parity/result.json", {"status": "passed", "images": 20})
    write_json(
        "outputs/study_20261111/h1_review.json",
        {
            "reports": {
                "valid": {
                    "images": 1,
                    "matching_coverage": 1.0,
                    "mean_disagreement_by_original_scale": {s: 0.1 for s in ("small", "medium", "large")},
                    "spearman_overall": 0.5,
                }
            }
        },
    )
    for index, name in enumerate(("B0", "G3", "B0", "G3", "B0")):
        write_json(
            job / "benchmark" / f"benchmark_{index}_{name}.json",
            {"median_ms": 10.0, "p90_ms": 11.0, "fps": 100.0, "peak_allocated_bytes": 1024**2},
        )
    write_json(job / "benchmark/status.json", {"status": "completed"})
    write_json(job / "benchmark/budget_benchmark_0_B0.json", {"pid": 123})
    for name in ("B0", "G3"):
        write_json(
            job / "errors" / name / "errors.json",
            {
                "images": [
                    {
                        "image_id": 1,
                        "file_name": "fixture.jpg",
                        "true_positive": 0,
                        "misses": 1,
                        "ground_truth": 1,
                    }
                ],
                "breakdown": {"scale": {"small": {"objects": 1, "recall": 0.0, "miss_rate": 1.0}}},
            },
        )
    Path("data/visdrone_coco/test").mkdir(parents=True)
    Image.new("RGB", (32, 32)).save("data/visdrone_coco/test/fixture.jpg")
    for p in (
        "pyproject.toml",
        "requirements.lock.txt",
        "third_party.lock.json",
        "env/locks/requirements.native.resolved.txt",
    ):
        path = Path(p)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    module.build(job)
    document = (job / "report.html").read_text()
    for phrase in ("1. Bài toán", "2. Motivation", "3. Method", "4. Data", "5. Metric", "6. Result"):
        assert phrase in document
    with zipfile.ZipFile(job / "report.docx") as z:
        ET.fromstring(z.read("word/document.xml"))
    assert len(list((job / "demo").glob("*.jpg"))) == 4
    assert read_json(job / "deliverables.json")["status"] == "generated_needs_review"
