"""Known-answer aggregation checks for seed pairing and fairness flags."""

import math

from sgc_rfdetr.config import Experiment
from sgc_rfdetr.io import write_json
from sgc_rfdetr.reporting import aggregate_runs


def test_reports_pair_seeds_and_flag_different_data(tmp_path):
    runs = []
    for seed, base_ap, improved_ap in [(42, 20.0, 21.0), (123, 22.0, 25.0)]:
        for name, ap in [("B0", base_ap), ("G3", improved_ap)]:
            folder = tmp_path / f"{name}_{seed}"
            config = Experiment(name=name, seed=seed, output_dir=str(folder))
            write_json(folder / "config.json", config.as_dict())
            write_json(
                folder / "training_summary.json",
                {
                    "status": "completed",
                    "gpu_hours": 1.0,
                    "peak_allocated_bytes": 1000,
                },
            )
            write_json(
                folder / "best_metrics.json",
                {
                    "metrics": {
                        "AP": ap,
                        "AP50": ap,
                        "AP75": ap,
                        "AP_small": ap,
                        "AP_medium": None,
                        "AP_large": None,
                    }
                },
            )
            write_json(folder / "data_manifest.json", {"fixture": 1})
            write_json(folder / "initialization.json", {"model_state_sha256": f"seed-{seed}"})
            runs.append(str(folder))
    result = aggregate_runs(runs, str(tmp_path / "report"))
    assert result["aggregate"]["G3"]["AP"]["mean"] == 23.0
    assert math.isclose(result["aggregate"]["G3"]["AP"]["std"], math.sqrt(8))
    assert [row["delta_AP"] for row in result["paired_G3_minus_B0"]] == [1.0, 3.0]
    assert result["fair_comparison"]
    write_json(tmp_path / "G3_123" / "data_manifest.json", {"fixture": 2})
    changed = aggregate_runs(runs, str(tmp_path / "report_changed"))
    assert not changed["fair_comparison"]
    assert "dataset_identity" in changed["protocol_mismatches"]
