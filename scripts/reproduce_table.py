"""Evaluate the four FP32 test-dev configurations reported in the presentation."""
import argparse
from pathlib import Path
from statistics import mean

from refinement_task import inference_task
from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.protocol import verify_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--freeze", type=Path, help="Local sgc freeze manifest for retrained models")
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduced-table"))
    args = parser.parse_args()
    root = Path.cwd()
    reference = Path("results/freeze.json")
    frozen = {(r["name"], r["seed"]): r for r in read_json(reference)["runs"]}
    release = {r["name"]: r for r in read_json("models/manifest.json")}
    data = Path("data/visdrone_coco")
    annotation = sha256(data / "test/_annotations.coco.json")
    original = sha256(data / "meta/original_test.json")
    rows = []
    for seed in (42, 123, 2026):
        for model in ("B0", "G3"):
            name = f"{model}_seed{seed}"
            run = args.runs / name
            config = read_json(run / "config.json")
            digest = sha256(run / "best.pt")
            if (config["name"], config["seed"]) != (model, seed):
                raise ValueError(f"Unexpected configuration in {run}")
            if args.freeze:
                identity = verify_frozen(run, args.freeze)
            else:
                record = frozen[model, seed]
                asset = release[name]
                if (digest, record["checkpoint_sha256"], annotation, original) != (
                    asset["sha256"], asset["original_sha256"], record["test_coco_sha256"], record["test_original_sha256"]
                ) or config != read_json(asset["config"]):
                    raise ValueError(f"Released weights, config or test-dev annotations differ for {name}")
                identity = sha256(reference)
            for tile in (0, 512):
                spec = dict(kind="infer", run=str(run.resolve()), split="test", precision="fp32",
                            tile=tile, full_nms=False, checkpoint_sha256=digest, selection_freeze=identity)
                dest = args.output / identity / name / f"tile-{tile}"
                dest.mkdir(parents=True, exist_ok=True)
                inference_task(root, spec, dest)
                metrics = read_json(dest / "result/coco.json")["metrics"]
                rows.append(dict(model=model, seed=seed, tile=tile, AP=metrics["AP"], AP_small=metrics["AP_small"]))
    summary = []
    for model in ("B0", "G3"):
        for tile in (0, 512):
            selected = [row for row in rows if row["model"] == model and row["tile"] == tile]
            summary.append(dict(model=model, tile=tile, **{key: mean(row[key] for row in selected)
                                                          for key in ("AP", "AP_small")}))
    write_json(args.output / "table.json", {"per_seed": rows, "means": summary})
    for row in summary:
        print(f"{row['model']} tile={row['tile']:3}  AP={row['AP']:.3f}  AP_small={row['AP_small']:.3f}")


if __name__ == "__main__":
    main()
