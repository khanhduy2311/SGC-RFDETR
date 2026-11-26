"""Compare the frozen Python evaluator with unmodified Octave routines on real validation data."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.visdrone import drop_ignored_regions, match_image, run_official, visdrone_metrics


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def verify(dataset: Path, run: Path, output: Path):
    if output.exists():
        raise FileExistsError("Use a new parity output; never overwrite evidence")
    output.mkdir(parents=True)
    metadata = read_json(dataset / "meta/original_valid.json")
    # Cover >=20 images of each special case, without inspecting model performance.
    selected = set()
    predicates = {
        "ignored_regions": lambda r: r[5] == 0,
        "score_zero": lambda r: r[4] == 0,
        "others": lambda r: r[5] == 11,
    }
    coverage = {}
    for name, predicate in predicates.items():
        ids = sorted((i for i, item in metadata.items() if any(predicate(r) for r in item["rows"])), key=int)
        if len(ids) < 20:
            raise ValueError(f"Insufficient real validation coverage: {name}")
        selected.update(ids[:20])
        coverage[name] = ids[:20]
    selected = sorted(selected, key=lambda i: metadata[i]["file_name"])
    subset = output / "dataset"
    (subset / "meta/annotations/valid").mkdir(parents=True)
    (subset / "valid").mkdir()
    txt = output / "predictions"
    txt.mkdir()
    source = run / "evaluation/valid/visdrone_txt"
    # Use EXACT serialized TXT values on both sides to separate serialization from evaluator parity.
    records, expected, code = [], [], []
    toolkit = Path("third_party/visdrone-det-toolkit").resolve()
    code.append(f"addpath({quote(toolkit / 'utils')}); rows=cell({len(selected)},1);")
    for index, image_id in enumerate(selected):
        item = metadata[image_id]
        filename = item["file_name"]
        stem = Path(filename).stem
        for target, origin in [
            (subset / "valid" / filename, dataset / "valid" / filename),
            (
                subset / "meta/annotations/valid" / f"{stem}.txt",
                dataset / "meta/annotations/valid" / f"{stem}.txt",
            ),
            (txt / f"{stem}.txt", source / f"{stem}.txt"),
        ]:
            target.symlink_to(os.path.relpath(origin.resolve(), target.parent.resolve()))
        gt = np.asarray(item["rows"], dtype=float).reshape(-1, 8)
        dt = (
            np.loadtxt(txt / f"{stem}.txt", delimiter=",", ndmin=2)
            if (txt / f"{stem}.txt").stat().st_size
            else np.empty((0, 8))
        )
        for row in dt:
            records.append(
                {
                    "image_id": int(image_id),
                    "bbox": row[:4].tolist(),
                    "score": float(row[4]),
                    "category_id": int(row[5]),
                }
            )
        dt = dt[np.argsort(-dt[:, 4], kind="stable")]
        g, d = drop_ignored_regions(gt, dt, item["height"], item["width"])
        g = g.copy()
        g[:, 4] = 1 - g[:, 4]
        matches = []
        for threshold in (0.5, 0.75):
            for cap in (1, 10, 100, 500):
                for category in range(1, 11):
                    capped = d[:cap]
                    gs, ds = match_image(
                        g[g[:, 5] == category, :5], capped[capped[:, 5] == category, :5], threshold
                    )
                    matches.append(
                        [
                            int((gs == 1).sum()),
                            int((gs == 0).sum()),
                            int((gs == -1).sum()),
                            int((ds[:, 1] == 1).sum()),
                            int((ds[:, 1] == 0).sum()),
                            int((ds[:, 1] == -1).sum()),
                        ]
                    )
        expected.append(
            {"image_id": int(image_id), "gt_count": len(g), "dt_count": len(d), "matches": matches}
        )
        gp = (subset / "meta/annotations/valid" / f"{stem}.txt").resolve()
        dp = (txt / f"{stem}.txt").resolve()
        code.extend(
            [
                f"gt=dlmread({quote(gp)},','); di=dir({quote(dp)}); if di.bytes==0, dt=zeros(0,8); else, dt=dlmread({quote(dp)},','); end;",
                "[~,ord]=sort(-dt(:,5)); dt=dt(ord,:);",
                f"[gt,dt]=dropObjectsInIgr(gt,dt,{item['height']},{item['width']}); gt(:,5)=1-gt(:,5); mm=[];",
                "for thr=[0.5,0.75], for cap=[1,10,100,500], for c=1:10",
                "dd=dt(1:min(cap,size(dt,1)),:); [gg,dd]=evalRes(gt(gt(:,6)==c,1:5),dd(dd(:,6)==c,1:5),thr);",
                "mm(end+1,:)=[sum(gg(:,5)==1),sum(gg(:,5)==0),sum(gg(:,5)==-1),sum(dd(:,6)==1),sum(dd(:,6)==0),sum(dd(:,6)==-1)]; end; end; end;",
                f"rows{{{index + 1}}}=struct('image_id',{image_id},'gt_count',size(gt,1),'dt_count',size(dt,1),'matches',mm);",
            ]
        )
    write_json(subset / "meta/original_valid.json", {i: metadata[i] for i in selected})
    write_json(
        output / "selection.json",
        {
            "policy": "first20 per annotation case, filename ordering, no performance selection",
            "image_ids": selected,
            "coverage": coverage,
        },
    )
    write_json(output / "python_per_image.json", expected)
    code.append(
        f"fid=fopen({quote((output / 'official_per_image.json').resolve())},'w'); fprintf(fid,'%s',jsonencode(rows)); fclose(fid);"
    )
    driver = output / "per_image.m"
    driver.write_text("\n".join(code))
    with (output / "per_image.log").open("w") as log:
        subprocess.run(
            ["octave", "--quiet", "--no-gui", "--eval", f"run({quote(driver.resolve())});"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    observed = read_json(output / "official_per_image.json")
    image_equal = expected == observed
    python = visdrone_metrics(subset, "valid", records, output / "python.json")
    official = run_official(subset, "valid", txt, output / "official.json", toolkit)
    differences = {k: abs(v - official["metrics"][k]) for k, v in python["metrics"].items()}
    passed = image_equal and all(np.isfinite(v) and v < 1e-8 for v in differences.values())
    result = {
        "status": "passed" if passed else "failed",
        "images": len(selected),
        "per_image_equal": image_equal,
        "metric_absolute_differences": differences,
        "tolerance_AP_points": 1e-8,
        "toolkit_commit": python["toolkit_commit"],
        "source_run": str(run),
        "checkpoint_sha256": sha256(run / "best.pt"),
        "scope": "real validation subset; exact TXT serialization; all caps; per-image IoU0.5/0.75",
    }
    write_json(output / "result.json", result)
    if not passed:
        raise RuntimeError("Official/Python parity failed; preserve evidence and investigate")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/visdrone_coco")
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(Path(args.dataset), Path(args.run), Path(args.output))))
