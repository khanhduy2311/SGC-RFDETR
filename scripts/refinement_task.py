"""One immutable follow-up task; invoked only by the NAS resource supervisor."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

from nas_storage import configure_ipc


def training_task(root, spec):
    from sgc_rfdetr import training
    from sgc_rfdetr.config import Experiment, SGCConfig
    from sgc_rfdetr.io import read_json, sha256, write_json
    from sgc_rfdetr.protocol import baseline_reference
    from sgc_rfdetr.refinement import RelativeConsensusLoss
    baseline = root / spec["baseline"]
    source = read_json(baseline / "config.json")
    source.update(name=spec["candidate"], output_dir=str(root / spec["run"]),
                  dataset_dir=str(root / "data/visdrone_coco"),
                  baseline_map=read_json(baseline / "best_metrics.json")["metrics"]["AP"])
    sgc = SGCConfig(enabled=True, scale_weighting=True, reliability=True,
                    small_area=351.67976794778826, lambda_max=spec["coefficient"],
                    warmup_epochs=0.0 if spec.get("pilot") else 5.0,
                    ramp_epochs=0.0 if spec.get("pilot") else 5.0)
    config = Experiment(**{k: v for k, v in source.items() if k != "sgc"}, sgc=sgc)
    provenance = baseline_reference(baseline, config)
    identity = {"method": spec["method"], "coefficient": spec["coefficient"],
                "source_sha256": sha256(root / "src/sgc_rfdetr/refinement.py"),
                "post_test_exploratory": True, "pilot": bool(spec.get("pilot"))}
    original = training.ResearchModule

    class FollowupModule(original):
        def __init__(self, config, *, pretrained=True):
            super().__init__(config, pretrained=pretrained)
            if spec["method"] == "relative_consensus_v1":
                self.criterion.research_extension = RelativeConsensusLoss(config.sgc, config.group_detr)
            elif spec["method"] != "original_l1":
                raise ValueError("Unknown method")
            method_file = Path(config.output_dir) / "method.json"
            if method_file.exists() and read_json(method_file) != identity:
                raise ValueError("Changed method on resume")
            write_json(method_file, identity)

        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["followup_method"] = identity

        def on_load_checkpoint(self, checkpoint):
            if checkpoint.get("followup_method") != identity:
                raise ValueError("Method mismatch in optimizer resume")
            super().on_load_checkpoint(checkpoint)

    training.ResearchModule = FollowupModule
    run = root / spec["run"]
    summary = run / "training_summary.json"
    if summary.exists() and read_json(summary)["status"] in {"completed", "pilot_completed"}:
        return
    resume = run / "last.ckpt"
    training.train(config, resume=str(resume) if resume.exists() else None,
                   pilot_steps=100 if spec.get("pilot") else None, baseline_provenance=provenance)


def inference_task(root, spec, task_dir):
    import numpy as np
    import torch
    from PIL import Image
    from sgc_rfdetr.config import RFDETR_COMMIT
    from sgc_rfdetr.evaluation import coco_metrics, export_visdrone
    from sgc_rfdetr.inference import predict_image
    from sgc_rfdetr.io import read_json, sha256, write_json
    from sgc_rfdetr.refinement import merge_tiles, tile_windows
    from sgc_rfdetr.training import ResearchModule, experiment_from_dict
    from sgc_rfdetr.visdrone import visdrone_metrics

    run = root / spec["run"]
    saved = read_json(run / "config.json")
    digest = sha256(run / "best.pt")
    if digest != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after inference task was frozen")
    if spec["split"] == "test" and not spec.get("selection_freeze"):
        raise ValueError("Test-dev requires a validation selection freeze")
    output = task_dir / "result"
    if (output / "summary.json").exists():
        if read_json(output / "summary.json")["spec"] != spec:
            raise ValueError("Inference identity mismatch")
        return
    config = dataclasses.replace(experiment_from_dict(saved), dataset_dir=str(root / "data/visdrone_coco"),
                                 output_dir=str(output), amp_dtype=spec["precision"])
    module = ResearchModule(config, pretrained=False)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["experiment"] != saved or checkpoint["rfdetr_commit"] != RFDETR_COMMIT:
        raise ValueError("Checkpoint/config mismatch")
    module.model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    module.criterion.research_extension = None
    module.to("cuda:0").eval()
    data = root / "data/visdrone_coco" / spec["split"]
    annotations = data / "_annotations.coco.json"
    images = sorted(read_json(annotations)["images"], key=lambda x: x["id"])
    if spec.get("pilot"):
        images = images[:3]
    output.mkdir(parents=True, exist_ok=True)
    predictions, times, counts = [], [], []
    for i, item in enumerate(images):
        cache = output / "per_image" / f'{item["id"]}.json'
        # Partial progress is resumable only under this task's immutable spec.
        if cache.exists():
            record = read_json(cache)
        else:
            torch.cuda.synchronize()
            started = time.perf_counter()
            with Image.open(data / item["file_name"]) as source:
                image = source.convert("RGB")
            raw = predict_image(module, config, image)
            passes = 1
            tile = spec["tile"]
            if tile:
                for x1, y1, x2, y2 in tile_windows(image.width, image.height, tile):
                    if (x1, y1, x2, y2) == (0, 0, image.width, image.height):
                        continue
                    cropped = predict_image(module, config, image.crop((x1, y1, x2, y2)))
                    for row in cropped:
                        row["bbox"][0] += x1
                        row["bbox"][1] += y1
                    raw.extend(cropped)
                    passes += 1
            if tile or spec.get("full_nms", False):
                result = merge_tiles(raw, item["id"], image.width, image.height)
            else:
                result = [{**row, "image_id": item["id"]} for row in raw]
            torch.cuda.synchronize()
            record = {"predictions": result, "seconds": time.perf_counter() - started, "passes": passes}
            write_json(cache, record)
        predictions.extend(record["predictions"])
        times.append(record["seconds"])
        counts.append(record["passes"])
        if i % 10 == 0 or i + 1 == len(images):
            write_json(task_dir / "progress.json", {"images": i + 1, "total": len(images),
                       "updated": time.time(), "median_seconds": float(np.median(times))})
    write_json(output / "predictions.json", predictions)
    coco = coco_metrics(annotations, predictions, max_dets=100,
                         image_ids=[x["id"] for x in images], output=output / "coco.json")
    official = None
    if not spec.get("pilot"):
        official = visdrone_metrics(root / "data/visdrone_coco", spec["split"], predictions,
                                    output / "visdrone_python.json")
        if not (output / "visdrone_txt").exists():
            export_visdrone(root / "data/visdrone_coco", spec["split"], predictions, output / "visdrone_txt")
    write_json(output / "summary.json", {"spec": spec, "coco": coco, "visdrone_python": official,
               "annotation_sha256": sha256(annotations), "images": len(images),
               "median_end_to_end_seconds": float(np.median(times)),
               "p90_end_to_end_seconds": float(np.percentile(times, 90)), "mean_passes": float(np.mean(counts)),
               "timing_scope": "decode+preprocess+transfer+forward+postprocess+merge; shared GPU; not controlled FPS",
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "gpu": torch.cuda.get_device_name(),
               "post_test_exploratory": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    configure_ipc()
    root = Path.cwd().resolve()
    task = root / args.task
    spec = json.loads((task / "spec.json").read_text())
    import torch
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CS431_ALLOCATOR_BYTES"]) / torch.cuda.get_device_properties(0).total_memory)
    if spec["kind"] == "train":
        training_task(root, spec)
    elif spec["kind"] == "infer":
        inference_task(root, spec, task)
    else:
        raise ValueError("Unknown task type")


if __name__ == "__main__":
    main()
