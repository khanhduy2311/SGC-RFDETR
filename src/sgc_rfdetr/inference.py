"""Evaluation, latency measurement and side-by-side inference demonstrations."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from rfdetr.training.module_data import RFDETRDataModule
from torchvision.transforms import v2

from sgc_rfdetr.config import CLASSES, Experiment
from sgc_rfdetr.data import validate_coco
from sgc_rfdetr.evaluation import coco_metrics, export_visdrone, predictions_to_coco
from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.protocol import verify_frozen
from sgc_rfdetr.refinement import merge_tiles, tile_windows
from sgc_rfdetr.reporting import plot_coco_report
from sgc_rfdetr.training import load_inference_model
from sgc_rfdetr.visdrone import visdrone_metrics


def precision_context(config: Experiment, device: torch.device):
    """Use the same inference precision for B0 and G3; CPU stays float32."""
    if device.type != "cuda" or config.amp_dtype == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if config.amp_dtype == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def move_batch(batch: tuple, device: torch.device) -> tuple:
    """Move both the upstream NestedTensor and target tensors to the model device."""
    samples, targets = batch
    return samples.to(device), [
        {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in target.items()}
        for target in targets
    ]


def split_loader(module, split: str):
    """Build the official deterministic transform path, never a random train transform."""
    datamodule = RFDETRDataModule(module.model_config, module.train_config)
    if split == "valid":
        datamodule.setup("validate")
        return datamodule.val_dataloader()
    if split == "test":
        datamodule.setup("test")
        return datamodule.test_dataloader()
    raise ValueError("Inference evaluation supports valid or test")


def evaluate_run(
    run_dir: str | Path, split: str = "valid", freeze: str | None = None, device: str | None = None
) -> dict[str, Any]:
    """Evaluate selected weights on both protocols; test-dev requires a frozen run."""
    run_dir = Path(run_dir)
    freeze_id = verify_frozen(run_dir, freeze) if split == "test" else None
    output = run_dir / "evaluation" / split
    saved_config = read_json(run_dir / "config.json")
    dataset = Path(saved_config["dataset_dir"])
    device_kind = torch.device(device).type if device else saved_config["accelerator"]
    identity = {
        "config_sha256": sha256(run_dir / "config.json"),
        "coco_sha256": sha256(dataset / split / "_annotations.coco.json"),
        "original_sha256": sha256(dataset / "meta" / f"original_{split}.json"),
        "manifest_sha256": sha256(dataset / "meta" / "manifest.json"),
        "precision": "fp32" if device_kind == "cpu" else saved_config["amp_dtype"],
    }
    if (output / "summary.json").exists():
        previous = read_json(output / "summary.json")
        if (
            previous["checkpoint_sha256"] == sha256(run_dir / "best.pt")
            and previous["freeze_id"] == freeze_id
            and previous.get("evaluation_identity") == identity
        ):
            return previous
        raise FileExistsError("Evaluation directory belongs to different weights/data/precision/protocol")
    module, config = load_inference_model(run_dir, device)
    validate_coco(config.dataset_dir, split, verify_images=False)
    records = []
    with torch.inference_mode(), precision_context(config, module.device):
        for batch in split_loader(module, split):
            samples, targets = move_batch(batch, module.device)
            outputs = module.model(samples)
            sizes = torch.stack([target["orig_size"] for target in targets])
            results = module.postprocess(outputs, sizes)
            records.extend(predictions_to_coco(results, targets))
    write_json(output / "predictions.json", records)
    coco = coco_metrics(
        Path(config.dataset_dir) / split / "_annotations.coco.json",
        records,
        config.max_dets,
        output=output / "coco.json",
    )
    visdrone = visdrone_metrics(config.dataset_dir, split, records, output / "visdrone_python.json")
    plot_coco_report(coco, output)
    prediction_dir = output / "visdrone_txt"
    if not prediction_dir.exists():
        export_visdrone(config.dataset_dir, split, records, prediction_dir)
    result = {
        "run_dir": str(run_dir.resolve()),
        "split": split,
        "name": config.name,
        "seed": config.seed,
        "checkpoint_sha256": sha256(run_dir / "best.pt"),
        "freeze_id": freeze_id,
        "evaluation_identity": identity,
        "precision": config.amp_dtype if module.device.type == "cuda" else "fp32",
        "num_select": config.num_select,
        "extra_nms": False,
        "coco": coco,
        "visdrone_python": visdrone,
    }
    write_json(output / "summary.json", result)
    return result


def benchmark(
    run_dir: str | Path,
    output: str | Path,
    warmup: int = 50,
    iterations: int = 300,
    device: str | None = None,
) -> dict:
    """Time forward-only eager inference at batch=1 with explicit CUDA synchronization."""
    if warmup < 1 or iterations < 1:
        raise ValueError("Warm-up and measurement iterations must be positive")
    module, config = load_inference_model(run_dir, device)
    tensor = torch.zeros(1, 3, config.resolution, config.resolution, device=module.device)

    def sync() -> None:
        if module.device.type == "cuda":
            torch.cuda.synchronize(module.device)

    with torch.inference_mode(), precision_context(config, module.device):
        for _ in range(warmup):
            predictions = module.model(tensor)
        sync()
        if module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(module.device)
        timings = []
        for _ in range(iterations):
            sync()
            start = time.perf_counter()
            predictions = module.model(tensor)
            sync()
            timings.append((time.perf_counter() - start) * 1000)
    median = float(np.median(timings))
    result = {
        "scope": "model forward only; excludes image decoding, transfer, postprocess and visualization",
        "backend": "torch-eager",
        "batch_size": 1,
        "resolution": config.resolution,
        "precision": config.amp_dtype if module.device.type == "cuda" else "fp32",
        "device": str(module.device),
        "gpu_name": torch.cuda.get_device_name(module.device) if module.device.type == "cuda" else None,
        "median_ms": median,
        "p90_ms": float(np.percentile(timings, 90)),
        "fps": 1000 / median,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(module.device)
        if module.device.type == "cuda"
        else None,
        "parameters": sum(parameter.numel() for parameter in module.model.parameters()),
        "output_shapes": {
            key: list(value.shape)
            for key, value in predictions.items()
            if key in {"pred_logits", "pred_boxes"}
        },
        "inference_query_count": predictions["pred_boxes"].shape[1],
        "sgc_inference_enabled": False,
        "warmup": warmup,
        "iterations": iterations,
        "samples_ms": timings,
        "checkpoint_sha256": sha256(Path(run_dir) / "best.pt"),
    }
    if result["inference_query_count"] != config.num_queries:
        raise RuntimeError("Inference unexpectedly retained multiple query groups")
    write_json(output, result)
    return result


def predict_image(module, config: Experiment, image: Image.Image) -> list[dict]:
    """Canonical square resize, ImageNet normalization and original-size postprocessing."""
    transform = v2.Compose(
        [
            v2.Resize((config.resolution, config.resolution)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(module.device)
    size = torch.tensor([[image.height, image.width]], device=module.device)
    with torch.inference_mode(), precision_context(config, module.device):
        results = module.postprocess(module.model(tensor), size)
    return predictions_to_coco(results, [{"image_id": torch.tensor(0)}])


def predict_with_windows(model, config, image: Image.Image, tile: int = 0) -> tuple[list[dict], int]:
    """Run the full view and optional overlapping crops; return boxes and forward count."""
    forwards = 1
    records = predict_image(model, config, image)
    if tile:
        for x1, y1, x2, y2 in tile_windows(image.width, image.height, tile):
            if (x1, y1, x2, y2) == (0, 0, *image.size):
                continue
            forwards += 1
            for record in predict_image(model, config, image.crop((x1, y1, x2, y2))):
                record["bbox"][0] += x1
                record["bbox"][1] += y1
                records.append(record)
        records = merge_tiles(records, 0, image.width, image.height)
    return records, forwards


def comparison_demo(
    baseline_run: str,
    sgc_run: str,
    image_path: str,
    output: str,
    threshold: float = 0.3,
    device: str | None = None,
) -> Path:
    """Save B0/G3 predictions at an identical display threshold and include raw detections."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    panels, raw, protocol = [], {}, None
    for title, folder in (("B0", baseline_run), ("G3", sgc_run)):
        module, config = load_inference_model(folder, device)
        current = (config.resolution, config.amp_dtype, config.num_select, config.num_queries)
        if protocol is not None and current != protocol:
            raise ValueError("Demo runs differ in resolution/precision/query postprocessing")
        protocol = current
        records = predict_image(module, config, image)
        raw[title] = records
        panel = Image.new("RGB", (image.width, image.height + 40), "black")
        panel.paste(image, (0, 40))
        draw = ImageDraw.Draw(panel)
        draw.text((10, 12), f"{title} | confidence >= {threshold:.2f}", fill="white")
        for row in records:
            if row["score"] < threshold:
                continue
            x, y, w, h = row["bbox"]
            draw.rectangle([x, y + 40, x + w, y + h + 40], outline="lime", width=2)
            draw.text((x, y + 40), f"{CLASSES[row['category_id'] - 1]} {row['score']:.2f}", fill="yellow")
        panels.append(panel)
        del module
    canvas = Image.new("RGB", (image.width * 2, image.height + 40))
    canvas.paste(panels[0], (0, 0))
    canvas.paste(panels[1], (image.width, 0))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    write_json(path.with_suffix(".json"), {"display_threshold": threshold, "predictions": raw})
    return path
