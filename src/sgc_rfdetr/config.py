"""Strict experiment configuration; every resolved run writes a complete snapshot."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, get_args, get_type_hints

import yaml

CLASSES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
RFDETR_COMMIT = "091ab7f1e6c2d8f44447fc02f78d162ac84226d4"
VISDRONE_COMMIT = "005445782213e20cb91bc50a597db3dd949e749a"


def validate_field_types(instance: Any) -> None:
    """Reject string booleans, fractional integer fields and non-finite numbers."""
    for name, annotation in get_type_hints(type(instance)).items():
        value = getattr(instance, name)
        options = get_args(annotation) or (annotation,)
        valid = False
        for option in options:
            if option is float:
                valid |= type(value) in (int, float)
            elif option in (int, bool, str, type(None)):
                valid |= type(value) is option
            else:
                valid |= isinstance(value, option)
        if not valid:
            raise TypeError(f"{name} has invalid type {type(value).__name__}; expected {annotation}")
        if type(value) in (float, int) and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")


@dataclasses.dataclass(frozen=True)
class SGCConfig:
    """Definition of the research loss, independent of RF-DETR's public API."""

    enabled: bool = False
    supervised_scale: bool = False
    scale_weighting: bool = False
    reliability: bool = False
    quality_threshold: float = 0.2
    small_area: float = 1024.0
    small_weight: float = 2.0
    lambda_max: float = 0.1
    warmup_epochs: float = 5.0
    ramp_epochs: float = 5.0
    min_groups: int = 2
    eps: float = 1e-8

    def __post_init__(self) -> None:
        validate_field_types(self)
        if not 0 <= self.quality_threshold <= 1:
            raise ValueError("quality_threshold must be in [0, 1]")
        if self.small_area <= 0 or self.small_weight <= 0 or self.eps <= 0:
            raise ValueError("small_area, small_weight and eps must be positive")
        if min(self.lambda_max, self.warmup_epochs, self.ramp_epochs) < 0:
            raise ValueError("lambda and schedule durations must be nonnegative")
        if self.min_groups < 2:
            raise ValueError("Cross-group consistency requires min_groups >= 2")
        if self.supervised_scale and self.enabled:
            raise ValueError("G0 supervised weighting and SGC are separate experiments")


@dataclasses.dataclass(frozen=True)
class Experiment:
    """Single-GPU, fixed-resolution protocol used for all primary comparisons."""

    name: str = "B0"
    seed: int = 42
    dataset_dir: str = "data/visdrone_coco"
    output_dir: str = "runs/B0_seed42"
    resolution: int = 512
    epochs: int = 40
    batch_size: int = 2
    grad_accum_steps: int = 8
    num_workers: int = 4
    lr: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 1e-4
    clip_max_norm: float = 0.1
    amp_dtype: str = "bf16"
    use_ema: bool = True
    ema_decay: float = 0.993
    ema_tau: int = 100
    eval_interval: int = 1
    max_dets: int = 100
    num_select: int = 300
    group_detr: int = 13
    num_queries: int = 300
    gradient_checkpointing: bool = False
    pretrain_weights: str | None = "rf-detr-small.pth"
    accelerator: str = "gpu"
    device: int = 0
    deterministic: bool = True
    # Points on the 0--100 AP scale. A negative-infinity floor means no B0 reference yet.
    baseline_map: float | None = None
    max_map_drop: float = 0.5
    checkpoint_tie_tolerance: float = 0.01
    sgc: SGCConfig = dataclasses.field(default_factory=SGCConfig)

    def __post_init__(self) -> None:
        validate_field_types(self)
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not 0 <= self.ema_decay < 1 or self.ema_tau < 0 or self.clip_max_norm < 0:
            raise ValueError("Invalid EMA or gradient clipping configuration")
        if self.baseline_map is not None and not 0 <= self.baseline_map <= 100:
            raise ValueError("baseline_map uses AP points in [0,100]")
        if self.resolution <= 0 or self.resolution % 32:
            raise ValueError("RF-DETR Small resolution must be a positive multiple of 32")
        for name in (
            "epochs",
            "batch_size",
            "grad_accum_steps",
            "eval_interval",
            "max_dets",
            "num_select",
            "group_detr",
            "num_queries",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_dets > self.num_select or self.num_select > self.num_queries * len(CLASSES):
            raise ValueError("Require max_dets <= num_select <= num_queries * 10")
        if self.num_workers < 0 or self.device < 0:
            raise ValueError("num_workers and device must be nonnegative")
        if self.amp_dtype not in {"bf16", "fp16", "fp32"}:
            raise ValueError("amp_dtype must be bf16, fp16 or fp32")
        if self.accelerator not in {"cpu", "gpu"}:
            raise ValueError("Supported accelerators: cpu, gpu (one device)")
        if self.sgc.enabled and self.group_detr < 2:
            raise ValueError("SGC experiments require at least two query groups")
        if self.lr <= 0 or self.lr_encoder <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer configuration")
        if self.max_map_drop < 0 or self.checkpoint_tie_tolerance < 0:
            raise ValueError("Selection tolerances must be nonnegative")

    def as_dict(self) -> dict[str, Any]:
        """Return a serialization-safe full configuration."""
        return dataclasses.asdict(self)

    @property
    def fingerprint(self) -> str:
        """Hash the complete configuration, including seed and destination."""
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()


def merge_dict(base: dict, override: dict) -> dict:
    """Recursively merge mappings without mutating either input."""
    result = dict(base)
    for key, value in override.items():
        result[key] = (
            merge_dict(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def read_yaml(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    """Resolve relative YAML inheritance and reject cycles."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Configuration inheritance cycle at {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Expected a mapping in {path}")
    parent = content.pop("extends", None)
    if parent:
        content = merge_dict(read_yaml(path.parent / parent, seen | {path}), content)
    return content


def load_config(path: str | Path, overrides: dict | None = None) -> Experiment:
    """Read a strict config; unknown fields fail instead of silently doing nothing."""
    data = merge_dict(read_yaml(Path(path)), overrides or {})
    sgc = SGCConfig(**data.pop("sgc", {}))
    return Experiment(**data, sgc=sgc)
