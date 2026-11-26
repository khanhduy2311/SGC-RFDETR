"""A single upstream Lightning training path for B0 and all SGC ablations."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from pytorch_lightning import Callback, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from rfdetr.config import RFDETRSmallConfig, TrainConfig
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.training.trainer import build_trainer

from sgc_rfdetr.config import CLASSES, RFDETR_COMMIT, Experiment, SGCConfig
from sgc_rfdetr.data import validate_coco
from sgc_rfdetr.evaluation import coco_metrics, predictions_to_coco
from sgc_rfdetr.io import environment, read_json, sha256, write_json
from sgc_rfdetr.loss import SGCLoss


def atomic_torch_save(value: Any, path: Path) -> None:
    """Keep the previous checkpoint intact if saving the next one fails."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def state_digest(model: torch.nn.Module) -> str:
    """Fingerprint actual initial parameters, including seeded class-head initialization."""
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def seed_run(config: Experiment) -> None:
    """Seed workers/model and prefer deterministic kernels where supported.

    Native CUDA grid_sample backward is nondeterministic. Warn-only preserves the
    upstream sampler and exposes this limitation instead of aborting DETR training.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config.seed, workers=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(config.deterministic, warn_only=True)


def make_configs(config: Experiment, *, pretrained: bool = True) -> tuple[RFDETRSmallConfig, TrainConfig]:
    """Pin all implicit defaults that could change the geometry or ablation protocol."""
    model_config = RFDETRSmallConfig(
        num_classes=len(CLASSES),
        resolution=config.resolution,
        positional_encoding_size=config.resolution // 16,
        group_detr=config.group_detr,
        num_queries=config.num_queries,
        num_select=config.num_select,
        pretrain_weights=config.pretrain_weights if pretrained else None,
        gradient_checkpointing=config.gradient_checkpointing,
        device=f"cuda:{config.device}" if config.accelerator == "gpu" else "cpu",
        compile=False,
        cuda_graphs=False,
        fused_optimizer=False,
    )
    train_config = TrainConfig(
        dataset_dir=str(Path(config.dataset_dir).resolve()),
        dataset_file="roboflow",
        output_dir=str(Path(config.output_dir).resolve()),
        epochs=config.epochs,
        batch_size=config.batch_size,
        grad_accum_steps=config.grad_accum_steps,
        num_workers=config.num_workers,
        lr=config.lr,
        lr_encoder=config.lr_encoder,
        weight_decay=config.weight_decay,
        clip_max_norm=config.clip_max_norm,
        amp_dtype=None if config.amp_dtype == "fp32" else config.amp_dtype,
        multi_scale="off",
        expanded_scales=False,
        square_resize_div_64=True,
        scale_jitter=False,
        augmentation_backend="torchvision",
        aug_config=None,
        use_ema=config.use_ema,
        ema_decay=config.ema_decay,
        ema_tau=config.ema_tau,
        eval_base_model=not config.use_ema,
        eval_interval=config.eval_interval,
        class_names=list(CLASSES),
        eval_max_dets=config.max_dets,
        accelerator=config.accelerator,
        devices=1,
        run_test=False,
        early_stopping=False,
        tensorboard=False,
        wandb=False,
        compute_val_loss=False,
        compute_test_loss=False,
        num_sanity_val_steps=0,
        pack_targets=False,
        persistent_workers=False,
        compact_train_metrics=False,
        train_log_on_step=True,
        lr_scheduler="step",
        lr_scheduler_kwargs={"lr_drop": max(1, int(config.epochs * 0.8))},
        drop_path=0.0,
        warmup_epochs=0.0,
    )
    return model_config, train_config


class ResearchModule(RFDETRModelModule):
    """Upstream RF-DETR module with an optional loss extension, no inference changes."""

    def __init__(self, config: Experiment, *, pretrained: bool = True) -> None:
        model_config, train_config = make_configs(config, pretrained=pretrained)
        # RF-DETR's own pretrained weights include the backbone; avoid a redundant encoder download.
        super().__init__(model_config, train_config, load_encoder_weights=False)
        self.experiment = config
        if not hasattr(self.criterion, "research_extension"):
            raise RuntimeError("RF-DETR is unpatched. Run scripts/vendor.py then install the local fork.")
        if config.sgc.enabled or config.sgc.supervised_scale:
            self.criterion.research_extension = SGCLoss(config.sgc, config.group_detr)
            if config.sgc.enabled:
                self.criterion.weight_dict["loss_sgc"] = 1.0

    def training_step(self, batch: tuple, batch_idx: int) -> Any:
        """Pass actual transformed sizes and epoch progress to the loss before upstream training."""
        samples, targets = batch
        height, width = samples.tensors.shape[-2:]
        if (height, width) != (self.experiment.resolution, self.experiment.resolution):
            raise RuntimeError(f"Fixed-resolution protocol violated: got {height}x{width}")
        # size is set by the dataset's geometric transform; verify against the actual tensor.
        for target in targets:
            if tuple(target["size"].tolist()) != (height, width):
                raise RuntimeError("Target size differs from the model input; scale weights would be wrong")
        extension = self.criterion.research_extension
        if extension is not None:
            extension.epoch_progress = self.current_epoch + batch_idx / max(
                1, self.trainer.num_training_batches
            )
        result = super().training_step(batch, batch_idx)
        loss = result["loss"] if isinstance(result, dict) else result
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch={self.current_epoch},batch={batch_idx}"
            )
        if extension is not None:
            self.log_dict(
                {f"sgc/{key}": value for key, value in extension.last_metrics.items()},
                on_step=True,
                on_epoch=True,
                batch_size=len(targets),
            )
        return result

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Keep enough protocol metadata to refuse an incompatible resume."""
        super().on_save_checkpoint(checkpoint)
        checkpoint["sgc_experiment"] = self.experiment.as_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """A resume continues the exact experiment; it is not an ablation warm start."""
        saved = checkpoint.get("sgc_experiment")
        if saved is None or saved != self.experiment.as_dict():
            raise ValueError("Resume checkpoint does not match the complete experiment configuration")
        super().on_load_checkpoint(checkpoint)


class ResearchEvaluation(Callback):
    """Evaluate the same EMA/base weights that will be saved and used for inference."""

    def __init__(self, config: Experiment, *, pilot: bool = False) -> None:
        super().__init__()
        self.config, self.pilot = config, pilot
        self.records: list[dict] = []
        self.image_ids: list[int] = []
        self.best: dict | None = None
        self.started = 0.0
        self.epoch_started = 0.0
        self.train_elapsed = 0.0
        self.execution_device = torch.device("cpu")
        self.last_train_epoch: int | None = None

    def state_dict(self) -> dict:
        """Persist selection state through Lightning resume."""
        elapsed = time.perf_counter() - self.started if self.started else 0.0
        return {
            "best": self.best,
            "train_elapsed": self.train_elapsed + elapsed,
            "last_train_epoch": self.last_train_epoch,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the previously selected checkpoint's metrics."""
        self.best = state_dict["best"]
        self.train_elapsed = state_dict.get("train_elapsed", 0.0)
        self.last_train_epoch = state_dict.get("last_train_epoch")

    def on_fit_start(self, trainer, pl_module) -> None:
        """Start a run timer and reset process-local peak allocation counters."""
        self.started = time.perf_counter()
        self.execution_device = pl_module.device
        if pl_module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(pl_module.device)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        """Time a whole epoch including its validation."""
        self.epoch_started = time.perf_counter()
        self.last_train_epoch = trainer.current_epoch
        if trainer.current_epoch == self.config.epochs - 1:
            trainer.check_val_every_n_epoch = 1

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        """Do not accumulate records from previous epochs."""
        self.records, self.image_ids = [], []

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx: int = 0
    ) -> None:
        """Collect upstream postprocessing, before any demo confidence threshold."""
        self.records.extend(predictions_to_coco(outputs["results"], outputs["targets"]))
        self.image_ids.extend(int(target["image_id"].item()) for target in outputs["targets"])

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        """Select by AP_small with an explicit mAP floor and reproducible tie rule."""
        if trainer.sanity_checking:
            return
        output = Path(self.config.output_dir)
        # A stand-alone validate after a step-limited fit may report the next epoch.
        epoch = (
            self.last_train_epoch
            if self.last_train_epoch is not None
            else min(trainer.current_epoch, self.config.epochs - 1)
        )
        report = coco_metrics(
            Path(self.config.dataset_dir) / "valid" / "_annotations.coco.json",
            self.records,
            self.config.max_dets,
            self.image_ids,
        )
        report.update(
            {
                "epoch": epoch,
                "seed": self.config.seed,
                "name": self.config.name,
                "weights": "ema" if self.config.use_ema else "base",
                "pilot": self.pilot,
            }
        )
        write_json(output / "validation" / f"epoch_{epoch:03d}.json", report)
        metrics = report["metrics"]
        for key, value in metrics.items():
            if value is not None:
                pl_module.log(
                    f"research/{key}", value, on_step=False, on_epoch=True, prog_bar=key in {"AP", "AP_small"}
                )
        # Undefined small-object AP is a real data issue, not a synthetic zero metric.
        if metrics["AP_small"] is None or metrics["AP"] is None:
            return
        floor = (
            -math.inf
            if self.config.baseline_map is None
            else self.config.baseline_map - self.config.max_map_drop
        )
        eligible = metrics["AP"] >= floor
        better = self.best is None
        if self.best is not None:
            old = self.best["metrics"]
            delta = metrics["AP_small"] - old["AP_small"]
            better = delta > self.config.checkpoint_tie_tolerance or (
                abs(delta) <= self.config.checkpoint_tie_tolerance and metrics["AP"] > old["AP"]
            )
        if eligible and better:
            self.best = report
            # _resolve_eval_model returns exactly the model used by validation_step (EMA when enabled).
            model = pl_module._resolve_eval_model()
            payload = {
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "experiment": self.config.as_dict(),
                "model_config": pl_module.model_config.model_dump(mode="json"),
                "model_name": "RFDETRSmall",
                "epoch": epoch,
                "weights": report["weights"],
                "metrics": metrics,
                "rfdetr_commit": RFDETR_COMMIT,
            }
            atomic_torch_save(payload, output / "best.pt")
            write_json(output / "best_metrics.json", report)
            write_json(output / "best_predictions_valid.json", self.records)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "metrics": metrics,
                    "eligible_for_selection": eligible,
                    "saved_best": eligible and better,
                }
            )
        )

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        """Record runtime and peak VRAM alongside raw CSV losses."""
        elapsed = time.perf_counter() - self.epoch_started
        row = {
            "epoch": trainer.current_epoch,
            "epoch_seconds": elapsed,
            "global_step": trainer.global_step,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(pl_module.device)
            if pl_module.device.type == "cuda"
            else None,
        }
        with (Path(self.config.output_dir) / "timing.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def on_fit_end(self, trainer, pl_module) -> None:
        """Record completed training separately from a pilot or a negative selection outcome."""
        self.train_elapsed += time.perf_counter() - self.started
        write_json(
            Path(self.config.output_dir) / "training_summary.json",
            {
                "status": "pilot_completed" if self.pilot else "completed",
                "gpu_hours": self.train_elapsed / 3600 if self.execution_device.type == "cuda" else 0,
                "wall_seconds": self.train_elapsed,
                "epochs_completed": trainer.current_epoch,
                "best_epoch": self.best["epoch"] if self.best else None,
                "selection_succeeded": self.best is not None,
                "global_step": trainer.global_step,
                "parameters": sum(p.numel() for p in pl_module.model.parameters()),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.execution_device)
                if self.execution_device.type == "cuda"
                else None,
            },
        )


def resume_checkpoint_callback(output: Path) -> ModelCheckpoint:
    """Keep the latest full optimizer/EMA state after every completed epoch."""
    # Lightning 2.6 only refreshes save_last after a normal checkpoint save.
    # save_top_k=0 deferred last.ckpt until training ended. A relative link
    # avoids writing a second full optimizer/EMA copy to the shared filesystem.
    return ModelCheckpoint(
        dirpath=output,
        filename="resume-{epoch:03d}",
        save_last="link",
        save_top_k=1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )


def train(
    config: Experiment,
    resume: str | None = None,
    pilot_steps: int | None = None,
    pretrained: bool = True,
    *,
    baseline_provenance: dict | None = None,
) -> Path:
    """Run training; a pilot is visibly labelled and cannot be frozen as research evidence."""
    config = dataclasses.replace(
        config,
        dataset_dir=str(Path(config.dataset_dir).resolve()),
        output_dir=str(Path(config.output_dir).resolve()),
    )
    seed_run(config)
    if config.name == "B0" and (config.sgc.enabled or config.sgc.supervised_scale):
        raise ValueError("B0 must use the original RF-DETR losses")
    if config.accelerator == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose accelerator=cpu explicitly")
    if config.name != "B0" and config.baseline_map is None and pilot_steps is None:
        raise ValueError("Ablation runs require a B0 mAP reference: pass --baseline-run or set baseline_map")
    if (not pretrained or config.pretrain_weights is None) and pilot_steps is None:
        raise ValueError("Random initialization is allowed only for a labelled smoke/pilot run")
    output = Path(config.output_dir)
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(
            f"Run directory already contains artifacts: {output}; use --resume or a new path"
        )
    if resume is not None and not Path(resume).is_file():
        raise FileNotFoundError(resume)
    for split in ("train", "valid"):
        validate_coco(config.dataset_dir, split, verify_images=False)
    data_manifest = read_json(Path(config.dataset_dir) / "meta" / "manifest.json")
    if pilot_steps is None and not data_manifest.get("official_counts_checked", False):
        raise ValueError("Subset/synthetic datasets are allowed only for labelled pilot runs")
    output.mkdir(parents=True, exist_ok=True)
    existing = output / "config.json"
    if resume and existing.exists() and read_json(existing) != config.as_dict():
        raise ValueError("Run config differs from the existing output directory")
    provenance_file = output / "baseline_reference.json"
    if resume and provenance_file.exists() and read_json(provenance_file) != baseline_provenance:
        raise ValueError("Baseline reference differs from the existing experiment")
    if baseline_provenance is not None:
        write_json(provenance_file, baseline_provenance)
    if resume and (output / "data_manifest.json").exists():
        if read_json(output / "data_manifest.json") != data_manifest:
            raise ValueError("Dataset identity differs from the existing experiment")
    write_json(existing, config.as_dict())
    snapshot_dir = output if resume is None else output / "resume" / str(time.time_ns())
    write_json(snapshot_dir / "environment.json", environment())
    write_json(output / "data_manifest.json", data_manifest)
    module = ResearchModule(config, pretrained=pretrained and resume is None)
    if resume is None:
        initial_digest = state_digest(module.model)
        criterion_digest = sha256(Path(inspect.getfile(type(module.criterion))))
        if baseline_provenance is not None and (
            initial_digest != baseline_provenance["initial_parameters_sha256"]
            or criterion_digest != baseline_provenance["criterion_source_sha256"]
        ):
            raise ValueError("Initial weights or criterion source differ from the paired B0 experiment")
        write_json(
            output / "initialization.json",
            {
                "seed": config.seed,
                "pretrained": pretrained and config.pretrain_weights is not None,
                "model_state_sha256": initial_digest,
                "criterion_source_sha256": criterion_digest,
                "rfdetr_commit": RFDETR_COMMIT,
            },
        )
    write_json(
        snapshot_dir / "upstream_config.json",
        {
            "model": module.model_config.model_dump(mode="json"),
            "train": module.train_config.model_dump(mode="json"),
            "commit": RFDETR_COMMIT,
        },
    )
    datamodule = RFDETRDataModule(module.model_config, module.train_config)
    evaluation = ResearchEvaluation(config, pilot=pilot_steps is not None)
    callbacks: list[Callback] = []
    if config.use_ema:
        callbacks.append(RFDETREMACallback(config.ema_decay, config.ema_tau))
    callbacks.extend(
        [
            evaluation,
            resume_checkpoint_callback(output),
        ]
    )
    overrides = {"max_steps": pilot_steps} if pilot_steps is not None else {}
    trainer = build_trainer(
        module.train_config,
        module.model_config,
        include_training_callbacks=False,
        callbacks=callbacks,
        # CSVLogger reusing the same version removes metrics.csv on startup.
        # Each resume gets its own stream so the original training history survives.
        logger=CSVLogger(
            str(output), name="logs", version="" if resume is None else f"resume_{snapshot_dir.name}"
        ),
        enable_checkpointing=True,
        devices=[config.device] if config.accelerator == "gpu" else 1,
        deterministic="warn" if config.deterministic else False,
        log_every_n_steps=1,
        enable_model_summary=False,
        **overrides,
    )
    try:
        trainer.fit(module, datamodule=datamodule, ckpt_path=resume)
        # A step-limited pilot can stop before its first epoch validation. Still
        # exercise eval/checkpoint/export using the same selected EMA/base weights.
        if pilot_steps is not None and evaluation.best is None:
            trainer.validate(module, datamodule=datamodule, verbose=False)
            summary = read_json(output / "training_summary.json")
            summary["selection_succeeded"] = evaluation.best is not None
            summary["best_epoch"] = evaluation.best["epoch"] if evaluation.best else None
            write_json(output / "training_summary.json", summary)
    except BaseException as exc:
        write_json(output / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
    return output


def experiment_from_dict(value: dict) -> Experiment:
    """Reconstruct a strict saved configuration."""
    return Experiment(**{k: v for k, v in value.items() if k != "sgc"}, sgc=SGCConfig(**value["sgc"]))


def load_inference_model(run_dir: str | Path, device: str | None = None) -> tuple[ResearchModule, Experiment]:
    """Load selected weights without constructing an optimizer or using GT at inference."""
    run_dir = Path(run_dir)
    config = experiment_from_dict(read_json(run_dir / "config.json"))
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["experiment"] != config.as_dict() or checkpoint["rfdetr_commit"] != RFDETR_COMMIT:
        raise ValueError("Selected checkpoint and run configuration do not match")
    module = ResearchModule(config, pretrained=False)
    module.model.load_state_dict(checkpoint["model"], strict=True)
    module.criterion.research_extension = None
    selected_device = device or (f"cuda:{config.device}" if config.accelerator == "gpu" else "cpu")
    module.to(selected_device).eval()
    return module, config
