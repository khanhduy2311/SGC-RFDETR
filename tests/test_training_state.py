"""Checkpoint metadata regression coverage without training a model."""

from types import SimpleNamespace

from sgc_rfdetr.config import Experiment
from sgc_rfdetr.io import read_json


def test_post_fit_validation_uses_last_trained_epoch(monkeypatch, tmp_path):
    from sgc_rfdetr.training import ResearchEvaluation

    monkeypatch.setattr(
        "sgc_rfdetr.training.coco_metrics",
        lambda *args, **kwargs: {"metrics": {"AP": None, "AP_small": None}},
    )
    callback = ResearchEvaluation(Experiment(output_dir=str(tmp_path), epochs=3), pilot=True)
    trainer = SimpleNamespace(current_epoch=0, sanity_checking=False)
    callback.on_train_epoch_start(trainer, None)
    restored = ResearchEvaluation(callback.config, pilot=True)
    restored.load_state_dict(callback.state_dict())
    trainer.current_epoch = 1  # Lightning increments this after a stopped fit.
    restored.on_validation_epoch_end(trainer, None)
    assert read_json(tmp_path / "validation" / "epoch_000.json")["epoch"] == 0


def test_full_checkpoint_exists_before_training_finishes_and_resumes(tmp_path):
    import pytorch_lightning as pl
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from sgc_rfdetr.training import resume_checkpoint_callback

    class TinyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)

        def training_step(self, batch, batch_idx):
            return self.layer(batch[0]).square().mean()

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=0.01)

    class VerifyDuringFit(pl.Callback):
        checked = False

        def on_train_epoch_start(self, trainer, module):
            if trainer.current_epoch == 1:
                checkpoint = torch.load(tmp_path / "last.ckpt", weights_only=False)
                assert checkpoint["global_step"] == 2
                assert checkpoint["optimizer_states"][0]["state"]
                self.checked = True

    loader = DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=2)
    verifier = VerifyDuringFit()
    options = dict(
        accelerator="cpu", devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False
    )
    trainer = pl.Trainer(max_epochs=2, callbacks=[verifier, resume_checkpoint_callback(tmp_path)], **options)
    trainer.fit(TinyModel(), loader)
    assert verifier.checked
    assert torch.load(tmp_path / "last.ckpt", weights_only=False)["global_step"] == 4
    resumed = pl.Trainer(max_epochs=3, callbacks=[resume_checkpoint_callback(tmp_path)], **options)
    resumed.fit(TinyModel(), loader, ckpt_path=tmp_path / "last.ckpt")
    assert resumed.global_step == 6
