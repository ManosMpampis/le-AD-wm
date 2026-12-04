"""Atomic training snapshots and inference exports."""

from contextlib import contextmanager
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch


LATEST_CHECKPOINT = "checkpoint.pth.tar"
BEST_CHECKPOINT = "best_checkpoint.pth.tar"
FINAL_CHECKPOINT = "final.pth.tar"


def capture_rng(device):
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def preserve_rng(device):
    state = capture_rng(device)
    cuda_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        try:
            yield
        finally:
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])


def inference_metadata(config, dataset, model, evaluator=None):
    train_rows, validation_rows = len(dataset.data), len(dataset.val_data)
    validation_start = dataset.validation_start
    result = {
        "framework": config["framework"],
        "data": config["data"],
        "window_length": config["data"]["wsz"],
        "stride": config["data"]["stride"],
        "normalization": {"mean": dataset.mean.tolist(), "scale": dataset.std.tolist()},
        "input_channels": dataset.features,
        "feature_order": list(range(dataset.features)),
        "training_split": {
            "official_train_rows": validation_start + validation_rows,
            "train_rows": train_rows,
            "validation_start": validation_start,
            "validation_rows": validation_rows,
        },
        "score_mode": model.score_mode,
        "backbone_source": config.get("backbone_source"),
        "encoder_source": config.get("encoder_source"),
    }
    if evaluator is not None:
        result["evaluator"] = config["evaluator"]
        result["score_spans"] = {name: [0, model.score_length(plan.input_window)]
                                 for name, plan in evaluator.plans.items()}
    return result


class Checkpoints:
    def __init__(self, config, model, optimizer, scheduler, criterion, scaler, device,
                 *, inference, best=None):
        self.config, self.model = config, model
        self.optimizer, self.scheduler = optimizer, scheduler
        self.criterion, self.scaler, self.device = criterion, scaler, device
        self.directory = Path(config["dir"])
        self.best = dict(best or {"validation_loss": float("inf"), "epoch": None})
        self.inference = inference
        self.save_every = config["save_every"]

    @staticmethod
    def save(payload, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(payload, stream)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def update(self, epoch, losses, *, evaluate=False):
        value = losses["validation"]["loss"]
        improved = np.isfinite(value) and value < self.best["validation_loss"]
        if improved:
            self.best = {"validation_loss": float(value), "epoch": epoch}
        periodic = self.save_every > 0 and epoch % self.save_every == 0
        if not (improved or periodic or evaluate or epoch == self.config["epochs"]):
            return
        payload = {
            "kind": "training", "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "criterion": self.criterion.state_dict(), "scaler": self.scaler.state_dict(),
            "rng": capture_rng(self.device), "epoch": epoch, "next_epoch": epoch,
            "best": self.best.copy(), "losses": losses,
            "config": self.config, "inference": self.inference,
        }
        if improved:
            self.save(payload, self.directory / BEST_CHECKPOINT)
        self.save(payload, self.directory / LATEST_CHECKPOINT)
