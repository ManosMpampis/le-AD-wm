"""Train a window model and select it by validation loss."""

import random

import numpy as np
import torch

from utils.checkpointing import Checkpoints, preserve_rng, restore_rng
from utils.evaluation_logging import (
    latent_variance,
    loss_metrics,
    record_epoch,
    record_evaluation,
    record_losses,
    truncate_epoch_history,
)
from utils.evaluation_schedule import should_evaluate
from utils.utils import AverageMeter


class Trainer:
    def __init__(self, p, model, criterion, optimizer, scheduler, device, logger):
        self.p = p
        self.model, self.criterion = model, criterion
        self.optimizer, self.scheduler = optimizer, scheduler
        self.device, self.logger = device, logger
        self.amp = p["amp"].get("enabled", False)
        self.dtype = getattr(torch, p["amp"].get("dtype", "torch.bfloat16").split(".")[-1])
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)

    def _forward_loss(self, batch):
        ts = batch["ts_org"].to(self.device, non_blocking=True).transpose(1, 2).contiguous()
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.amp):
            outputs = self.model.fit(ts)
            losses = self.criterion(outputs)
        return losses, outputs.get("latents"), ts.size(0)

    @staticmethod
    def _update_meters(meters, losses, latents, count):
        values = loss_metrics(losses)
        if latents is not None:
            values["latent_var"] = latent_variance(latents)
        for key, value in values.items():
            if key not in meters:
                meters[key] = AverageMeter(key, ":.4e")
            scalar = float(value.detach()) if torch.is_tensor(value) else float(value)
            meters[key].update(scalar, count)

    def _check_loss(self, loss, split, epoch, batch):
        if loss.ndim != 0 or not torch.isfinite(loss).item():
            raise ValueError(f"{self.p['phase']} {split} epoch {epoch}, batch {batch}: "
                             f"expected a finite scalar loss, got {loss.detach()}")

    def train_one_epoch(self, loader, epoch):
        self.model.train()
        meters = {}
        for number, batch in enumerate(loader, 1):
            self.optimizer.zero_grad(set_to_none=True)
            losses, latents, count = self._forward_loss(batch)
            self._check_loss(losses["loss"], "train", epoch, number)
            self.scaler.scale(losses["loss"]).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self._update_meters(meters, losses, latents, count)
        return {key: meter.avg for key, meter in meters.items()}

    @torch.no_grad()
    def validate(self, loader, epoch=None):
        """Repeat corruption and projection draws without advancing training RNG."""
        self.model.eval()
        meters = {}
        with preserve_rng(self.device):
            seed = self.p.get("validation_seed", self.p["seed"])
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(seed)
            for number, batch in enumerate(loader, 1):
                losses, latents, count = self._forward_loss(batch)
                self._check_loss(losses["loss"], "validation", epoch, number)
                self._update_meters(meters, losses, latents, count)
        if not meters:
            raise ValueError("empty validation loader")
        return {key: meter.avg for key, meter in meters.items()}

    def resume(self, checkpoint):
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.criterion.load_state_dict(checkpoint["criterion"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"], self.device)
        step = checkpoint["epoch"]
        self.logger.resume_from(step)
        truncate_epoch_history(self.p["dir"], step)

    def fit(self, train_loader, val_loader, *, inference, checkpoint=None,
            evaluator=None, calibration_data=None, test_data=None, test_loader=None):
        start_epoch = checkpoint["epoch"] if checkpoint is not None else 0
        if checkpoint is not None:
            self.resume(checkpoint)
        checkpoints = Checkpoints(
            self.p, self.model, self.optimizer, self.scheduler, self.criterion,
            self.scaler, self.device, inference=inference,
            best=checkpoint["best"] if checkpoint is not None else None,
        )
        epochs = self.p["epochs"]
        for epoch in range(start_epoch + 1, epochs + 1):
            train = self.train_one_epoch(train_loader, epoch)
            validation = self.validate(val_loader, epoch)
            losses = {"train": train, "validation": validation}
            if test_loader is not None:
                validation_test = self.validate(test_loader, epoch)
                losses["validation_test"] = validation_test #data will be as it was changed from the last plan
            self.scheduler.step()
            for split, values in losses.items():
                self.logger.metrics_summary(split, values, epoch)
                record_losses(self.p, split, values, epoch, self.logger.log)
            self.logger.scalar_summary("train", "learning_rate",
                                       self.optimizer.param_groups[0]["lr"], epoch)
            record_epoch(self.p["dir"], epoch, losses)
            evaluate = evaluator is not None and should_evaluate(epoch, epochs, self.p["eval_every"])
            checkpoints.update(epoch, losses, evaluate=evaluate)
            if evaluate:
                with preserve_rng(self.device):
                    calibration = evaluator.calibrate(self.model, calibration_data)
                    metrics = evaluator.evaluate(self.model, test_data, calibration=calibration,
                                                 live=False, epoch=epoch)
                record_evaluation(self.p["dir"], self.logger, metrics, epoch, calibration)
        return checkpoints.best
