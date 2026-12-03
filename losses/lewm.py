"""LeWM prediction, optional auxiliary mask loss, and dual encoder SIGReg."""

import torch.nn as nn
import torch.nn.functional as F

from losses.reconstruction import reconstruction_error
from losses.sigreg import SIGReg


class LeWMLoss(nn.Module):
    """Supervise the prediction and regularize both encoder views."""

    def __init__(self, loss="kl", w_pred=1.0, w_aux=1.0, lambda_sigreg=0.1,
                 lambda_sigreg_tgt=0.1, tau=1.0, sigreg_kwargs=None):
        super().__init__()
        self.loss = str(loss).lower()
        if self.loss not in ("kl", "mse", "l1"):
            raise ValueError(f"invalid prediction loss {loss!r}")
        self.w_pred = float(w_pred)
        self.w_aux = float(w_aux)
        self.lambda_sigreg = float(lambda_sigreg)
        self.lambda_sigreg_tgt = float(lambda_sigreg_tgt)
        self.tau = float(tau)
        self.sigreg = SIGReg(**(sigreg_kwargs or {}))

    def _latent_loss(self, pred, target):
        return reconstruction_error(pred, target, self.loss, max(self.tau, 1e-3))

    def forward(self, outputs):
        targets = outputs["targets"]
        pred_loss = self._latent_loss(outputs["predicted"], targets["reconstruction"])
        known = self.sigreg({"backbone": outputs["known_latents"]})
        unknown = self.sigreg({"backbone": outputs["unknown_latents"]})
        loss = self.w_pred * pred_loss + self.lambda_sigreg * known + self.lambda_sigreg_tgt * unknown
        parts = {"loss": loss, "pred_loss": pred_loss, "sigreg": known, "sigreg_tgt": unknown}

        if targets.get("aux") is not None:
            logits = outputs["action"]["act_output"]
            aux_loss = F.mse_loss(logits.float().sigmoid(), targets["aux"].float())
            parts.update(loss=loss + self.w_aux * aux_loss, aux_loss=aux_loss)
        return parts
