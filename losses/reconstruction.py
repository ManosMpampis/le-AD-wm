"""Reconstruction errors for signal and latent targets."""

import torch.nn as nn
import torch.nn.functional as F


def reconstruction_error(prediction, target, loss="l1", tau=1.0):
    """Mean L1, MSE or symmetric KL across channels."""
    prediction, target = prediction.float(), target.float()
    if loss == "l1":
        return F.l1_loss(prediction, target)
    if loss == "mse":
        return F.mse_loss(prediction, target)
    if loss != "kl":
        raise ValueError(f"Invalid reconstruction loss: {loss}")
    log_p = F.log_softmax(prediction / tau, dim=1)
    log_q = F.log_softmax(target / tau, dim=1)
    kl_pq = (log_p.exp() * (log_p - log_q)).sum(dim=1).mean()
    kl_qp = (log_q.exp() * (log_q - log_p)).sum(dim=1).mean()
    return 0.5 * (kl_pq + kl_qp)


class ReconstructionLoss(nn.Module):
    def __init__(self, loss="l1", tau=1.0, beta=0.0):
        super().__init__()
        self.loss = loss.lower()
        if self.loss not in ("kl", "l1", "mse"):
            raise ValueError(f"Invalid reconstruction loss: {loss}")
        self.tau = max(float(tau), 1e-3)
        self.beta = float(beta)

    def forward(self, outputs):
        error = reconstruction_error(outputs["recon"], outputs["targets"]["reconstruction"],
                                     self.loss, self.tau)
        losses = {"loss": error, "pred_loss": error}
        if self.beta and outputs.get("mu") is not None:
            mu, logvar = outputs["mu"].float(), outputs["logvar"].float()
            kl = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar).mean()
            losses.update(loss=error + self.beta * kl, kl=kl)
        return losses


ReconL1Loss = ReconstructionLoss
