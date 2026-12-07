"""Marginal likelihood of one latent action per trajectory, plus dual SIGReg."""

import math

import torch
from torch import nn

from losses.sigreg import SIGReg


def token_costs(predicted, target, sigma):
    """Gaussian energy [B,K,T]. The omitted constant is fixed across actions."""
    if predicted.ndim != 4 or target.shape != predicted.shape[:1] + predicted.shape[2:]:
        raise ValueError("expected predictions [B,K,D,T] and target [B,D,T]")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return 0.5 * ((predicted.float() - target[:, None].float()) / sigma).square().sum(2)


def log_joint(log_prior, costs):
    """Sum over time first. A single action must explain the entire target."""
    if log_prior.shape != costs.shape[:2]:
        raise ValueError("expected one log prior per candidate and window")
    return log_prior - costs.sum(-1)


class ActionForecastingLoss(nn.Module):
    """Train all codes without action labels, independent of the inference search.

    For a pair of crops the posterior r = softmax(log prior - trajectory cost)
    assigns credit to each code. Before normalization the gradient with respect
    to each cost is r, and the gradient on the prior logits is prior - r.
    """

    def __init__(self, w_pred=1.0, lambda_sigreg=0.1, lambda_sigreg_tgt=0.1,
                 sigreg_kwargs=None):
        super().__init__()
        if any(not math.isfinite(w) or w < 0
               for w in (w_pred, lambda_sigreg, lambda_sigreg_tgt)):
            raise ValueError("loss weights must be finite and nonnegative")
        self.w_pred = w_pred
        self.lambda_sigreg = lambda_sigreg
        self.lambda_sigreg_tgt = lambda_sigreg_tgt
        self.sigreg = SIGReg(**(sigreg_kwargs or {}))

    def forward(self, outputs):
        history, target = outputs["known_latents"], outputs["unknown_latents"]
        costs = token_costs(outputs["predicted"], target, outputs["sigma"])
        log_prior = outputs["action_logits"].float().log_softmax(-1)
        joint = log_joint(log_prior, costs)
        # Normalize only after integrating out the action, preserving its prior.
        pred = -joint.logsumexp(-1).mean() / (target.size(1) * target.size(2))
        zero = pred.new_zeros(())
        known = self.sigreg({"history": history.float()}) if self.lambda_sigreg else zero
        unknown = self.sigreg({"future": target.float()}) if self.lambda_sigreg_tgt else zero
        loss = self.w_pred * pred + self.lambda_sigreg * known + self.lambda_sigreg_tgt * unknown
        parts = {"loss": loss, "pred_loss": pred, "sigreg": known, "sigreg_tgt": unknown}

        # The trainer averages these by sample count. Usage is the fraction of
        # posterior mass per code, so an ambiguous example can credit many codes.
        with torch.no_grad():
            log_r = joint.log_softmax(-1)
            r = log_r.exp()
            parts["action_surprise"] = (r * (log_r - log_prior)).sum(-1).mean()
            parts["mismatch"] = (r * costs.sum(-1)).sum(-1).mean()
            parts.update({f"action_usage_{i}": mass for i, mass in enumerate(r.mean(0))})
        return parts
