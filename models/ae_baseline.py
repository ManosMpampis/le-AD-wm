"""Matched from-scratch reconstruction arms for the LeWM comparison."""

import torch
from torch import nn

from models.recon_head import build_mirrored_head
from utils.reconstruction_scores import normalize_score_mode, residual_scores


class ReconstructionBaseline(nn.Module):
    """The same encoder and decoder in both arms, with a posterior for VAE."""

    def __init__(self, encoder, *, variational, recon_kwargs=None, score_mode="l1",
                 freeze_encoder=False, backbone=None, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        self.encoder = encoder
        self.backbone_frozen, self.encoder_frozen = freeze_backbone, freeze_encoder
        self.backbone.requires_grad_(not freeze_backbone)
        self.encoder.requires_grad_(not freeze_encoder)
        self.train()
        options = {"norm": getattr(encoder, "norm", "batch"), "dropout": getattr(encoder, "dropout", 0.0)}
        options.update(recon_kwargs or {})
        self.decoder = build_mirrored_head(encoder, backbone=backbone, **options)
        self.variational = variational
        self.score_mode = normalize_score_mode(score_mode)
        self.anti_collapse = "none"
        if variational:
            dim = encoder.output_dims
            self.mu = nn.Conv1d(dim, dim, kernel_size=1)
            self.logvar = nn.Conv1d(dim, dim, kernel_size=1)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def score_span(self, window):
        return 0, window

    def forward(self, x, sample=None):
        z = self.encoder(self.backbone(x))
        mu = logvar = None
        if self.variational:
            mu = self.mu(z)
            logvar = self.logvar(z).clamp(-20.0, 20.0)
            z = mu
            sample = self.training if sample is None else sample
            if sample:
                z = z + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return {
            "recon": self.decoder(z), "targets": {"reconstruction": x},
            "mu": mu, "logvar": logvar, "latents": z if mu is None else mu,
        }

    def fit(self, x):
        return self(x)

    @torch.no_grad()
    def score(self, x):
        """Evaluate full-window residuals, using the posterior mean for VAE."""
        was_training = self.training
        self.eval()
        try:
            return residual_scores(self(x, sample=False)["recon"], x, self.score_mode)
        finally:
            self.train(was_training)
