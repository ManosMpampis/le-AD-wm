"""Phase-2 reconstruction model: frozen-able steered encoder + mirrored head.

Default inference (grilled Q6) is encoder + head only: fully convolutional,
timestep-agnostic for any W with W % S == 0. Score reduction is configurable.

Aux-crop inference (grilled Q10) reuses the frozen pretext TimeAuxiliary:
Z = encoder(X) is cropped at latent resolution where sigmoid(mask_logits)
> 0.5 (connected components), each Z[:,:,l:r] goes straight through the
same head, crop errors are filed back at input steps [l*S, r*S), everything
else scores 0. Empty proposal -> all zeros (classified normal, Q10c).
Training is always on full normal windows (Q10b).
"""

import torch
from torch import nn
from models.recon_head import build_mirrored_head
from utils.reconstruction_scores import normalize_score_mode, residual_scores


def _connected_components_1d(flags):
    """1D True-runs -> [(l, r)] with r exclusive (python ints)."""
    runs, start = [], None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((int(start), int(i)))
            start = None
    if start is not None:
        runs.append((int(start), int(len(flags))))
    return runs


class ReconModel(nn.Module):
    """Encoder + mirrored recon head (+ optional aux for aux-crop)."""

    def __init__(self, encoder, head=None, aux=None, score_mode="l1",
                 *, recon_kwargs=None, freeze_encoder=False, score_aux_crop=False,
                 backbone=None, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        self.encoder = encoder
        self.backbone_frozen, self.encoder_frozen = freeze_backbone, freeze_encoder
        self.backbone.requires_grad_(not freeze_backbone)
        self.encoder.requires_grad_(not freeze_encoder)
        self.train()
        options = {"norm": getattr(encoder, "norm", "batch"), "dropout": getattr(encoder, "dropout", 0.0)}
        options.update(recon_kwargs or {})
        self.head = head if head is not None else build_mirrored_head(encoder, backbone=backbone, **options)
        self.aux = aux
        self.score_mode = normalize_score_mode(score_mode)
        self.score_aux_crop = score_aux_crop
        self.total_stride = getattr(self.backbone, "total_stride", 1) * encoder.total_stride
        self.level_dims = [encoder.output_dims]
        self.level_strides = [self.total_stride]
        self.anti_collapse = "none"

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def score_span(self, window):
        return 0, window

    def reconstruct(self, x):
        return self(x)["recon"]

    def forward(self, x, mask=None, action=None):
        z = self.encoder(self.backbone(x))
        return {"recon": self.head(z), "targets": {"reconstruction": x}, "latents": z}

    def fit(self, x):
        return self(x)

    @torch.no_grad()
    def score(self, x, aux_crop=None):
        """Score either the full input or only segments proposed by the auxiliary head."""
        if aux_crop is None:
            aux_crop = self.score_aux_crop
        was_training = self.training
        self.eval()
        try:
            z = self.encoder(self.backbone(x))
            if not aux_crop:
                return residual_scores(self.head(z), x, self.score_mode)
            if self.aux is None:
                raise ValueError("aux_crop=True requires an auxiliary head")
            logits, _ = self.aux(z)
            aux_stride = getattr(self.aux, "stride", 1)
            flags = (logits > 0).repeat_interleave(aux_stride, dim=-1)[..., :z.size(-1)]
            stride = self.total_stride
            fused = x.new_zeros((x.size(0), x.size(-1)), dtype=torch.float32)
            errors = x.new_zeros(x.shape, dtype=torch.float32)
            for i, row in enumerate(flags.tolist()):
                for left, right in _connected_components_1d(row):
                    raw = slice(left * stride, right * stride)
                    prediction = self.head(z[i:i + 1, :, left:right])
                    crop = residual_scores(prediction, x[i:i + 1, :, raw], self.score_mode)
                    fused[i, raw] = crop["fused"][0]
                    for ch, signal in enumerate(crop["signals"].values()):
                        errors[i, ch, raw] = signal[0]
            return {"fused": fused,
                    "signals": {f"channel/{i}": errors[:, i] for i in range(errors.size(1))},
                    "offset": 0}
        finally:
            self.train(was_training)

    def score_with_flag(self, x):
        return self.score(x)
