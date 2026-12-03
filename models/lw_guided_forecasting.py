"""Separate history and observed target crops for guided feature prediction."""

import torch
import torch.nn as nn

from models.blocks import CrossAttention, StackedConvBlock
from models.recon_head import build_mirrored_head
from utils.reconstruction_scores import normalize_score_mode, residual_scores, score_autocast


class ForecastingEngine:
    """Split the token grid by a history-to-target ratio."""

    def __init__(self, stride, context_crop=1, target_crop=1):
        if (context_crop is None) != (target_crop is None):
            raise ValueError("set both context_crop and target_crop, or neither")
        if context_crop is None:
            context_crop = target_crop = 1
        if any(type(parts) is not int or parts < 1 for parts in (context_crop, target_crop)):
            raise ValueError("context_crop and target_crop must be positive integer parts")
        self.stride = stride
        self.context = context_crop
        self.target = target_crop

    def raw_crops(self, window):
        """Return half-open raw intervals with the split on the token grid."""
        parts = self.context + self.target
        required = self.stride * parts
        if window < required or window % required:
            raise ValueError(f"window {window} must be a positive multiple of {required} "
                             f"for a {self.context}:{self.target} guided crop")
        boundary = (window // parts) * self.context
        return (0, boundary), (boundary, window)


def _projection(in_dim, options):
    """Build convolutions that preserve the backbone token grid."""
    settings = dict(options)
    channels = settings.pop("channels")
    projection = StackedConvBlock(in_dim, channels, **settings)
    if any(stride != 1 for stride in projection.strides):
        raise ValueError("guided Q/K/V and head strides must preserve the token grid")
    return projection


class CrossAttentionLeWM(nn.Module):
    """History provides key/value; the observed target crop provides query."""

    def __init__(self, encoder, freeze_encoder=False, target="features",
                 context_crop=None, target_crop=None, qkv=None,
                 cross_attention=None, head=None, score_mode="l1", amp=None,
                 backbone=None, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        self.encoder = encoder
        self.backbone_frozen, self.encoder_frozen = freeze_backbone, freeze_encoder
        self.backbone.requires_grad_(not freeze_backbone)
        self.encoder.requires_grad_(not freeze_encoder)
        self.train()
        self.total_stride = getattr(self.backbone, "total_stride", 1) * encoder.total_stride
        if target not in ("features", "query", "input"):
            raise ValueError("target must be features, query, or input")
        self.target = target
        self.engine = ForecastingEngine(self.total_stride, context_crop, target_crop)
        self.score_mode = normalize_score_mode(score_mode)
        self.amp = dict(amp or {})
        self.anti_collapse = "sigreg"

        dim = encoder.output_dims
        qkv_settings = {"channels": (8,), "kernels": 3, "causal": True}
        qkv_settings.update(qkv or {})
        self.query = _projection(dim, qkv_settings)
        self.key = _projection(dim, qkv_settings)
        self.value = _projection(dim, qkv_settings)
        qkv_dim = self.query.out_channels

        attention_settings = {"dropout": 0.0}
        attention_settings.update(cross_attention or {})
        self.attention = CrossAttention(**attention_settings)
        if qkv_dim % self.attention.num_heads:
            raise ValueError("Q/K/V output channels must be divisible by num_heads")

        head_settings = {"channels": (64, 32), "kernels": 5, "causal": True}
        head_settings.update(head or {})
        hidden = _projection(qkv_dim, head_settings)
        output_dim = qkv_dim if target == "query" else dim
        modules = [hidden, nn.Conv1d(hidden.out_channels, output_dim, kernel_size=1)]
        if target == "input":
            modules.append(build_mirrored_head(encoder, backbone=backbone))
        self.predictor = nn.Sequential(*modules)

    def validate_window(self, window):
        return self.engine.raw_crops(window)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def score_span(self, window):
        _, target = self.validate_window(window)
        return target

    def forward(self, x):
        context, target = self.validate_window(x.size(-1))
        history = self.encoder(self.backbone(x[..., slice(*context)]))
        future_input = x[..., slice(*target)]
        future_features = self.encoder(self.backbone(future_input))
        query = self.query(future_features)
        attended = self.attention(query, self.key(history), self.value(history))
        expected = {"features": future_features, "input": future_input, "query": query}[self.target]
        return {
            "known_latents": history,
            "unknown_latents": future_features,
            "latents": future_features,
            "predicted": self.predictor(attended),
            "action": {"act": query, "film": None, "act_output": None},
            "targets": {"reconstruction": expected},
            "offset": target[0],
        }

    def fit(self, x):
        return self(x)

    @torch.no_grad()
    def score(self, x):
        """Score the target crop only, placing one token score per raw stride cell."""
        was_training = self.training
        self.eval()
        try:
            with score_autocast(x, self.amp):
                outputs = self(x)
            return residual_scores(
                outputs["predicted"], outputs["targets"]["reconstruction"], self.score_mode,
                stride=1 if self.target == "input" else self.total_stride,
                offset=outputs["offset"],
            )
        finally:
            self.train(was_training)
