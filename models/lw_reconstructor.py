"""Single-scale reconstruction LeWM models with time or frequency predictors.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (Conv1dSamePadding, Conv2dSamePadding, ConvBlock1d,
                           ConvBlock2d, StackedConvBlock)
from utils.masking_steered import TorchSubAnomalyMaskCollator
from utils.reconstruction_scores import normalize_score_mode, residual_scores, score_autocast


# Action
class TimeAuxiliary(nn.Module):
    """Convolution time auxiliary: localizes mask, feeds FiLM features.

    Action is never an input here (LeWM requirement); the mask head learns
    purely from Encoder(X_inj).
    """

    def __init__(self, in_dim: int, channels=(32, 32, 32),
                 kernels=(3, 5, 7), strides=1, act: str = "gelu", norm: str = "batch", 
                 dropout: float = 0.1):
        super().__init__()
        # The action head can downsample further than the encoder. Keep both
        # grids explicit so mask labels and action placement use the same cells.
        stack = StackedConvBlock(in_dim, channels, kernels, strides,
                                 act=act, norm=norm, dropout=dropout)
        self.convs = stack.layers
        self.stride = math.prod(stack.strides)
        self.feat_dim = stack.out_channels
        self.mask_head = Conv1dSamePadding(self.feat_dim, 1, kernel_size=1)

    def forward(self, z):
        """Return (mask_logits (B, W), film_features (B, Da, W))."""
        h = self.convs(z)
        logits = self.mask_head(h).squeeze(1)
        return logits, h

# Action input to predictor mechanism
class IdentityFilm(nn.Module):
    """Identity FiLM: no time steering."""

    def __init__(self):
        super().__init__()

    def forward(self, h_f, aux_feat):
        return h_f


class TimeVaryingFiLM(nn.Module):
    """Per-timestep FiLM: aux time features -> gamma/beta broadcast over F."""

    def __init__(self, aux_dim: int, freq_dim: int):
        super().__init__()
        self.to_gamma = nn.Conv1d(aux_dim, freq_dim, kernel_size=1)
        self.to_beta = nn.Conv1d(aux_dim, freq_dim, kernel_size=1)
        for layer in (self.to_gamma, self.to_beta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h_f, aux_feat):
        """Modulate (B, Df, T', F) by time-indexed (B, Da, W) features."""
        t_prime = h_f.size(2)
        a = F.interpolate(aux_feat, size=t_prime, mode="linear",
                          align_corners=False)
        gamma = self.to_gamma(a).unsqueeze(-1)
        beta = self.to_beta(a).unsqueeze(-1)
        return (1 + gamma) * h_f + beta


class TimeFiLM(nn.Module):
    """Per-position FiLM for a 1D temporal feature map."""

    def __init__(self, aux_dim: int, channels: int):
        super().__init__()
        self.to_gamma = nn.Conv1d(aux_dim, channels, 1)
        self.to_beta = nn.Conv1d(aux_dim, channels, 1)
        for layer in (self.to_gamma, self.to_beta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h, aux_feat):
        a = F.interpolate(aux_feat, size=h.size(-1), mode="linear",
                          align_corners=False)
        return (1 + self.to_gamma(a)) * h + self.to_beta(a)

# Predictors
class TimePredictor(nn.Module):
    """Temporal convolution neck with the same three-scale FiLM interface."""

    def __init__(self, in_dim: int, stem_channels: int = 64,
                 neck_widths=(64, 64, 64), aux_dim: int = 32, act: str = "gelu", norm: str = "batch",
                 time_steering: bool = True, dropout: float = 0.1, n_fft: int = 0, hop_length: int = 0, win_length: int = 0):
        super().__init__()
        widths = [int(c) for c in neck_widths]
        if len(widths) != 3:
            raise ValueError("neck_widths must contain three channel counts")
        w0, w1, w2 = widths
        self.stem_conv = ConvBlock1d(in_dim, stem_channels, kernel=7,
                                     dropout=dropout, act=act, norm=norm)
        self.in_proj = ConvBlock1d(stem_channels, w0, kernel=3, act=act, norm=norm, dropout=dropout)

        self.c0 = ConvBlock1d(w0, w1, kernel=3, stride=2, act=act, norm=norm, dropout=dropout)
        self.c1 = ConvBlock1d(w1, w2, kernel=3, stride=2, act=act, norm=norm, dropout=dropout)
        self.c2 = ConvBlock1d(w2, w2, kernel=3, act=act, norm=norm, dropout=dropout)
        self.up2 = ConvBlock1d(w2 + w1, w1, kernel=3, act=act, norm=norm, dropout=dropout)
        self.up1 = ConvBlock1d(w1 + w0, w0, kernel=3, act=act, norm=norm, dropout=dropout)
        self.down_p0 = ConvBlock1d(w0, w0, kernel=3, stride=2, act=act, norm=norm, dropout=dropout)
        self.pan1 = ConvBlock1d(w0 + w1, w1, kernel=3, act=act, norm=norm, dropout=dropout)
        self.final = ConvBlock1d(w1 + w0, w0, kernel=3, act=act, norm=norm, dropout=dropout)
        self.to_latent = Conv1dSamePadding(w0, in_dim, kernel_size=1)

        self.film0 = TimeFiLM(aux_dim, w1) if time_steering else IdentityFilm()
        self.film1 = TimeFiLM(aux_dim, w2) if time_steering else IdentityFilm()
        self.film2 = TimeFiLM(aux_dim, w2) if time_steering else IdentityFilm()

    def forward(self, z_tok, aux_feat):
        g = self.in_proj(self.stem_conv(z_tok))
        d1 = self.film0(self.c0(g), aux_feat)
        d2 = self.film1(self.c1(d1), aux_feat)
        p2 = self.film2(self.c2(d2), aux_feat)
        p1 = self.up2(torch.cat([
            F.interpolate(p2, size=d1.size(-1), mode="nearest"), d1], dim=1))
        p0 = self.up1(torch.cat([
            F.interpolate(p1, size=g.size(-1), mode="nearest"), g], dim=1))
        n1 = self.pan1(torch.cat([self.down_p0(p0), p1], dim=1))
        n0 = self.final(torch.cat([
            F.interpolate(n1, size=p0.size(-1), mode="nearest"), p0], dim=1))
        return self.to_latent(n0)


class FreqPredictor(nn.Module):
    """Frequency-only predictor: token-masked latents -> STFT -> neck -> iSTFT.

    The what-to-reconstruct signal is mask-token replacement applied by the
    model before entry (option 4): masked latent positions already show the
    learned token, so the stem takes latents alone with no mask concat.
    STFT/iSTFT run in float32 for AMP safety; the neck is real-valued 2D
    convs on stacked real/imag channels with YOLO-style concat fusion:
    strided down path, top-down upsample+concat path, bottom-up PAN path.
    """

    def __init__(self, in_dim: int, stem_channels: int = 64,
                 neck_widths=(64, 64, 64), aux_dim: int = 32, act: str = "gelu", norm: str = "batch",
                 dropout: float = 0.1, n_fft: int = 64, hop_length: int = 16, win_length: int = 64,
                 time_steering: bool = True):
        super().__init__()
        self.in_dim = int(in_dim)
        self.stem_channels = int(stem_channels)
        self.stem_conv = ConvBlock1d(self.in_dim, self.stem_channels,
                                     kernel=7, stride=1, act=act, norm=norm,
                                     dropout=dropout)

        w = [int(c) for c in neck_widths]
        if len(w) != 3:
            raise ValueError("neck_widths must contain three channel counts")
        self.in_proj = ConvBlock2d(2 * self.stem_channels, w[0], act=act, norm=norm, dropout=dropout)
        self.c0 = ConvBlock2d(w[0], w[1], stride=2, act=act, norm=norm, dropout=dropout)
        self.c1 = ConvBlock2d(w[1], w[2], stride=2, act=act, norm=norm, dropout=dropout)
        self.c2 = ConvBlock2d(w[2], w[2], act=act, norm=norm, dropout=dropout)
        self.up2 = ConvBlock2d(w[2] + w[1], w[1], act=act, norm=norm, dropout=dropout)
        self.up1 = ConvBlock2d(w[1] + w[0], w[0], act=act, norm=norm, dropout=dropout)
        self.down_p0 = ConvBlock2d(w[0], w[0], stride=2, act=act, norm=norm, dropout=dropout)
        self.pan1 = ConvBlock2d(w[0] + w[1], w[1], act=act, norm=norm, dropout=dropout)
        self.final = ConvBlock2d(w[1] + w[0], w[0], act=act, norm=norm, dropout=dropout)
        self.out_proj = Conv2dSamePadding(w[0], 2 * self.stem_channels, kernel_size=1)
        self.to_latent = Conv1dSamePadding(self.stem_channels, self.in_dim, kernel_size=1)

        self.film0 = TimeVaryingFiLM(aux_dim, w[1]) if time_steering else IdentityFilm()
        self.film1 = TimeVaryingFiLM(aux_dim, w[2]) if time_steering else IdentityFilm()
        self.film2 = TimeVaryingFiLM(aux_dim, w[2]) if time_steering else IdentityFilm()

        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        if min(self.n_fft, self.hop_length, self.win_length) < 1:
            raise ValueError("STFT dimensions must be positive")

    def _resolve_stft(self, w: int):
        n_fft = min(self.n_fft, w)
        win = min(self.win_length, n_fft)
        hop = min(self.hop_length, max(win // 4, 1))
        return n_fft, hop, win

    def forward(self, z_tok, aux_feat):
        """Map token-blended latents (B,D,W) + aux (B,Da,W) -> Z' (B,D,W)."""
        b, _, w = z_tok.shape
        h = self.stem_conv(z_tok)

        n_fft, hop, win = self._resolve_stft(w)
        with torch.autocast(device_type=h.device.type, enabled=False):
            window = torch.hann_window(win, device=h.device, dtype=torch.float32)
            spec = torch.stft(
                h.float().reshape(b * self.stem_channels, w),
                n_fft=n_fft, hop_length=hop, win_length=win, window=window,
                center=True, pad_mode="reflect" if w > 1 else "constant", return_complex=True,
            )
            n_freq, t_prime = spec.shape[-2:]
            spec = spec.reshape(b, self.stem_channels, n_freq, t_prime).transpose(-1, -2)
            tf = torch.cat((spec.real, spec.imag), dim=1)

        # Down path (full -> /2 -> /4 -> /4), FiLM-steered per scale.
        g = self.in_proj(tf)
        d1 = self.film0(self.c0(g), aux_feat)
        d2 = self.film1(self.c1(d1), aux_feat)
        p2 = self.film2(self.c2(d2), aux_feat)
        # Top-down path with concats.
        p1 = self.up2(torch.cat(
            [F.interpolate(p2, size=d1.shape[2:], mode="nearest"), d1], dim=1))
        p0 = self.up1(torch.cat(
            [F.interpolate(p1, size=g.shape[2:], mode="nearest"), g], dim=1))
        # Bottom-up PAN path with concats, fused back to full resolution.
        n1 = self.pan1(torch.cat([self.down_p0(p0), p1], dim=1))
        n0 = self.final(torch.cat(
            [F.interpolate(n1, size=p0.shape[2:], mode="nearest"), p0], dim=1))
        out = self.out_proj(n0)

        with torch.autocast(device_type=h.device.type, enabled=False):
            real, imag = out.float().chunk(2, dim=1)
            spectrum = torch.complex(real, imag).reshape(b * self.stem_channels,
                                                         t_prime, n_freq)
            rec = torch.istft(
                spectrum.transpose(-1, -2).contiguous(), n_fft=n_fft,
                hop_length=hop, win_length=win, window=window, center=True, length=w,
            )
        return self.to_latent(rec.reshape(b, self.stem_channels, w).to(z_tok.dtype))


class LeWMModel(nn.Module):
    """Denoise synthetic corruptions in the shared encoder's latent space."""

    def __init__(self, encoder, aux=None, predictor=None, engine=None,
                 amp=None, score_mode="l1", freeze_encoder=False,
                 backbone=None, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        self.encoder = encoder
        self.backbone_frozen, self.encoder_frozen = freeze_backbone, freeze_encoder
        self.backbone.requires_grad_(not freeze_backbone)
        self.encoder.requires_grad_(not freeze_encoder)
        self.train()
        self.total_stride = getattr(self.backbone, "total_stride", 1) * encoder.total_stride
        self.score_mode = normalize_score_mode(score_mode)
        self.amp = dict(amp or {})
        self.engine = TorchSubAnomalyMaskCollator(**(engine or {}))
        self.anti_collapse = "sigreg"

        auxiliary = dict(aux or {})
        enabled = auxiliary.pop("enabled", auxiliary.pop("enable", True))
        if type(enabled) is not bool:
            raise ValueError("aux enable must be true or false")
        self.aux = TimeAuxiliary(encoder.output_dims, **auxiliary) if enabled else None

        prediction = dict(predictor or {})
        domain = prediction.pop("domain", "frequency")
        classes = {"frequency": FreqPredictor, "time": TimePredictor}
        if domain not in classes:
            raise ValueError(f"invalid predictor domain {domain!r}")
        if prediction.setdefault("time_steering", enabled) and not enabled:
            raise ValueError("predictor time_steering requires the auxiliary head")
        self.predictor = classes[domain](
            in_dim=encoder.output_dims,
            aux_dim=self.aux.feat_dim if self.aux is not None else 0,
            **prediction,
        )
        self.mask_token = nn.Parameter(torch.empty(1, encoder.output_dims, 1))
        nn.init.normal_(self.mask_token, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def score_span(self, window):
        return 0, window

    def action(self, latent, synthetic_mask=None):
        if self.aux is None:
            # During fitting the injected span supplies hard tokens. Scoring
            # uses the observed latent directly when there is no proposal head.
            return {"act": synthetic_mask, "film": None, "act_output": None}
        logits, features = self.aux(latent)
        action = logits.sigmoid().repeat_interleave(self.aux.stride, dim=-1)
        return {"act": action[..., :latent.size(-1)], "film": features, "act_output": logits}

    def prediction(self, latent, action):
        blend = action["act"]
        if blend is not None:
            latent = torch.lerp(latent, self.mask_token.to(latent.dtype),
                                blend.unsqueeze(1).to(latent.dtype))
        return self.predictor(latent, action["film"])

    @staticmethod
    def _pool_mask(mask, stride):
        # A token is positive whenever its stride cell overlaps an injection.
        return F.max_pool1d(mask[:, None].float(), stride, stride,
                            ceil_mode=True).squeeze(1).bool()

    def fit(self, x):
        corrupted = self.engine(x)
        known = self.encoder(self.backbone(corrupted["X_inj"]))
        clean = self.encoder(self.backbone(x))
        token_mask = self._pool_mask(corrupted["input"], self.total_stride)
        action = self.action(known, synthetic_mask=token_mask)
        targets = {"reconstruction": clean}
        if self.aux is not None:
            targets["aux"] = self._pool_mask(token_mask, self.aux.stride)
        return {
            "known_latents": known,
            "unknown_latents": clean,
            "latents": clean,
            "predicted": self.prediction(known, action),
            "action": action,
            "targets": targets,
            "offset": 0,
        }

    def forward(self, x):
        latent = self.encoder(self.backbone(x))
        return {
            "known_latents": latent,
            "predicted": self.prediction(latent, self.action(latent)),
        }

    @torch.no_grad()
    def score(self, x):
        """Score the observed window with the action proposed by its auxiliary head."""
        was_training = self.training
        self.eval()
        try:
            with score_autocast(x, self.amp):
                outputs = self(x)
            return residual_scores(outputs["predicted"], outputs["known_latents"],
                                   self.score_mode, stride=self.total_stride)
        finally:
            self.train(was_training)
