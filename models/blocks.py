import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_weights(module):
    """Initialize weights and biases for all supported layer types."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        # Kaiming (He) initialization for convolutional layers
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        # Kaiming initialization for linear layers
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.GroupNorm, nn.LayerNorm)):
        # Batch norm initialization
        nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def make_act(kind: str) -> nn.Module:
    """Build an activation layer by config name."""
    kind = str(kind).lower()
    if kind in ("none", "no", "identity"):
        return nn.Identity()
    if kind == "relu":
        return nn.ReLU()
    if kind == "gelu":
        return nn.GELU()
    else:
        raise ValueError(f"No activation layer with name {kind} has been configured")

def make_norm(kind: str, channels: int, dimensions: int = 1) -> nn.Module:
    """Build a normalization layer for the convolution rank."""
    kind = str(kind).lower()
    if kind in ("none", "no", "identity"):
        return nn.Identity()
    if kind == "layer":
        return nn.GroupNorm(1, channels)
    if kind == "instance":
        norm = nn.InstanceNorm1d if dimensions == 1 else nn.InstanceNorm2d
        return norm(channels, affine=True)
    norm = nn.BatchNorm1d if dimensions == 1 else nn.BatchNorm2d
    return norm(channels)


def _same_padding(length, kernel, stride, dilation):
    output = (length + stride - 1) // stride
    return max(0, (output - 1) * stride + dilation * (kernel - 1) + 1 - length)


class Conv1dSamePadding(nn.Conv1d):
    """Pad so the output length is ceil(input length / stride)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_weights(self)
        
    def forward(self, x):
        pad = _same_padding(x.size(-1), self.kernel_size[0],
                            self.stride[0], self.dilation[0])
        return self._conv_forward(F.pad(x, (pad // 2, pad - pad // 2)),
                                  self.weight, self.bias)


class Conv2dSamePadding(nn.Conv2d):
    """Pad the frame and frequency axes independently."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_weights(self)
        
    def forward(self, x):
        height, width = (
            _same_padding(*axis)
            for axis in zip(x.shape[-2:], self.kernel_size, self.stride, self.dilation)
        )
        padded = F.pad(x, (width // 2, width - width // 2,
                           height // 2, height - height // 2))
        return self._conv_forward(padded, self.weight, self.bias)


class CausalConv1dSamePadding(nn.Conv1d):
    """Use a past-only receptive field while preserving ceil-stride length."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_weights(self)

    def forward(self, x):
        pad = self.dilation[0] * (self.kernel_size[0] - 1)
        return self._conv_forward(F.pad(x, (pad, 0)), self.weight, self.bias)


class ConvBlock1d(nn.Module):
    """One Conv1d + norm + act + dropout with true striding.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5,
                 stride: int = 1, dilation: int = 1,
                 act: str = "gelu", norm: str = "batch", dropout: float = 0.0, causal: bool = False):
        super().__init__()
        if causal:
            self.conv = CausalConv1dSamePadding(in_channels=in_ch,
                                                  out_channels=out_ch,
                                                  kernel_size=kernel,
                                                  stride=stride,
                                                  dilation=dilation)
        else:
            self.conv = Conv1dSamePadding(in_channels=in_ch,
                                      out_channels=out_ch,
                                      kernel_size=kernel,
                                      stride=stride,
                                      dilation=dilation)
        self.norm = make_norm(norm, out_ch)
        self.act = make_act(act)
        self.drop = nn.Dropout(dropout) if dropout>0.0 else nn.Identity()
        _init_weights(self.conv)
        _init_weights(self.norm)

    def forward(self, x):
        """Apply convolution, normalization, activation, dropout."""
        return self.drop(self.act(self.norm(self.conv(x))))


class ConvBlock2d(nn.Module):
    """One Conv2d + norm + act + dropout with true striding.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5,
                 stride: int = 1, dilation: int = 1,
                 act: str = "gelu", norm: str = "batch", dropout: float = 0.0, causal: bool = False):
        super().__init__()
        self.conv = Conv2dSamePadding(in_channels=in_ch,
                                      out_channels=out_ch,
                                      kernel_size=kernel,
                                      stride=stride,
                                      dilation=dilation)
        self.norm = make_norm(norm, out_ch, dimensions=2)
        self.act = make_act(act)
        self.drop = nn.Dropout(dropout) if dropout>0.0 else nn.Identity()
        _init_weights(self.conv)
        _init_weights(self.norm)

    def forward(self, x):
        """Apply convolution, normalization, activation, dropout."""
        return self.drop(self.act(self.norm(self.conv(x))))


def layer_options(values, count, name):
    """Broadcast one setting or validate one positive integer per layer."""
    options = [values] if type(values) is int else list(values)
    if len(options) == 1:
        options *= count
    if len(options) != count or any(type(v) is not int or v < 1 for v in options):
        raise ValueError(f"{name} needs one positive integer per layer")
    return options


class StackedConvBlock(nn.Module):
    """A convolution stack with one channel count per layer."""

    def __init__(self, in_ch, out_ch, kernels=5, strides=1, dilation=1,
                 act="gelu", norm="batch", dropout=0.1, causal=False):
        super().__init__()
        channels = [out_ch] if type(out_ch) is int else list(out_ch)
        if not channels or any(type(c) is not int or c < 1 for c in channels):
            raise ValueError("channels must contain positive integers")
        kernels = layer_options(kernels, len(channels), "kernels")
        self.strides = layer_options(strides, len(channels), "strides")
        dilations = layer_options(dilation, len(channels), "dilation")
        self.out_channels = channels[-1]
        self.layers = nn.Sequential(*[
            ConvBlock1d(in_dim, out_dim, kernel, stride, rate,
                        act, norm, dropout, causal)
            for in_dim, out_dim, kernel, stride, rate in
            zip([in_ch] + channels, channels, kernels, self.strides, dilations)
        ])

    def forward(self, x):
        return self.layers(x)


class ResnetConvBlock(nn.Module):
    """Convolutional residual block with the same stride on both branches."""

    def __init__(self, in_ch, out_ch, kernels=(7, 5, 3), stride=1,
                 residual_kernel=5, act="gelu", norm="batch", dropout=0.1,
                 causal=False):
        super().__init__()
        if not kernels:
            raise ValueError("encoder blocks need at least one kernel")
        strides = [stride] + [1] * (len(kernels) - 1)
        layers = []
        if len(kernels) > 1:
            layers.append(StackedConvBlock(in_ch, [out_ch] * (len(kernels) - 1),
                                           kernels[:-1], strides[:-1], act=act,
                                           norm=norm, dropout=dropout, causal=causal))
        layers.append(ConvBlock1d(out_ch if len(kernels) > 1 else in_ch, out_ch,
                                  kernels[-1], strides[-1], act="none",
                                  norm=norm, dropout=dropout, causal=causal))
        self.main = nn.Sequential(*layers)
        self.residual = ConvBlock1d(in_ch, out_ch, residual_kernel, stride,
                                    act="none", norm=norm, dropout=dropout, causal=causal)
        self.act = make_act(act)

    def forward(self, x):
        return self.act(self.main(x) + self.residual(x))


class CrossAttention(nn.Module):
    """Scaled cross attention and reconstruction, without a Query residual bypass."""

    def __init__(self, num_heads=1,
                 dropout=0.1, position_encoding="none",
                 position_on="all", position_scale=1.0):
        super().__init__()
        if type(num_heads) is not int or num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if not 0 <= dropout < 1:
            raise ValueError("attention dropout must be in [0, 1)")
        if position_encoding not in ("none", "sinusoidal"):
            raise ValueError("position_encoding must be none or sinusoidal")
        position_on = "qk" if position_on == "both" else position_on
        if position_on not in ("query", "key", "value", "qk", "qv", "kv", "all"):
            raise ValueError("position_on must be query, key, value, qk, qv, kv, or all")
        if (isinstance(position_scale, bool) or not isinstance(position_scale, (int, float))
                or not math.isfinite(position_scale) or position_scale < 0):
            raise ValueError("position_scale must be finite and nonnegative")
        self.num_heads = num_heads
        self.dropout = dropout
        self.position_encoding = position_encoding
        self.position_on = position_on
        self.position_scale = float(position_scale)

        positional_inputs = {
            "query": {"query"}, "key": {"key"}, "value": {"value"},
            "qk": {"query", "key"}, "qv": {"query", "value"},
            "kv": {"key", "value"}, "all": {"query", "key", "value"},
        }
        self.positional_inputs = (
            positional_inputs[position_on] if position_encoding == "sinusoidal" else set()
        )

    def _with_position(self, z):
        """Add fixed sinusoids in feature-token units, supporting any length/width."""
        channels, length = z.shape[1:]
        positions = torch.arange(0, length, device=z.device, dtype=z.dtype)
        frequencies = torch.exp(torch.arange(0, channels, 2, device=z.device,
                                            dtype=z.dtype) * (-math.log(10000.0) / channels))
        angles = frequencies[:, None] * positions[None, :]
        encoding = torch.empty(channels, length, device=z.device, dtype=z.dtype)
        encoding[0::2] = angles.sin()
        encoding[1::2] = angles[:channels // 2].cos()
        return z + self.position_scale * encoding.to(z.dtype).unsqueeze(0)

    def forward(self, query, key, value):
        if (any(t.ndim != 3 for t in (query, key, value)) or
                query.shape[:2] != key.shape[:2] or key.shape != value.shape or
                query.size(1) % self.num_heads):
            raise ValueError("attention requires matching Q/K/V widths divisible by num_heads")

        def heads(name, z):
            if name in self.positional_inputs:
                z = self._with_position(z)
            batch, channels, tokens = z.shape
            return z.reshape(batch, self.num_heads, channels // self.num_heads,
                             tokens).transpose(-1, -2)

        attended = F.scaled_dot_product_attention(
            heads("query", query), heads("key", key), heads("value", value),
            dropout_p=self.dropout if self.training else 0.0,
        )
        batch, _, tokens, _ = attended.shape
        return attended.transpose(-1, -2).reshape(batch, -1, tokens)
