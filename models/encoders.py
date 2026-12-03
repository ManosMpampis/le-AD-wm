import torch.nn as nn

from models.blocks import ResnetConvBlock


class ResNetEncoder(nn.Module):
    """Two-block time-domain encoder, single scale.
    """

    def __init__(self, in_ch: int = 38, out_ch=(32, 64),
                 kernels=(7, 5, 3), residual_kernel: int = 5,
                 norm: str = "batch", act: str = "gelu", dropout: float = 0.1,
                 strides=None):
        super().__init__()
        
        out_ch = [in_ch] + ([out_ch] if isinstance(out_ch, int) else list(out_ch))
        kernels = [kernels] if isinstance(kernels, int) else kernels
        n_blocks = len(out_ch) - 1

        if strides is None:
            strides = [1] * n_blocks
        if isinstance(strides, int):
            strides = [strides] * n_blocks
        elif len(strides) == 1:
            strides = list(strides) * n_blocks
        strides = [int(s) for s in strides]
        residual_kernels = [residual_kernel] * n_blocks if isinstance(residual_kernel, int) else residual_kernel

        assert len(strides) == n_blocks, \
            f"enc_strides {strides} must match num blocks {n_blocks}"
        

        self.blocks = nn.Sequential(
            *[ResnetConvBlock(
                out_ch[i], out_ch[i + 1],
                kernels=kernels, residual_kernel=residual_kernels[i],
                norm=norm, act=act, dropout=dropout, stride=int(strides[i]))
              for i in range(n_blocks)]
        )
        
        self.output_dims = out_ch[-1]
        # Channel ladder (incl. input) for the mirrored recon head.
        self.channel_ladder = out_ch
        self.strides = list(strides)

        total = 1
        for s in self.strides:
            total *= int(s)

        self.kernels = list(kernels)
        self.n_blocks = int(n_blocks)
        self.total_stride = int(total)
        self.level_dims = [int(self.output_dims)]
        self.level_strides = [int(total)]

    def forward(self, x):
        """Encode (B, C, W) -> (B, D, W/S). Requires W % S == 0."""
        return self.blocks(x)
