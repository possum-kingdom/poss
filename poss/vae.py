"""
Spacetime VAE — compresses raw video into a lower-dimensional latent space.

Two compression modes from the Sora paper:
  1. Spatial-patch: per-frame 2D VAE then temporal aggregation
  2. Spatial-temporal: 3D convolutions capturing motion across frames

We implement (2) — a causal 3D VAE that jointly compresses spatial and
temporal dimensions, which the paper identifies as Sora's likely approach.

Compression targets (configurable):
  - Spatial:  4x downsample  (H,W -> H/4, W/4)
  - Temporal: 4x downsample  (T -> T/4)
  - Latent channels: 4 (matching Stable Diffusion convention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class CausalConv3d(nn.Module):
    """3D convolution with causal padding along the temporal axis.

    Ensures frame t only sees frames <= t during encoding, which is important
    for autoregressive-friendly latent representations.
    """

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)

        self.kernel_size = kernel_size
        self.stride = stride

        # Spatial padding: same-padding
        sp = kernel_size[1] // 2
        # Temporal padding: causal (only pad the past)
        tp = kernel_size[0] - 1

        self.temporal_pad = tp
        self.conv = nn.Conv3d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=(0, sp, sp),
            **kwargs,
        )

    def forward(self, x):
        # x: (B, C, T, H, W)
        if self.temporal_pad > 0:
            x = F.pad(x, (0, 0, 0, 0, self.temporal_pad, 0))
        return self.conv(x)


class ResBlock3d(nn.Module):
    """Residual block with 3D group-norm + SiLU + causal conv."""

    def __init__(self, ch, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, ch), ch)
        self.conv1 = CausalConv3d(ch, ch, kernel_size=3)
        self.norm2 = nn.GroupNorm(min(groups, ch), ch)
        self.conv2 = CausalConv3d(ch, ch, kernel_size=3)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class Downsample3d(nn.Module):
    """Strided 3D convolution for spatial-temporal downsampling."""

    def __init__(self, ch, temporal_stride=2, spatial_stride=2):
        super().__init__()
        stride = (temporal_stride, spatial_stride, spatial_stride)
        self.conv = CausalConv3d(ch, ch, kernel_size=3, stride=stride)

    def forward(self, x):
        return self.conv(x)


class Upsample3d(nn.Module):
    """Nearest-neighbor upsample + conv for spatial-temporal upsampling."""

    def __init__(self, ch, temporal_factor=2, spatial_factor=2):
        super().__init__()
        self.temporal_factor = temporal_factor
        self.spatial_factor = spatial_factor
        self.conv = CausalConv3d(ch, ch, kernel_size=3)

    def forward(self, x):
        B, C, T, H, W = x.shape
        x = x.unsqueeze(-1).unsqueeze(-1)  # for interpolation
        x = x.reshape(B, C, T, H, W)
        x = F.interpolate(
            x,
            size=(T * self.temporal_factor, H * self.spatial_factor, W * self.spatial_factor),
            mode="nearest",
        )
        return self.conv(x)


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------

class Encoder3d(nn.Module):
    """Encodes video (B, 3, T, H, W) -> latent (B, z_ch, T', H', W').

    Default config: 2 downsample stages = 4x spatial, 4x temporal compression.
    """

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 128,
        ch_mult: tuple = (1, 2, 4),
        num_res_blocks: int = 2,
        z_ch: int = 4,
    ):
        super().__init__()
        self.conv_in = CausalConv3d(in_ch, base_ch, kernel_size=3)

        blocks = []
        ch = base_ch
        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                blocks.append(ResBlock3d(ch))
                if ch != out_ch:
                    blocks.append(CausalConv3d(ch, out_ch, kernel_size=1))
                    ch = out_ch
            # Downsample after every level except the last
            if i < len(ch_mult) - 1:
                blocks.append(Downsample3d(ch))

        self.blocks = nn.Sequential(*blocks)

        self.norm_out = nn.GroupNorm(32, ch)
        # Output mean + logvar for reparameterization
        self.conv_out = CausalConv3d(ch, 2 * z_ch, kernel_size=1)

    def forward(self, x):
        h = self.conv_in(x)
        h = self.blocks(h)
        h = F.silu(self.norm_out(h))
        h = self.conv_out(h)
        mean, logvar = h.chunk(2, dim=1)
        return mean, logvar


class Decoder3d(nn.Module):
    """Decodes latent (B, z_ch, T', H', W') -> video (B, 3, T, H, W)."""

    def __init__(
        self,
        out_ch: int = 3,
        base_ch: int = 128,
        ch_mult: tuple = (4, 2, 1),
        num_res_blocks: int = 2,
        z_ch: int = 4,
    ):
        super().__init__()
        init_ch = base_ch * ch_mult[0]
        self.conv_in = CausalConv3d(z_ch, init_ch, kernel_size=3)

        blocks = []
        ch = init_ch
        for i, mult in enumerate(ch_mult):
            out = base_ch * mult
            for _ in range(num_res_blocks):
                blocks.append(ResBlock3d(ch))
                if ch != out:
                    blocks.append(CausalConv3d(ch, out, kernel_size=1))
                    ch = out
            # Upsample after every level except the last
            if i < len(ch_mult) - 1:
                blocks.append(Upsample3d(ch))

        self.blocks = nn.Sequential(*blocks)

        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = CausalConv3d(ch, out_ch, kernel_size=3)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.blocks(h)
        h = F.silu(self.norm_out(h))
        return self.conv_out(h)


# ---------------------------------------------------------------------------
# Full VAE
# ---------------------------------------------------------------------------

class SpacetimeVAE(nn.Module):
    """Causal 3D VAE for video compression.

    Input:  (B, 3, T, H, W)  — raw pixel video, values in [-1, 1]
    Output: (B, z_ch, T/4, H/4, W/4) — latent representation

    The encoder outputs (mean, logvar) for the reparameterization trick.
    KL loss is computed internally for training convenience.
    """

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 128,
        ch_mult: tuple = (1, 2, 4),
        num_res_blocks: int = 2,
        z_ch: int = 4,
    ):
        super().__init__()
        self.encoder = Encoder3d(in_ch, base_ch, ch_mult, num_res_blocks, z_ch)
        dec_mult = tuple(reversed(ch_mult))
        self.decoder = Decoder3d(in_ch, base_ch, dec_mult, num_res_blocks, z_ch)
        self.z_ch = z_ch

    def encode(self, x):
        mean, logvar = self.encoder(x)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        recon = self.decode(z)
        return recon, mean, logvar, z

    def kl_loss(self, mean, logvar):
        return -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
