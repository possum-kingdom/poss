"""
Cascade refiners — spatial and temporal super-resolution.

From the paper (Section 3.3.1, Imagen Video):
  Sora likely uses a cascade of diffusion models:
    1. Base model: generates low-res, full-duration video in latent space
    2. Spatial refiners: 4x spatial super-resolution per stage
    3. Temporal refiners: frame interpolation for smooth motion

  The cascade uses:
    - 3D U-Net in spatially-temporally separable fashion
    - v-prediction parameterization
    - Conditioning augmentation (corrupt low-res input to reduce error accumulation)
    - Joint image-video training
    - Classifier-free guidance

These are lightweight diffusion models that run after the base DiT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Spatial Super-Resolution Refiner
# ---------------------------------------------------------------------------

class SpatialRefinerBlock(nn.Module):
    """Residual block for spatial super-resolution with temporal awareness."""

    def __init__(self, ch, t_emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, ch), ch)
        self.conv1 = nn.Conv3d(ch, ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = nn.GroupNorm(min(32, ch), ch)
        self.conv2 = nn.Conv3d(ch, ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))

        # Temporal mixing
        self.temporal_conv = nn.Conv3d(ch, ch, kernel_size=(3, 1, 1), padding=(1, 0, 0))

        # Timestep conditioning
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, ch))

    def forward(self, x, t_emb):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)

        # Add timestep
        t = self.t_proj(t_emb)[:, :, None, None, None]
        h = h + t

        h = F.silu(self.norm2(h))
        h = self.conv2(h)

        # Temporal mixing
        h = h + self.temporal_conv(h)

        return x + h


class SpatialRefiner(nn.Module):
    """Spatial super-resolution diffusion model.

    Takes low-res latent + noise and denoises to 2x or 4x higher resolution.
    Uses conditioning augmentation: adds noise to low-res input.
    """

    def __init__(
        self,
        in_ch: int = 4,
        base_ch: int = 128,
        num_blocks: int = 6,
        scale_factor: int = 2,
        t_emb_dim: int = 256,
    ):
        super().__init__()
        self.scale_factor = scale_factor

        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(256, t_emb_dim),
            nn.SiLU(),
            nn.Linear(t_emb_dim, t_emb_dim),
        )

        # Input: concatenate noisy high-res + upsampled low-res
        self.conv_in = nn.Conv3d(in_ch * 2, base_ch, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            SpatialRefinerBlock(base_ch, t_emb_dim) for _ in range(num_blocks)
        ])

        self.conv_out = nn.Conv3d(base_ch, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, z_noisy_hr, z_lr, t):
        """
        Args:
            z_noisy_hr: (B, C, T, H_hr, W_hr) — noisy high-res target
            z_lr: (B, C, T, H_lr, W_lr) — low-res conditioning input
            t: (B,) — diffusion timestep

        Returns:
            v_pred: (B, C, T, H_hr, W_hr)
        """
        # Upsample low-res to match high-res dimensions
        z_lr_up = F.interpolate(
            z_lr, size=z_noisy_hr.shape[2:], mode="trilinear", align_corners=False
        )

        # Timestep embedding
        half = 128
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, device=t.device) / half)
        t_emb = torch.cat([
            (t[:, None] * freqs[None]).cos(),
            (t[:, None] * freqs[None]).sin(),
        ], dim=-1)
        t_emb = self.time_embed(t_emb)

        # Concat and process
        x = torch.cat([z_noisy_hr, z_lr_up], dim=1)
        x = self.conv_in(x)

        for block in self.blocks:
            x = block(x, t_emb)

        return self.conv_out(x)


# ---------------------------------------------------------------------------
# Temporal Super-Resolution Refiner
# ---------------------------------------------------------------------------

class TemporalRefiner(nn.Module):
    """Temporal frame interpolation diffusion model.

    Takes a video with T frames and generates 2T frames by interpolating
    between existing frames. Uses the same v-prediction + conditioning
    augmentation approach as spatial refiners.
    """

    def __init__(
        self,
        in_ch: int = 4,
        base_ch: int = 128,
        num_blocks: int = 4,
        t_emb_dim: int = 256,
    ):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(256, t_emb_dim),
            nn.SiLU(),
            nn.Linear(t_emb_dim, t_emb_dim),
        )

        # Input: noisy interpolated frames + known keyframes
        self.conv_in = nn.Conv3d(in_ch * 2, base_ch, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            SpatialRefinerBlock(base_ch, t_emb_dim) for _ in range(num_blocks)
        ])

        self.conv_out = nn.Conv3d(base_ch, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, z_noisy_interp, z_keyframes, t):
        """
        Args:
            z_noisy_interp: (B, C, 2T, H, W) — noisy full-framerate latent
            z_keyframes: (B, C, 2T, H, W) — keyframes with zeros at interp positions
            t: (B,)

        Returns:
            v_pred: (B, C, 2T, H, W)
        """
        half = 128
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, device=t.device) / half)
        t_emb = torch.cat([
            (t[:, None] * freqs[None]).cos(),
            (t[:, None] * freqs[None]).sin(),
        ], dim=-1)
        t_emb = self.time_embed(t_emb)

        x = torch.cat([z_noisy_interp, z_keyframes], dim=1)
        x = self.conv_in(x)

        for block in self.blocks:
            x = block(x, t_emb)

        return self.conv_out(x)
