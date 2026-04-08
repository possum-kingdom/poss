"""
Diffusion Transformer (DiT) — the core denoising backbone of Poss.

From the paper (Section 3.3.1):
  DiT replaces the convolutional U-Net with a vision transformer for the
  denoising network. Key design choices:

  - Multi-head self-attention + pointwise FFN (standard transformer block)
  - Adaptive Layer Norm (AdaLN) conditioning on diffusion timestep + text
  - Zero-initialization of residual connections for training stability
  - Cross-attention layers for text conditioning (GenTron finding: cross-attn
    outperforms adaLN-Zero for free-form text)
  - Interleaved spatial-temporal attention for video consistency

Architecture: DiT-XL/2 style scaling with video-specific temporal attention.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Timestep embedding
# ---------------------------------------------------------------------------

class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding -> MLP projection."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.freq_dim = freq_dim

    def forward(self, t):
        """t: (B,) float timesteps in [0, 1] -> (B, dim)"""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(emb)


# ---------------------------------------------------------------------------
# Adaptive Layer Norm (AdaLN-Zero)
# ---------------------------------------------------------------------------

class AdaLNZero(nn.Module):
    """Adaptive LayerNorm with zero-initialized modulation.

    From DiT paper: produces (shift, scale, gate) triplet from conditioning
    vector. Gate is zero-initialized so each block starts as identity.
    """

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # 6 outputs: shift1, scale1, gate1, shift2, scale2, gate2
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_dim),
        )
        # Zero-initialize the last linear layer
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        """
        x: (B, N, D) tokens
        c: (B, D) conditioning vector (timestep + text pooled)
        Returns 6 modulation params, each (B, 1, D)
        """
        mods = self.adaLN_modulation(c).unsqueeze(1)  # (B, 1, 6*D)
        return mods.chunk(6, dim=-1)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Standard multi-head self-attention with optional causal mask."""

    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # each (B, N, H, Dh)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]  # (B, H, N, Dh)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        return self.proj(attn)


class CrossAttention(nn.Module):
    """Cross-attention for text conditioning.

    From GenTron (Section 3.3.2): cross-attention is superior to adaLN-Zero
    for free-form text conditioning.
    """

    def __init__(self, dim: int, context_dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context, mask=None):
        """
        x: (B, N, D) — visual tokens
        context: (B, M, context_dim) — text encoder output
        """
        B, N, D = x.shape
        M = context.shape[1]

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)
        k, v = [t.transpose(1, 2) for t in (k, v)]

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        return self.proj(attn)


# ---------------------------------------------------------------------------
# Feed-forward
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """Pointwise FFN with GELU and optional expansion ratio."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = dim * mult
        self.net = nn.Sequential(
            nn.Linear(dim, inner),
            nn.GELU(),
            nn.Linear(inner, dim),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# DiT Block
# ---------------------------------------------------------------------------

class DiTBlock(nn.Module):
    """Single DiT transformer block with AdaLN-Zero conditioning.

    Architecture per block:
      1. AdaLN -> Self-Attention -> Gate -> Residual
      2. Cross-Attention on text context -> Residual
      3. AdaLN -> FFN -> Gate -> Residual
    """

    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int,
        num_heads: int = 16,
        context_dim: int = 768,
        ffn_mult: int = 4,
    ):
        super().__init__()
        # Self-attention with AdaLN
        self.adaln = AdaLNZero(hidden_dim, cond_dim)
        self.attn = MultiHeadAttention(hidden_dim, num_heads)

        # Cross-attention for text
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = CrossAttention(hidden_dim, context_dim, num_heads)

        # FFN (uses same AdaLN outputs for shift2/scale2/gate2)
        self.ffn = FeedForward(hidden_dim, ffn_mult)

    def forward(self, x, c, context=None, mask=None):
        """
        x: (B, N, D) — patch tokens
        c: (B, D) — conditioning (timestep + pooled text)
        context: (B, M, context_dim) — text encoder sequence output
        mask: optional attention mask
        """
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(x, c)

        # --- Self-attention ---
        norm_x = self.adaln.norm(x)
        norm_x = norm_x * (1 + scale1) + shift1
        x = x + gate1 * self.attn(norm_x, mask=mask)

        # --- Cross-attention (text conditioning) ---
        if context is not None:
            x = x + self.cross_attn(self.cross_norm(x), context)

        # --- FFN ---
        norm_x = self.adaln.norm(x)
        norm_x = norm_x * (1 + scale2) + shift2
        x = x + gate2 * self.ffn(norm_x)

        return x


# ---------------------------------------------------------------------------
# Temporal Attention Block
# ---------------------------------------------------------------------------

class TemporalAttentionBlock(nn.Module):
    """Attention across the temporal dimension only.

    From VideoLDM / Imagen Video (Section 3.3.1): interleave spatial and
    temporal attention for efficient video modeling. Spatial layers stay
    frozen (pretrained on images), temporal layers are trained on video.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn = MultiHeadAttention(hidden_dim, num_heads)

    def forward(self, x, nt, nh, nw):
        """
        x: (B, N, D) where N = nt * nh * nw
        Reshapes to attend only across time for each spatial position.
        """
        B, N, D = x.shape
        # (B, nt, nh*nw, D) -> treat each spatial pos independently
        x_r = rearrange(x, "b (nt s) d -> (b s) nt d", nt=nt, s=nh * nw)
        x_r = x_r + self.attn(self.norm(x_r))
        return rearrange(x_r, "(b s) nt d -> b (nt s) d", b=B, s=nh * nw)


# ---------------------------------------------------------------------------
# Full DiT model
# ---------------------------------------------------------------------------

class DiffusionTransformer(nn.Module):
    """Poss Diffusion Transformer.

    Processes noisy spacetime patch tokens and denoises them, conditioned
    on timestep embedding and text encoder outputs.

    Args:
        hidden_dim: transformer hidden dimension (D)
        depth: number of DiT blocks
        num_heads: attention heads
        context_dim: text encoder output dimension
        patch_in_channels: VAE latent channels
        patch_size: (pt, ph, pw) patch dimensions in latent space
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        context_dim: int = 768,
        patch_in_channels: int = 4,
        patch_size: tuple = (1, 2, 2),
        ffn_mult: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.patch_in_channels = patch_in_channels

        # Patch embedding (latent -> tokens)
        from .patchify import SpacetimePatchEmbed, PatchUnprojector, SinCos3dPosEmbed
        self.patch_embed = SpacetimePatchEmbed(
            in_channels=patch_in_channels,
            hidden_dim=hidden_dim,
            patch_size_t=patch_size[0],
            patch_size_h=patch_size[1],
            patch_size_w=patch_size[2],
        )

        # Positional embedding
        self.pos_embed = SinCos3dPosEmbed(hidden_dim)

        # Timestep conditioning
        self.time_embed = TimestepEmbedding(hidden_dim)

        # Pooled text conditioning projection
        self.text_pool_proj = nn.Linear(context_dim, hidden_dim)

        # Transformer blocks with interleaved temporal attention
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(
                DiTBlock(hidden_dim, hidden_dim, num_heads, context_dim, ffn_mult)
            )
            # Add temporal attention every 2 blocks
            if (i + 1) % 2 == 0:
                self.blocks.append(TemporalAttentionBlock(hidden_dim, num_heads))

        # Output projection
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.unpatchify = PatchUnprojector(hidden_dim, patch_in_channels, patch_size)

    def forward(self, z_noisy, t, context, context_pooled, latent_shape):
        """
        Args:
            z_noisy: (B, C, T, H, W) — noisy latent from diffusion process
            t: (B,) — diffusion timestep in [0, 1]
            context: (B, M, context_dim) — text encoder sequence output
            context_pooled: (B, context_dim) — pooled text representation
            latent_shape: (T, H, W) — original latent dimensions (for unpatchify)

        Returns:
            v_pred: (B, C, T, H, W) — predicted velocity (v-parameterization)
        """
        T_lat, H_lat, W_lat = latent_shape
        pt, ph, pw = self.patch_size
        nt, nh, nw = T_lat // pt, H_lat // ph, W_lat // pw

        # Patchify noisy latent -> tokens
        x = self.patch_embed(z_noisy)  # (B, N, D)

        # Add positional embeddings
        pos = self.pos_embed(nt, nh, nw, device=x.device)
        x = x + pos

        # Conditioning vector: timestep + pooled text
        c = self.time_embed(t) + self.text_pool_proj(context_pooled)

        # Run through transformer blocks
        for block in self.blocks:
            if isinstance(block, TemporalAttentionBlock):
                x = block(x, nt, nh, nw)
            else:
                x = block(x, c, context)

        # Final norm + unpatchify
        x = self.norm_out(x)
        v_pred = self.unpatchify(x, T_lat, H_lat, W_lat)

        return v_pred
