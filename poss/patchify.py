"""
Spacetime Patchifier — converts VAE latents into transformer token sequences.

From the paper (Section 3.2.4):
  After VAE compression, latent features are further patchified into fixed-size
  spacetime patches that become the input tokens for the DiT. This is analogous
  to how ViT splits images into patches.

Patch n' Pack (PNP) from NaViT:
  - Packs variable-length sequences from different videos into fixed-length
    batches using greedy bin-packing
  - Avoids token dropping to preserve 3D consistency
  - Uses attention masks to isolate packed examples
"""

import torch
import torch.nn as nn
from einops import rearrange


class SpacetimePatchEmbed(nn.Module):
    """Convert a 3D latent volume into a flat sequence of patch embeddings.

    Input:  (B, C, T, H, W) — VAE latent
    Output: (B, N, D) — N patch tokens of dimension D

    Patch sizes are in latent space (post-VAE), so a 2x2x2 patch in latent
    space corresponds to 8x8x8 in pixel space (with 4x VAE compression).
    """

    def __init__(
        self,
        in_channels: int = 4,
        hidden_dim: int = 1024,
        patch_size_t: int = 1,
        patch_size_h: int = 2,
        patch_size_w: int = 2,
    ):
        super().__init__()
        self.patch_size = (patch_size_t, patch_size_h, patch_size_w)
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim

        patch_dim = in_channels * patch_size_t * patch_size_h * patch_size_w
        self.proj = nn.Linear(patch_dim, hidden_dim)

    def num_patches(self, T, H, W):
        pt, ph, pw = self.patch_size
        return (T // pt) * (H // ph) * (W // pw)

    def forward(self, z):
        """z: (B, C, T, H, W) -> (B, N, D)"""
        B, C, T, H, W = z.shape
        pt, ph, pw = self.patch_size

        # Reshape into patches
        z = rearrange(
            z,
            "b c (nt pt) (nh ph) (nw pw) -> b (nt nh nw) (c pt ph pw)",
            pt=pt, ph=ph, pw=pw,
        )
        return self.proj(z)

    def unpatchify(self, tokens, T, H, W):
        """Reverse: (B, N, D) -> (B, C, T, H, W) — used by decoder."""
        pt, ph, pw = self.patch_size
        nt, nh, nw = T // pt, H // ph, W // pw

        # Project back to patch dim
        # (caller should provide the appropriate linear layer)
        tokens = rearrange(
            tokens,
            "b (nt nh nw) (c pt ph pw) -> b c (nt pt) (nh ph) (nw pw)",
            nt=nt, nh=nh, nw=nw, pt=pt, ph=ph, pw=pw,
            c=self.in_channels,
        )
        return tokens


class PatchUnprojector(nn.Module):
    """Projects DiT output tokens back to patch dimensions for VAE decoding."""

    def __init__(self, hidden_dim: int, in_channels: int, patch_size: tuple):
        super().__init__()
        pt, ph, pw = patch_size
        patch_dim = in_channels * pt * ph * pw
        self.proj = nn.Linear(hidden_dim, patch_dim)
        self.patch_size = patch_size
        self.in_channels = in_channels

    def forward(self, tokens, T, H, W):
        """(B, N, D) -> (B, C, T, H, W)"""
        pt, ph, pw = self.patch_size
        nt, nh, nw = T // pt, H // ph, W // pw

        x = self.proj(tokens)
        x = rearrange(
            x,
            "b (nt nh nw) (c pt ph pw) -> b c (nt pt) (nh ph) (nw pw)",
            nt=nt, nh=nh, nw=nw, pt=pt, ph=ph, pw=pw,
            c=self.in_channels,
        )
        return x


# ---------------------------------------------------------------------------
# Positional embeddings
# ---------------------------------------------------------------------------

class SinCos3dPosEmbed(nn.Module):
    """Learnable-free sinusoidal 3D positional embeddings.

    Generates separate sin/cos embeddings for (t, h, w) axes and concatenates.
    Supports arbitrary input sizes at inference by recomputing on the fly.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim

    @staticmethod
    def _sincos_1d(length, dim):
        """Generate sinusoidal embeddings of exact size (length, dim)."""
        half = dim // 2
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        freqs = torch.exp(torch.arange(half, dtype=torch.float32) * -(torch.log(torch.tensor(10000.0)) / max(half, 1)))
        args = pos * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # (length, half*2)
        # Pad if dim is odd
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(length, 1)], dim=-1)
        return emb  # (length, dim)

    def forward(self, nt, nh, nw, device=None):
        """Returns (1, nt*nh*nw, hidden_dim) positional embeddings."""
        # Split hidden_dim evenly across 3 axes, giving remainder to W
        dim_t = self.hidden_dim // 3
        dim_h = self.hidden_dim // 3
        dim_w = self.hidden_dim - dim_t - dim_h

        emb_t = self._sincos_1d(nt, dim_t).to(device)  # (nt, dim_t)
        emb_h = self._sincos_1d(nh, dim_h).to(device)  # (nh, dim_h)
        emb_w = self._sincos_1d(nw, dim_w).to(device)  # (nw, dim_w)

        # Broadcast to (nt, nh, nw, dim_axis) then flatten
        emb_t = emb_t[:, None, None, :].expand(nt, nh, nw, -1)
        emb_h = emb_h[None, :, None, :].expand(nt, nh, nw, -1)
        emb_w = emb_w[None, None, :, :].expand(nt, nh, nw, -1)

        emb = torch.cat([emb_t, emb_h, emb_w], dim=-1)  # (nt, nh, nw, hidden_dim)
        return emb.reshape(1, nt * nh * nw, self.hidden_dim)


# ---------------------------------------------------------------------------
# Patch n' Pack utilities
# ---------------------------------------------------------------------------

def pack_sequences(latents_list, max_seq_len, patch_embed):
    """Greedy bin-packing of variable-length latent sequences.

    Args:
        latents_list: list of (C, T_i, H_i, W_i) tensors (different sizes)
        max_seq_len: fixed sequence length for the packed batch
        patch_embed: SpacetimePatchEmbed to compute token counts

    Returns:
        packed_tokens: (num_seqs, max_seq_len, D)
        attention_mask: (num_seqs, max_seq_len) — 1 for real tokens, 0 for padding
        seq_indices: list of lists mapping packed positions back to original indices
    """
    device = latents_list[0].device

    # Compute token counts for each example
    token_counts = []
    token_seqs = []
    for z in latents_list:
        z_batch = z.unsqueeze(0)  # (1, C, T, H, W)
        tokens = patch_embed(z_batch).squeeze(0)  # (N_i, D)
        token_counts.append(tokens.shape[0])
        token_seqs.append(tokens)

    # Greedy packing
    packed = []
    masks = []
    indices = []
    current_tokens = []
    current_indices = []
    current_len = 0

    for i, (count, tokens) in enumerate(zip(token_counts, token_seqs)):
        if current_len + count > max_seq_len:
            # Finalize current sequence
            if current_tokens:
                padded = torch.zeros(max_seq_len, tokens.shape[-1], device=device)
                cat = torch.cat(current_tokens, dim=0)
                padded[:cat.shape[0]] = cat
                mask = torch.zeros(max_seq_len, device=device)
                mask[:cat.shape[0]] = 1.0
                packed.append(padded)
                masks.append(mask)
                indices.append(current_indices)
            current_tokens = [tokens]
            current_indices = [i]
            current_len = count
        else:
            current_tokens.append(tokens)
            current_indices.append(i)
            current_len += count

    # Finalize last sequence
    if current_tokens:
        D = token_seqs[0].shape[-1]
        padded = torch.zeros(max_seq_len, D, device=device)
        cat = torch.cat(current_tokens, dim=0)
        padded[:cat.shape[0]] = cat
        mask = torch.zeros(max_seq_len, device=device)
        mask[:cat.shape[0]] = 1.0
        packed.append(padded)
        masks.append(mask)
        indices.append(current_indices)

    return (
        torch.stack(packed),
        torch.stack(masks),
        indices,
    )
