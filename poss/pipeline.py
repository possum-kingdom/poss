"""
Poss pipeline — end-to-end text-to-video generation.

Full generation flow (from paper Section 3.1):
  1. User text prompt
  2. (Optional) GPT prompt extension for detailed descriptions
  3. T5 + CLIP text encoding
  4. Base DiT: denoise Gaussian noise in latent space -> low-res latent video
  5. Spatial refiner cascade: upscale latent spatially
  6. Temporal refiner: interpolate frames for smooth motion
  7. VAE decode: latent -> pixel space
  8. Output video
"""

import torch
import torch.nn as nn
from typing import Optional

from .vae import SpacetimeVAE
from .dit import DiffusionTransformer
from .conditioning import TextConditioner, NullConditioner
from .diffusion import DDIMSampler, EulerSampler, ForwardDiffusion
from .refiners import SpatialRefiner, TemporalRefiner


class PossConfig:
    """Model configuration with sensible defaults for development.

    Scaling up:
      - hidden_dim: 1024 -> 2048+ for production
      - depth: 24 -> 40+ for production
      - base_ch (VAE): 128 -> 256+ for better reconstruction
      - T5 model: t5-base -> t5-xxl for better text understanding
    """

    # VAE
    vae_base_ch: int = 128
    vae_ch_mult: tuple = (1, 2, 4)
    vae_num_res_blocks: int = 2
    z_ch: int = 4

    # DiT
    hidden_dim: int = 1024
    depth: int = 24
    num_heads: int = 16
    patch_size: tuple = (1, 2, 2)
    ffn_mult: int = 4

    # Text conditioning
    t5_model: str = "google/t5-v1_1-base"
    clip_model: str = "openai/clip-vit-base-patch32"
    max_text_len: int = 256

    # Diffusion
    schedule: str = "cosine"
    num_sampling_steps: int = 50
    guidance_scale: float = 7.5
    cfg_dropout: float = 0.1  # fraction of training steps with null conditioning

    # Refiners
    spatial_refiner_scale: int = 2
    spatial_refiner_blocks: int = 6
    temporal_refiner_blocks: int = 4

    # Generation defaults
    default_frames: int = 16
    default_height: int = 256
    default_width: int = 256
    fps: int = 24


class PossPipeline(nn.Module):
    """Full Poss text-to-video pipeline.

    Orchestrates VAE, DiT, text encoders, and refiners for end-to-end
    video generation from text prompts.
    """

    def __init__(self, config: Optional[PossConfig] = None):
        super().__init__()
        if config is None:
            config = PossConfig()
        self.config = config

        # 1. Spacetime VAE
        self.vae = SpacetimeVAE(
            base_ch=config.vae_base_ch,
            ch_mult=config.vae_ch_mult,
            num_res_blocks=config.vae_num_res_blocks,
            z_ch=config.z_ch,
        )

        # 2. Text conditioner
        self.text_conditioner = TextConditioner(
            t5_model=config.t5_model,
            clip_model=config.clip_model,
            hidden_dim=config.hidden_dim,
            max_length=config.max_text_len,
        )

        # 3. Null conditioner for CFG
        self.null_conditioner = NullConditioner(
            hidden_dim=config.hidden_dim,
            seq_len=config.max_text_len,
        )

        # 4. Base diffusion transformer
        self.dit = DiffusionTransformer(
            hidden_dim=config.hidden_dim,
            depth=config.depth,
            num_heads=config.num_heads,
            context_dim=config.hidden_dim,
            patch_in_channels=config.z_ch,
            patch_size=config.patch_size,
            ffn_mult=config.ffn_mult,
        )

        # 5. Forward diffusion process (for training)
        self.forward_diffusion = ForwardDiffusion(schedule=config.schedule)

        # 6. Refiners
        self.spatial_refiner = SpatialRefiner(
            in_ch=config.z_ch,
            scale_factor=config.spatial_refiner_scale,
            num_blocks=config.spatial_refiner_blocks,
        )
        self.temporal_refiner = TemporalRefiner(
            in_ch=config.z_ch,
            num_blocks=config.temporal_refiner_blocks,
        )

    @property
    def device(self):
        return next(self.dit.parameters()).device

    # ------------------------------------------------------------------
    # Training forward pass
    # ------------------------------------------------------------------

    def training_step(self, video, text_list):
        """Compute training loss for one batch.

        Args:
            video: (B, 3, T, H, W) — raw video in [-1, 1]
            text_list: list of B prompt strings

        Returns:
            dict with 'loss', 'vae_recon_loss', 'vae_kl_loss', 'dit_loss'
        """
        # --- VAE encode ---
        recon, mean, logvar, z = self.vae(video)

        vae_recon_loss = nn.functional.mse_loss(recon, video)
        vae_kl_loss = self.vae.kl_loss(mean, logvar)

        # --- Text conditioning ---
        # CFG dropout: randomly replace with null conditioning
        B = z.shape[0]
        cfg_mask = torch.rand(B) < self.config.cfg_dropout

        context, context_pooled = self.text_conditioner(text_list)
        null_ctx, null_ctx_pooled = self.null_conditioner(B, z.device)

        # Apply CFG dropout
        if cfg_mask.any():
            context[cfg_mask] = null_ctx[cfg_mask]
            context_pooled[cfg_mask] = null_ctx_pooled[cfg_mask]

        # --- Forward diffusion ---
        t = torch.rand(B, device=z.device)
        z_noisy, noise, v_target = self.forward_diffusion(z.detach(), t)

        # --- DiT prediction ---
        latent_shape = z.shape[2:]  # (T', H', W')
        v_pred = self.dit(z_noisy, t, context, context_pooled, latent_shape)

        dit_loss = nn.functional.mse_loss(v_pred, v_target)

        return {
            "loss": dit_loss + 0.01 * vae_recon_loss + 0.001 * vae_kl_loss,
            "dit_loss": dit_loss.item(),
            "vae_recon_loss": vae_recon_loss.item(),
            "vae_kl_loss": vae_kl_loss.item(),
        }

    # ------------------------------------------------------------------
    # Generation (inference)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_steps: int = 50,
        guidance_scale: float = 7.5,
        sampler: str = "ddim",
        use_refiner: bool = False,
    ):
        """Generate a video from a text prompt.

        Args:
            prompt: text description of the video
            num_frames: number of output frames
            height: output video height (pixels)
            width: output video width (pixels)
            num_steps: number of denoising steps
            guidance_scale: classifier-free guidance scale
            sampler: "ddim" or "euler"
            use_refiner: whether to apply spatial/temporal refiners

        Returns:
            video: (1, 3, T, H, W) tensor in [-1, 1]
        """
        cfg = self.config
        T = num_frames or cfg.default_frames
        H = height or cfg.default_height
        W = width or cfg.default_width

        # Latent dimensions (4x compression from VAE)
        T_lat = T // 4
        H_lat = H // 4
        W_lat = W // 4

        # Ensure latent dims are compatible with patch size
        pt, ph, pw = cfg.patch_size
        T_lat = max(T_lat, pt)
        H_lat = (H_lat // ph) * ph
        W_lat = (W_lat // pw) * pw

        # Text encode
        context, context_pooled = self.text_conditioner([prompt])
        null_ctx, null_ctx_pooled = self.null_conditioner(1, self.device)

        # Build sampler
        if sampler == "euler":
            samp = EulerSampler(self.dit, cfg.schedule, num_steps, guidance_scale)
        else:
            samp = DDIMSampler(self.dit, cfg.schedule, num_steps, guidance_scale)

        # Sample base latent
        latent_shape = (T_lat, H_lat, W_lat)
        z_shape = (1, cfg.z_ch, T_lat, H_lat, W_lat)

        z = samp.sample(
            z_shape,
            context, context_pooled,
            null_ctx, null_ctx_pooled,
            latent_shape=latent_shape,
            device=self.device,
        )

        # Optional: spatial refiner
        if use_refiner:
            z = self._apply_spatial_refiner(z, num_steps=20)
            z = self._apply_temporal_refiner(z, num_steps=20)

        # Decode to pixels
        video = self.vae.decode(z)
        return video.clamp(-1, 1)

    def _apply_spatial_refiner(self, z_lr, num_steps=20):
        """Run spatial super-resolution refiner."""
        B, C, T, H, W = z_lr.shape
        scale = self.config.spatial_refiner_scale
        z_hr = torch.randn(B, C, T, H * scale, W * scale, device=z_lr.device)

        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=z_lr.device)
        for i in range(num_steps):
            t = timesteps[i].expand(B)
            v_pred = self.spatial_refiner(z_hr, z_lr, t)
            # Simple Euler step
            x0_est = z_hr - t[:, None, None, None, None] * v_pred
            t_next = timesteps[i + 1]
            z_hr = (1 - t_next) * x0_est + t_next * torch.randn_like(z_hr)

        return z_hr

    def _apply_temporal_refiner(self, z, num_steps=20):
        """Run temporal frame interpolation refiner."""
        B, C, T, H, W = z.shape

        # Double the frame count
        z_interp = torch.zeros(B, C, T * 2, H, W, device=z.device)
        z_interp[:, :, ::2] = z  # Place keyframes at even positions

        keyframe_mask = torch.zeros(B, C, T * 2, H, W, device=z.device)
        keyframe_mask[:, :, ::2] = z  # Keyframes as conditioning

        z_noisy = torch.randn_like(z_interp)
        z_noisy[:, :, ::2] = z  # Keep keyframes clean

        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=z.device)
        for i in range(num_steps):
            t = timesteps[i].expand(B)
            v_pred = self.temporal_refiner(z_noisy, keyframe_mask, t)
            x0_est = z_noisy - t[:, None, None, None, None] * v_pred
            t_next = timesteps[i + 1]
            z_noisy = (1 - t_next) * x0_est + t_next * torch.randn_like(z_noisy)
            # Re-inject keyframes
            z_noisy[:, :, ::2] = z

        return z_noisy

    # ------------------------------------------------------------------
    # Model info
    # ------------------------------------------------------------------

    def num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
