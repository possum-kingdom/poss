"""
Diffusion process — noise scheduling, v-prediction, and sampling.

From the paper (Section 3.3.2):
  - v-prediction parameterization: predicts velocity v = alpha_t * eps - sigma_t * x
    "superior performance compared to other variants that predict the original
    latent x or noise eps"
  - Likely cosine noise schedule
  - Progressive distillation for efficient sampling (Imagen Video)
  - Classifier-free guidance for prompt fidelity

This implements rectified flow / flow matching style diffusion which is
a modern improvement over DDPM used in recent video models.
"""

import math
import torch
import torch.nn as nn
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------

def cosine_schedule(t):
    """Cosine noise schedule. Returns (alpha_t, sigma_t) at timestep t in [0, 1].

    alpha_t^2 + sigma_t^2 = 1 (signal-to-noise decomposition)
    t=0 -> clean, t=1 -> pure noise
    """
    angle = t * (math.pi / 2)
    alpha_t = torch.cos(angle)
    sigma_t = torch.sin(angle)
    return alpha_t, sigma_t


def linear_schedule(t):
    """Linear interpolation schedule (flow matching / rectified flow).

    x_t = (1 - t) * x_0 + t * eps
    """
    alpha_t = 1.0 - t
    sigma_t = t
    return alpha_t, sigma_t


# ---------------------------------------------------------------------------
# v-prediction helpers
# ---------------------------------------------------------------------------

def predict_x0_from_v(x_t, v, t, schedule_fn=cosine_schedule):
    """Recover clean sample x_0 from v-prediction.

    v = alpha_t * eps - sigma_t * x_0
    => x_0 = alpha_t * x_t - sigma_t * v
    """
    alpha_t, sigma_t = schedule_fn(t)
    # Broadcast to match spatial dims
    while alpha_t.dim() < x_t.dim():
        alpha_t = alpha_t.unsqueeze(-1)
        sigma_t = sigma_t.unsqueeze(-1)
    return alpha_t * x_t - sigma_t * v


def predict_eps_from_v(x_t, v, t, schedule_fn=cosine_schedule):
    """Recover noise eps from v-prediction.

    v = alpha_t * eps - sigma_t * x_0
    => eps = sigma_t * x_t + alpha_t * v
    """
    alpha_t, sigma_t = schedule_fn(t)
    while alpha_t.dim() < x_t.dim():
        alpha_t = alpha_t.unsqueeze(-1)
        sigma_t = sigma_t.unsqueeze(-1)
    return sigma_t * x_t + alpha_t * v


# ---------------------------------------------------------------------------
# Forward diffusion (noising)
# ---------------------------------------------------------------------------

class ForwardDiffusion(nn.Module):
    """Adds noise to clean latents according to schedule.

    x_t = alpha_t * x_0 + sigma_t * eps
    """

    def __init__(self, schedule: str = "cosine"):
        super().__init__()
        self.schedule_fn = cosine_schedule if schedule == "cosine" else linear_schedule

    def forward(self, x_0, t, noise=None):
        """
        Args:
            x_0: (B, C, T, H, W) — clean latent
            t: (B,) — timesteps in [0, 1]
            noise: optional pre-sampled noise

        Returns:
            x_t: noisy latent
            eps: the noise that was added
            v_target: the v-prediction target
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        alpha_t, sigma_t = self.schedule_fn(t)
        # Broadcast
        while alpha_t.dim() < x_0.dim():
            alpha_t = alpha_t.unsqueeze(-1)
            sigma_t = sigma_t.unsqueeze(-1)

        x_t = alpha_t * x_0 + sigma_t * noise

        # v-prediction target: v = alpha_t * eps - sigma_t * x_0
        v_target = alpha_t * noise - sigma_t * x_0

        return x_t, noise, v_target


# ---------------------------------------------------------------------------
# Sampling (reverse diffusion)
# ---------------------------------------------------------------------------

class DDIMSampler:
    """DDIM-style deterministic sampler adapted for v-prediction.

    Supports classifier-free guidance via the `guidance_scale` parameter.
    """

    def __init__(
        self,
        model,
        schedule: str = "cosine",
        num_steps: int = 50,
        guidance_scale: float = 7.5,
    ):
        self.model = model
        self.schedule_fn = cosine_schedule if schedule == "cosine" else linear_schedule
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale

    @torch.no_grad()
    def sample(
        self,
        shape,
        context,
        context_pooled,
        null_context=None,
        null_context_pooled=None,
        latent_shape=None,
        device="cuda",
    ):
        """Generate samples via iterative denoising.

        Args:
            shape: (B, C, T, H, W) — output shape
            context: (B, M, D) — text conditioning sequence
            context_pooled: (B, D) — pooled text conditioning
            null_context: unconditional context for CFG
            null_context_pooled: unconditional pooled for CFG
            latent_shape: (T, H, W) for unpatchify

        Returns:
            x_0: denoised latent
        """
        B = shape[0]
        x_t = torch.randn(shape, device=device)

        timesteps = torch.linspace(1.0, 0.0, self.num_steps + 1, device=device)

        for i in tqdm(range(self.num_steps), desc="Sampling"):
            t_now = timesteps[i].expand(B)
            t_next = timesteps[i + 1].expand(B)

            # Conditional prediction
            v_cond = self.model(x_t, t_now, context, context_pooled, latent_shape)

            # Classifier-free guidance
            if null_context is not None and self.guidance_scale > 1.0:
                v_uncond = self.model(
                    x_t, t_now, null_context, null_context_pooled, latent_shape
                )
                v_pred = v_uncond + self.guidance_scale * (v_cond - v_uncond)
            else:
                v_pred = v_cond

            # Recover x_0 estimate
            x_0_pred = predict_x0_from_v(x_t, v_pred, t_now, self.schedule_fn)
            eps_pred = predict_eps_from_v(x_t, v_pred, t_now, self.schedule_fn)

            # Step to t_next
            alpha_next, sigma_next = self.schedule_fn(t_next)
            while alpha_next.dim() < x_t.dim():
                alpha_next = alpha_next.unsqueeze(-1)
                sigma_next = sigma_next.unsqueeze(-1)

            x_t = alpha_next * x_0_pred + sigma_next * eps_pred

        return x_t


class EulerSampler:
    """Euler ODE sampler for flow-matching / rectified flow.

    Simpler and often faster than DDIM for flow-based formulations.
    """

    def __init__(
        self,
        model,
        schedule: str = "linear",
        num_steps: int = 50,
        guidance_scale: float = 7.5,
    ):
        self.model = model
        self.schedule_fn = linear_schedule if schedule == "linear" else cosine_schedule
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale

    @torch.no_grad()
    def sample(
        self,
        shape,
        context,
        context_pooled,
        null_context=None,
        null_context_pooled=None,
        latent_shape=None,
        device="cuda",
    ):
        B = shape[0]
        x_t = torch.randn(shape, device=device)

        timesteps = torch.linspace(1.0, 0.0, self.num_steps + 1, device=device)

        for i in tqdm(range(self.num_steps), desc="Sampling"):
            t_now = timesteps[i].expand(B)
            dt = timesteps[i + 1] - timesteps[i]  # negative step

            v_cond = self.model(x_t, t_now, context, context_pooled, latent_shape)

            if null_context is not None and self.guidance_scale > 1.0:
                v_uncond = self.model(
                    x_t, t_now, null_context, null_context_pooled, latent_shape
                )
                v_pred = v_uncond + self.guidance_scale * (v_cond - v_uncond)
            else:
                v_pred = v_cond

            # Euler step: x_{t+dt} = x_t + v * dt
            # Here v is the velocity field, dt is negative (going from noise to clean)
            x_0_pred = predict_x0_from_v(x_t, v_pred, t_now, self.schedule_fn)
            eps_pred = predict_eps_from_v(x_t, v_pred, t_now, self.schedule_fn)

            t_next = timesteps[i + 1].expand(B)
            alpha_next, sigma_next = self.schedule_fn(t_next)
            while alpha_next.dim() < x_t.dim():
                alpha_next = alpha_next.unsqueeze(-1)
                sigma_next = sigma_next.unsqueeze(-1)

            x_t = alpha_next * x_0_pred + sigma_next * eps_pred

        return x_t
