"""
Training script for Poss video diffusion transformer.

Training stages (from the paper):
  Stage 1: Train VAE on video data (reconstruction + KL loss)
  Stage 2: Train DiT on latents with frozen VAE + text encoders
  Stage 3: (Optional) Train refiners on high-res data

Usage:
  python -m poss.train --config config.yaml
  accelerate launch -m poss.train --config config.yaml  # multi-GPU
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from tqdm import tqdm

from .pipeline import PossPipeline, PossConfig


# ---------------------------------------------------------------------------
# Video dataset
# ---------------------------------------------------------------------------

class VideoDataset(Dataset):
    """Simple video dataset that loads pre-processed video tensors + captions.

    Expected directory structure:
      data_dir/
        video_000.pt  — tensor of shape (3, T, H, W) in [-1, 1]
        video_001.pt
        ...
        captions.txt  — one caption per line, matching video ordering
    """

    def __init__(self, data_dir: str, num_frames: int = 16, resolution: int = 256):
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.resolution = resolution

        # Find video files
        self.video_files = sorted(self.data_dir.glob("video_*.pt"))

        # Load captions
        caption_file = self.data_dir / "captions.txt"
        if caption_file.exists():
            self.captions = caption_file.read_text().strip().split("\n")
        else:
            self.captions = [""] * len(self.video_files)

    def __len__(self):
        return len(self.video_files)

    def __getitem__(self, idx):
        video = torch.load(self.video_files[idx], weights_only=True)

        # Crop/pad to target frames
        T = video.shape[1]
        if T > self.num_frames:
            start = torch.randint(0, T - self.num_frames, (1,)).item()
            video = video[:, start : start + self.num_frames]
        elif T < self.num_frames:
            pad = torch.zeros(3, self.num_frames - T, video.shape[2], video.shape[3])
            video = torch.cat([video, pad], dim=1)

        # Resize if needed
        if video.shape[2] != self.resolution or video.shape[3] != self.resolution:
            video = nn.functional.interpolate(
                video.unsqueeze(0),
                size=(self.num_frames, self.resolution, self.resolution),
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)

        caption = self.captions[idx] if idx < len(self.captions) else ""
        return video, caption


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_vae(pipeline, dataloader, epochs, lr, device, save_dir):
    """Stage 1: Train the VAE for video reconstruction."""
    print("=== Stage 1: Training VAE ===")
    optimizer = torch.optim.AdamW(pipeline.vae.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(epochs):
        pipeline.vae.train()
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"VAE Epoch {epoch+1}/{epochs}")

        for batch_idx, (video, _) in enumerate(pbar):
            video = video.to(device)

            recon, mean, logvar, z = pipeline.vae(video)
            recon_loss = nn.functional.mse_loss(recon, video)
            kl_loss = pipeline.vae.kl_loss(mean, logvar)
            loss = recon_loss + 0.001 * kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipeline.vae.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item(), recon=recon_loss.item(), kl=kl_loss.item())

        avg_loss = total_loss / max(len(dataloader), 1)
        print(f"  VAE Epoch {epoch+1} avg loss: {avg_loss:.4f}")

        # Save checkpoint
        torch.save(pipeline.vae.state_dict(), save_dir / f"vae_epoch_{epoch+1}.pt")


def train_dit(pipeline, dataloader, epochs, lr, device, save_dir):
    """Stage 2: Train the DiT with frozen VAE and text encoders."""
    print("=== Stage 2: Training DiT ===")

    # Freeze VAE
    pipeline.vae.eval()
    for p in pipeline.vae.parameters():
        p.requires_grad = False

    # Only train DiT + projection layers
    trainable_params = list(pipeline.dit.parameters())
    trainable_params += list(pipeline.text_conditioner.t5_proj.parameters())
    trainable_params += list(pipeline.text_conditioner.clip_proj.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    for epoch in range(epochs):
        pipeline.dit.train()
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"DiT Epoch {epoch+1}/{epochs}")

        for batch_idx, (video, captions) in enumerate(pbar):
            video = video.to(device)

            losses = pipeline.training_step(video, list(captions))
            loss = losses["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            total_loss += losses["dit_loss"]
            pbar.set_postfix(
                dit=losses["dit_loss"],
                vae_r=losses["vae_recon_loss"],
            )

        avg_loss = total_loss / max(len(dataloader), 1)
        print(f"  DiT Epoch {epoch+1} avg loss: {avg_loss:.4f}")

        torch.save(pipeline.dit.state_dict(), save_dir / f"dit_epoch_{epoch+1}.pt")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Poss video model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training data")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Save directory")
    parser.add_argument("--stage", type=str, choices=["vae", "dit", "both"], default="both")
    parser.add_argument("--epochs_vae", type=int, default=50)
    parser.add_argument("--epochs_dit", type=int, default=100)
    parser.add_argument("--lr_vae", type=float, default=1e-4)
    parser.add_argument("--lr_dit", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")

    # Model size presets
    parser.add_argument(
        "--model_size", type=str, default="base",
        choices=["tiny", "base", "large", "xl"],
        help="Model size preset"
    )
    args = parser.parse_args()

    # Model size configs
    size_configs = {
        "tiny": {"hidden_dim": 256, "depth": 8, "num_heads": 4, "vae_base_ch": 64},
        "base": {"hidden_dim": 1024, "depth": 24, "num_heads": 16, "vae_base_ch": 128},
        "large": {"hidden_dim": 1536, "depth": 32, "num_heads": 24, "vae_base_ch": 192},
        "xl": {"hidden_dim": 2048, "depth": 40, "num_heads": 32, "vae_base_ch": 256},
    }

    config = PossConfig()
    for k, v in size_configs[args.model_size].items():
        setattr(config, k, v)

    config.default_frames = args.num_frames
    config.default_height = args.resolution
    config.default_width = args.resolution

    # Build pipeline
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pipeline = PossPipeline(config).to(device)

    params = pipeline.num_params()
    print(f"Poss model: {params['total']:,} total params, {params['trainable']:,} trainable")

    # Dataset
    dataset = VideoDataset(args.data_dir, args.num_frames, args.resolution)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Dataset: {len(dataset)} videos")

    # Save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Train
    if args.stage in ("vae", "both"):
        train_vae(pipeline, dataloader, args.epochs_vae, args.lr_vae, device, save_dir)

    if args.stage in ("dit", "both"):
        train_dit(pipeline, dataloader, args.epochs_dit, args.lr_dit, device, save_dir)

    print("Training complete!")


if __name__ == "__main__":
    main()
