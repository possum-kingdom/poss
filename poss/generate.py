"""
Inference script — generate videos from text prompts.

Usage:
  python -m poss.generate \
    --prompt "a possum walking through a neon-lit alley at night" \
    --checkpoint ./checkpoints/dit_epoch_100.pt \
    --vae_checkpoint ./checkpoints/vae_epoch_50.pt \
    --output output.mp4
"""

import argparse
import torch
import av
import numpy as np
from pathlib import Path

from .pipeline import PossPipeline, PossConfig


def save_video(tensor, path, fps=24):
    """Save a (1, 3, T, H, W) tensor in [-1, 1] as MP4."""
    video = tensor[0]  # (3, T, H, W)
    video = (video.clamp(-1, 1) + 1) / 2 * 255  # [0, 255]
    video = video.permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)  # (T, H, W, 3)

    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.height = video.shape[1]
    stream.width = video.shape[2]
    stream.pix_fmt = "yuv420p"

    for frame_data in video:
        frame = av.VideoFrame.from_ndarray(frame_data, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()


def main():
    parser = argparse.ArgumentParser(description="Generate video with Poss")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, help="DiT checkpoint path")
    parser.add_argument("--vae_checkpoint", type=str, help="VAE checkpoint path")
    parser.add_argument("--output", type=str, default="output.mp4")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "euler"])
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--model_size", type=str, default="base",
                        choices=["tiny", "base", "large", "xl"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_refiner", action="store_true")
    args = parser.parse_args()

    size_configs = {
        "tiny": {"hidden_dim": 256, "depth": 8, "num_heads": 4, "vae_base_ch": 64},
        "base": {"hidden_dim": 1024, "depth": 24, "num_heads": 16, "vae_base_ch": 128},
        "large": {"hidden_dim": 1536, "depth": 32, "num_heads": 24, "vae_base_ch": 192},
        "xl": {"hidden_dim": 2048, "depth": 40, "num_heads": 32, "vae_base_ch": 256},
    }

    config = PossConfig()
    for k, v in size_configs[args.model_size].items():
        setattr(config, k, v)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pipeline = PossPipeline(config).to(device)

    # Load checkpoints
    if args.vae_checkpoint:
        pipeline.vae.load_state_dict(
            torch.load(args.vae_checkpoint, map_location=device, weights_only=True)
        )
    if args.checkpoint:
        pipeline.dit.load_state_dict(
            torch.load(args.checkpoint, map_location=device, weights_only=True)
        )

    pipeline.eval()

    print(f"Generating: \"{args.prompt}\"")
    print(f"  Resolution: {args.width}x{args.height}, {args.num_frames} frames")
    print(f"  Sampler: {args.sampler}, {args.steps} steps, guidance={args.guidance_scale}")

    video = pipeline.generate(
        prompt=args.prompt,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        num_steps=args.steps,
        guidance_scale=args.guidance_scale,
        sampler=args.sampler,
        use_refiner=args.use_refiner,
    )

    save_video(video, args.output, fps=args.fps)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
