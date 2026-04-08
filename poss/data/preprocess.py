"""
Video preprocessing pipeline — converts raw MP4s into training-ready data.

Takes a directory of MP4 videos + captions and produces:
  - Chunked video tensors (.pt) normalized to [-1, 1]
  - Caption text files
  - Metadata index for the dataloader

Handles variable resolutions, durations, and aspect ratios (Sora's key insight).
Uses native resolution training when possible.
"""

import os
import json
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import numpy as np

try:
    import av
except ImportError:
    av = None

try:
    import torchvision.transforms.functional as TF
except ImportError:
    TF = None


# ---------------------------------------------------------------------------
# Video reading
# ---------------------------------------------------------------------------

def read_video_av(path, max_frames=None, target_fps=None):
    """Read video using PyAV. Returns (T, H, W, 3) uint8 numpy array + metadata."""
    container = av.open(str(path))
    stream = container.streams.video[0]

    # Get video info
    fps = float(stream.average_rate) if stream.average_rate else 24.0
    duration = float(stream.duration * stream.time_base) if stream.duration else 0
    width = stream.width
    height = stream.height

    # Calculate frame skip for target FPS
    skip = max(1, round(fps / target_fps)) if target_fps else 1

    frames = []
    frame_count = 0
    for frame in container.decode(video=0):
        if frame_count % skip == 0:
            arr = frame.to_ndarray(format="rgb24")
            frames.append(arr)
            if max_frames and len(frames) >= max_frames:
                break
        frame_count += 1

    container.close()

    if not frames:
        return None, {}

    video = np.stack(frames)  # (T, H, W, 3)
    meta = {
        "original_fps": fps,
        "duration": duration,
        "width": width,
        "height": height,
        "num_frames": len(frames),
    }
    return video, meta


# ---------------------------------------------------------------------------
# Preprocessing transforms
# ---------------------------------------------------------------------------

def center_crop_and_resize(video, target_h, target_w):
    """Center crop to target aspect ratio, then resize.

    video: (T, H, W, 3) uint8
    """
    T, H, W, C = video.shape
    target_ratio = target_w / target_h
    current_ratio = W / H

    if current_ratio > target_ratio:
        # Too wide — crop width
        new_w = int(H * target_ratio)
        offset = (W - new_w) // 2
        video = video[:, :, offset:offset + new_w, :]
    elif current_ratio < target_ratio:
        # Too tall — crop height
        new_h = int(W / target_ratio)
        offset = (H - new_h) // 2
        video = video[:, offset:offset + new_h, :, :]

    # Resize using torch
    # (T, H, W, C) -> (T, C, H, W)
    tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float()
    resized = torch.nn.functional.interpolate(
        tensor, size=(target_h, target_w), mode="bilinear", align_corners=False,
    )
    return resized  # (T, C, H, W) float


def normalize_video(tensor):
    """Normalize from [0, 255] to [-1, 1]."""
    return tensor / 127.5 - 1.0


def chunk_video(tensor, chunk_frames, overlap=0):
    """Split video into overlapping chunks of fixed frame count.

    tensor: (T, C, H, W)
    Returns list of (chunk_frames, C, H, W) tensors
    """
    T = tensor.shape[0]
    chunks = []
    step = chunk_frames - overlap

    for start in range(0, T - chunk_frames + 1, max(step, 1)):
        chunk = tensor[start:start + chunk_frames]
        chunks.append(chunk)

    # Handle remainder — pad with last frame
    if T % step != 0 and T >= chunk_frames:
        chunk = tensor[-chunk_frames:]
        if len(chunks) == 0 or not torch.equal(chunk, chunks[-1]):
            chunks.append(chunk)
    elif T < chunk_frames:
        # Video shorter than chunk — pad
        pad = tensor[-1:].expand(chunk_frames - T, -1, -1, -1)
        chunks.append(torch.cat([tensor, pad], dim=0))

    return chunks


# ---------------------------------------------------------------------------
# Single video processing
# ---------------------------------------------------------------------------

def process_single_video(
    video_path,
    output_dir,
    caption="",
    target_h=256,
    target_w=256,
    chunk_frames=16,
    target_fps=8,
    max_frames=256,
    overlap=4,
):
    """Process one video into training chunks.

    Returns list of saved chunk paths + metadata.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    # Read video
    video_np, meta = read_video_av(video_path, max_frames=max_frames, target_fps=target_fps)
    if video_np is None or len(video_np) < 2:
        return []

    # Crop + resize
    tensor = center_crop_and_resize(video_np, target_h, target_w)

    # Normalize
    tensor = normalize_video(tensor)

    # Chunk
    chunks = chunk_video(tensor, chunk_frames, overlap=overlap)

    # Save
    video_id = hashlib.md5(str(video_path).encode()).hexdigest()[:12]
    results = []

    for i, chunk in enumerate(chunks):
        # (chunk_frames, C, H, W) -> (C, chunk_frames, H, W) for model convention
        chunk = chunk.permute(1, 0, 2, 3)

        chunk_name = f"video_{video_id}_{i:03d}"
        pt_path = output_dir / f"{chunk_name}.pt"
        torch.save(chunk, pt_path)

        results.append({
            "path": str(pt_path),
            "caption": caption,
            "video_id": video_id,
            "chunk_idx": i,
            "num_frames": chunk.shape[1],
            "height": chunk.shape[2],
            "width": chunk.shape[3],
            "source": str(video_path),
            **meta,
        })

    return results


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def find_videos_and_captions(input_dir):
    """Find video files and match with captions from metadata.

    Looks for:
      - *.mp4 files
      - captions.json or nosorawm_results.json for prompt text
      - Caption embedded in filename (sora-profile-ripper style)
    """
    input_dir = Path(input_dir)
    videos = []

    # Find all MP4s
    mp4_files = sorted(input_dir.rglob("*.mp4"))

    # Try to load caption metadata
    caption_map = {}

    # Check for nosorawm_results.json (sora scraper format)
    for meta_file in input_dir.rglob("nosorawm_results.json"):
        data = json.loads(meta_file.read_text())
        for entry in data:
            # Match by title fragment in filename
            title = entry.get("t", "")
            caption_map[title[:50]] = title

    # Check for captions.json
    for meta_file in input_dir.rglob("captions.json"):
        data = json.loads(meta_file.read_text())
        if isinstance(data, dict):
            caption_map.update(data)
        elif isinstance(data, list):
            for entry in data:
                if "file" in entry and "caption" in entry:
                    caption_map[entry["file"]] = entry["caption"]

    for mp4 in mp4_files:
        # Try to extract caption from filename
        # Format: 001_We_were_divided_by_fear.mp4
        name = mp4.stem
        parts = name.split("_", 1)
        if len(parts) > 1:
            caption = parts[1].replace("_", " ")
        else:
            caption = name.replace("_", " ")

        # Check caption map
        for key, value in caption_map.items():
            if key in name or name in key:
                caption = value
                break

        videos.append({"path": str(mp4), "caption": caption})

    return videos


def preprocess_dataset(
    input_dir,
    output_dir,
    target_h=256,
    target_w=256,
    chunk_frames=16,
    target_fps=8,
    max_frames=256,
    overlap=4,
    num_workers=4,
):
    """Process all videos in a directory into training data.

    Creates:
      output_dir/
        video_*.pt         — training chunks
        index.json         — metadata index for dataloader
        captions.txt       — one caption per line (matches video ordering)
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find videos
    videos = find_videos_and_captions(input_dir)
    print(f"Found {len(videos)} videos in {input_dir}")

    # Process in parallel
    all_results = []

    def _process(v):
        return process_single_video(
            v["path"], output_dir, v["caption"],
            target_h, target_w, chunk_frames, target_fps, max_frames, overlap,
        )

    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_process, v): v for v in videos}
            done = 0
            for future in as_completed(futures):
                done += 1
                try:
                    results = future.result()
                    all_results.extend(results)
                except Exception as e:
                    v = futures[future]
                    print(f"  Error processing {v['path']}: {e}")
                if done % 50 == 0:
                    print(f"  Processed {done}/{len(videos)} videos, {len(all_results)} chunks")
    else:
        for i, v in enumerate(videos):
            try:
                results = _process(v)
                all_results.extend(results)
            except Exception as e:
                print(f"  Error processing {v['path']}: {e}")
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(videos)} videos, {len(all_results)} chunks")

    # Save index
    index_path = output_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Save captions
    captions_path = output_dir / "captions.txt"
    with open(captions_path, "w") as f:
        for entry in all_results:
            f.write(entry["caption"] + "\n")

    print(f"\nDone! {len(all_results)} training chunks from {len(videos)} videos")
    print(f"Output: {output_dir}")
    return all_results


# ---------------------------------------------------------------------------
# Multi-resolution bucket preprocessing (Sora-style native resolution)
# ---------------------------------------------------------------------------

RESOLUTION_BUCKETS = [
    (256, 256),    # 1:1 square
    (192, 336),    # 9:16 vertical
    (336, 192),    # 16:9 widescreen (low)
    (256, 448),    # 9:16 vertical (higher)
    (448, 256),    # 16:9 widescreen
    (320, 320),    # 1:1 medium
    (512, 288),    # 16:9 (SD-ish)
    (288, 512),    # 9:16 (SD-ish)
    (384, 384),    # 1:1 high
    (512, 512),    # 1:1 highest
    (384, 672),    # 9:16 HD
    (672, 384),    # 16:9 HD
]


def best_bucket(h, w):
    """Find the resolution bucket that best matches the video's aspect ratio."""
    ratio = w / h
    best = None
    best_diff = float("inf")

    for bh, bw in RESOLUTION_BUCKETS:
        bucket_ratio = bw / bh
        diff = abs(ratio - bucket_ratio)
        if diff < best_diff:
            best_diff = diff
            best = (bh, bw)

    return best


def preprocess_native_resolution(
    input_dir,
    output_dir,
    chunk_frames=16,
    target_fps=8,
    max_frames=256,
    overlap=4,
    num_workers=4,
):
    """Process videos preserving native aspect ratios using resolution buckets.

    This is the Sora approach — no uniform square cropping.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos_and_captions(input_dir)
    print(f"Found {len(videos)} videos, using {len(RESOLUTION_BUCKETS)} resolution buckets")

    all_results = []
    bucket_counts = {}

    for i, v in enumerate(videos):
        try:
            # Peek at video dimensions
            video_np, meta = read_video_av(v["path"], max_frames=2, target_fps=1)
            if video_np is None:
                continue

            h, w = meta["height"], meta["width"]
            target_h, target_w = best_bucket(h, w)
            bucket_key = f"{target_h}x{target_w}"
            bucket_counts[bucket_key] = bucket_counts.get(bucket_key, 0) + 1

            # Create bucket subdirectory
            bucket_dir = output_dir / bucket_key
            bucket_dir.mkdir(exist_ok=True)

            results = process_single_video(
                v["path"], bucket_dir, v["caption"],
                target_h, target_w, chunk_frames, target_fps, max_frames, overlap,
            )
            for r in results:
                r["bucket"] = bucket_key
            all_results.extend(results)

        except Exception as e:
            print(f"  Error: {v['path']}: {e}")

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(videos)} videos, {len(all_results)} chunks")

    # Save
    with open(output_dir / "index.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(output_dir / "captions.txt", "w") as f:
        for entry in all_results:
            f.write(entry["caption"] + "\n")

    print(f"\nDone! {len(all_results)} chunks, bucket distribution:")
    for bucket, count in sorted(bucket_counts.items()):
        print(f"  {bucket}: {count} videos")

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Preprocess videos for Poss training")
    parser.add_argument("input_dir", help="Directory containing MP4 videos")
    parser.add_argument("output_dir", help="Output directory for training data")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--frames", type=int, default=16, help="Frames per chunk")
    parser.add_argument("--fps", type=int, default=8, help="Target FPS")
    parser.add_argument("--max-frames", type=int, default=256, help="Max frames per video")
    parser.add_argument("--overlap", type=int, default=4, help="Frame overlap between chunks")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--native-res", action="store_true",
                        help="Use native resolution buckets (Sora-style)")
    args = parser.parse_args()

    if args.native_res:
        preprocess_native_resolution(
            args.input_dir, args.output_dir,
            chunk_frames=args.frames, target_fps=args.fps,
            max_frames=args.max_frames, overlap=args.overlap,
            num_workers=args.workers,
        )
    else:
        preprocess_dataset(
            args.input_dir, args.output_dir,
            target_h=args.height, target_w=args.width,
            chunk_frames=args.frames, target_fps=args.fps,
            max_frames=args.max_frames, overlap=args.overlap,
            num_workers=args.workers,
        )


if __name__ == "__main__":
    main()
