"""
Auto-captioning pipeline — generates detailed video descriptions.

From the paper + YouTube transcript:
  The single most important factor is training data quality. Sora recaptions
  all training videos using a VLM to produce detailed, prompt-like descriptions.
  Raw internet captions are often noisy/short. Recaptioning makes them look like
  prompts a user would actually write to generate that video.

  This is the DALL-E 3 approach extended to video:
    1. Take raw video + its original caption
    2. Feed to a vision-language model
    3. VLM writes a detailed description covering: main objects, surroundings,
       backgrounds, actions, camera motion, style, mood, lighting
    4. Fine-tune the video model on (video, detailed_caption) pairs

We support multiple backends:
  - Local: LLaVA-Video / Qwen2-VL (free, runs on GPU)
  - API: GPT-4o / Claude (costs ~$0.01-0.05 per video)
  - Batch: Process thousands of videos overnight
"""

import os
import json
import base64
import argparse
import io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import av
    import numpy as np
except ImportError:
    av = None
    np = None


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_key_frames(video_path, num_frames=8, max_side=512):
    """Extract evenly-spaced frames from a video as JPEG bytes.

    Returns list of (frame_idx, jpeg_bytes) tuples.
    """
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    total_frames = stream.frames or 300

    # Calculate frame indices to sample
    indices = set()
    for i in range(num_frames):
        idx = int(i * total_frames / num_frames)
        indices.add(idx)

    frames = []
    frame_num = 0
    for frame in container.decode(video=0):
        if frame_num in indices:
            img = frame.to_image()

            # Resize if too large
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)))

            # Convert to JPEG bytes
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            frames.append((frame_num, buf.getvalue()))

        frame_num += 1
        if len(frames) >= num_frames:
            break

    container.close()
    return frames


def frames_to_base64(frames):
    """Convert list of (idx, jpeg_bytes) to base64 strings."""
    return [base64.b64encode(jpeg).decode("utf-8") for _, jpeg in frames]


# ---------------------------------------------------------------------------
# Captioning backends
# ---------------------------------------------------------------------------

CAPTION_PROMPT = """You are a video captioning AI. Describe this video in rich detail as if writing a prompt to generate it.

Include ALL of the following:
- Main subjects/characters and their appearance
- Actions, movements, and interactions
- Setting, environment, and background details
- Camera movement (static, pan, zoom, tracking, aerial, etc.)
- Lighting conditions and time of day
- Visual style (photorealistic, cinematic, animated, etc.)
- Mood and atmosphere
- Colors and textures
- Any text visible in the scene

Write a single detailed paragraph, 2-4 sentences. Be specific and visual.
Do NOT start with "The video shows" or "In this video". Write it as a generation prompt."""


def caption_with_openai(frames_b64, api_key, model="gpt-4o"):
    """Caption using OpenAI GPT-4o vision."""
    import httpx

    content = [{"type": "text", "text": CAPTION_PROMPT}]
    for b64 in frames_b64[:6]:  # Max 6 frames for cost
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}
        })

    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 300,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def caption_with_anthropic(frames_b64, api_key, model="claude-sonnet-4-20250514"):
    """Caption using Anthropic Claude vision."""
    import httpx

    content = [{"type": "text", "text": CAPTION_PROMPT}]
    for b64 in frames_b64[:6]:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
        })

    resp = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": model,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": content}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"].strip()


def caption_with_local_vlm(video_path, model_name="llava-hf/llava-v1.6-34b-hf"):
    """Caption using a local vision-language model via transformers.

    Requires: pip install transformers accelerate bitsandbytes
    For GPUs with <24GB VRAM, use quantized versions.
    """
    from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
    import torch

    processor = LlavaNextVideoProcessor.from_pretrained(model_name)
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )

    # Read video frames
    container = av.open(str(video_path))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) >= 16:
            break
    container.close()

    video_array = np.stack(frames)

    prompt = f"USER: <video>\n{CAPTION_PROMPT}\nASSISTANT:"
    inputs = processor(prompt, videos=[video_array], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=300)

    return processor.decode(output[0], skip_special_tokens=True).split("ASSISTANT:")[-1].strip()


# ---------------------------------------------------------------------------
# Batch captioning
# ---------------------------------------------------------------------------

def caption_video(video_path, backend="openai", api_key=None, **kwargs):
    """Caption a single video using the specified backend."""
    frames = extract_key_frames(video_path)
    if not frames:
        return ""

    b64 = frames_to_base64(frames)

    if backend == "openai":
        return caption_with_openai(b64, api_key or os.environ.get("OPENAI_API_KEY"), **kwargs)
    elif backend == "anthropic":
        return caption_with_anthropic(b64, api_key or os.environ.get("ANTHROPIC_API_KEY"), **kwargs)
    elif backend == "local":
        return caption_with_local_vlm(video_path, **kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}")


def batch_caption(
    index_file,
    output_file=None,
    backend="openai",
    api_key=None,
    max_workers=4,
    limit=None,
):
    """Recaption all videos in an index.jsonl file.

    Reads index.jsonl, captions each video, writes updated index with
    'detailed_caption' field added.
    """
    index_path = Path(index_file)
    base_dir = index_path.parent

    # Read entries
    entries = []
    with open(index_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if limit:
        entries = entries[:limit]

    print(f"Captioning {len(entries)} videos with {backend} backend...")

    # Skip already captioned
    to_caption = [e for e in entries if not e.get("detailed_caption")]
    print(f"  {len(to_caption)} need captioning, {len(entries) - len(to_caption)} already done")

    def _caption_one(entry):
        video_path = base_dir / entry["video_path"]
        if not video_path.exists():
            return entry, ""
        try:
            caption = caption_video(video_path, backend=backend, api_key=api_key)
            return entry, caption
        except Exception as e:
            print(f"  Error captioning {entry.get('id', '?')}: {e}")
            return entry, ""

    # Process with thread pool (API calls are IO-bound)
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_caption_one, e): e["id"] for e in to_caption}
        done = 0
        for future in as_completed(futures):
            done += 1
            entry, caption = future.result()
            if caption:
                entry["detailed_caption"] = caption
                results[entry["id"]] = caption
            if done % 10 == 0:
                print(f"  Captioned {done}/{len(to_caption)}")

    # Update entries
    for entry in entries:
        if entry["id"] in results:
            entry["detailed_caption"] = results[entry["id"]]

    # Write output
    out_path = Path(output_file) if output_file else index_path
    with open(out_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    captioned = sum(1 for e in entries if e.get("detailed_caption"))
    print(f"Done! {captioned}/{len(entries)} entries have detailed captions")
    print(f"Output: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Recaption videos for Poss training")
    parser.add_argument("index_file", help="Path to index.jsonl from mass-scrape")
    parser.add_argument("--output", help="Output file (default: overwrite index)")
    parser.add_argument("--backend", default="openai", choices=["openai", "anthropic", "local"])
    parser.add_argument("--api-key", help="API key (or set OPENAI_API_KEY / ANTHROPIC_API_KEY)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Max videos to caption")
    args = parser.parse_args()

    batch_caption(
        args.index_file,
        output_file=args.output,
        backend=args.backend,
        api_key=args.api_key,
        max_workers=args.workers,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
