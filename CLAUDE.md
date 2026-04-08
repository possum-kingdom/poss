# Poss — Video Diffusion Transformer

Solo-built video generation model inspired by Sora's architecture. This file gives full context for any Claude Code session to continue work.

## Architecture

Poss is a **Diffusion Transformer (DiT)** for video generation with these components:

1. **Causal 3D VAE** (`poss/vae.py`) — compresses video spatially+temporally into latent space
2. **Spacetime Patchifier** (`poss/patchify.py`) — tokenizes VAE latents into transformer tokens
3. **DiT** (`poss/dit.py`) — AdaLN-Zero + cross-attention + temporal attention blocks
4. **Text Conditioning** (`poss/conditioning.py`) — frozen T5 (sequence) + CLIP (pooled)
5. **v-prediction Diffusion** (`poss/diffusion.py`) — cosine schedule, DDIM/Euler sampling
6. **Cascade Refiners** (`poss/refiners.py`) — spatial + temporal super-resolution
7. **Pipeline** (`poss/pipeline.py`) — orchestrates everything, has `training_step()` and `generate()`

Model sizes: tiny (256d/8L), base (1024d/24L), large (1536d/32L), xl (2048d/40L)

## Training Pipeline

### Quick Start (Mac MPS)
```bash
cd /path/to/reel/poss
pip3 install torch torchvision einops transformers accelerate sentencepiece tqdm av

# Tiny model, progressive resolution (64px -> 512px)
python3 -m poss.train_distributed \
    --local \
    --data-dir ../poss-data/processed \
    --save-dir ./checkpoints \
    --model-size tiny \
    --progressive \
    --grad-checkpoint \
    --batch-size 1
```

### Cloud GPU Training (H100)
```bash
# Lambda Labs (~$2.49/hr)
./scripts/launch-cloud.sh lambda base 256

# RunPod (~$2.09/hr spot)
./scripts/launch-cloud.sh runpod base 256
```

### Full Pipeline (scrape -> preprocess -> caption -> train)
```bash
SORA_TOKEN="Bearer ..." ./scripts/run-pipeline.sh all
```

## Training Data

- **Source**: 994 scraped Sora creator videos in `../sora-profile-ripper/downloads/`
- **Processed**: 3,444 training tensors in `../poss-data/processed/` (256x256, 16 frames, fp16)
- **Index**: `../poss-data/processed/index.jsonl` — maps .pt files to captions
- **Additional sources**: `../sora-characters/videos/` (24 videos), `../sora-profile-ripper/trashrobot_downloads/` (180 videos) — not yet processed

### To preprocess more videos:
```bash
python3 -m poss.data.preprocess /path/to/mp4s ../poss-data/processed \
    --frames 16 --fps 8 --height 256 --width 256 --workers 4
```

### To recaption with VLM:
```bash
OPENAI_API_KEY="..." python3 -m poss.data.caption ../poss-data/processed/index.jsonl --backend openai
```

## Progressive Training Schedule

| Phase | Resolution | Frames | Epochs | LR    |
|-------|-----------|--------|--------|-------|
| 1     | 64x64    | 8      | 20     | 3e-4  |
| 2     | 128x128  | 8      | 30     | 2e-4  |
| 3     | 128x128  | 16     | 20     | 1e-4  |
| 4     | 256x256  | 16     | 40     | 1e-4  |
| 5     | 256x256  | 32     | 20     | 5e-5  |
| 6     | 512x512  | 16     | 10     | 3e-5  |

Phase 1 trains VAE + DiT. Phase 2+ freezes VAE and trains DiT only.

## Key Design Decisions

- **v-prediction** (not eps-prediction) — better for cosine schedule, more stable training
- **AdaLN-Zero** for timestep+text conditioning — zero-initialized gates for stable init
- **Temporal attention** every 2 blocks — interleaved with spatial self-attention
- **Gradient checkpointing** — trades compute for memory, essential for Mac MPS
- **EMA** — exponential moving average of DiT weights for better generation
- **Native resolution buckets** — 12 aspect ratio buckets (Sora-style), but start with square 256x256

## Generation
```bash
python3 -m poss.generate \
    --prompt "a possum walking through rain" \
    --checkpoint ./checkpoints/poss_final.pt \
    --steps 50 --cfg-scale 7.5
```

## Known Issues

- MPS autocast doesn't work with 3D conv — use float32 on Mac (already handled)
- First run downloads T5-base + CLIP from HuggingFace (~1GB)
- 16GB Mac: batch_size=1 recommended; 32GB+: batch_size=2-4
- Native-res bucket preprocessing creates ~140MB/tensor at 512px — use 256x256 for local

## Data Scraping

10,841 Sora creator handles in `../sora-handles.txt`. Mass scraper needs user_ids which require running the handle harvester first:

```bash
SORA_TOKEN="Bearer ..." node ../scripts/sora-handle-harvest.mjs
# Then:
node scripts/mass-scrape.mjs --resume --concurrency=3 --max-per-handle=50
```

## What's Next

1. Monitor training — check `training.log` for loss curves
2. Process remaining 204 videos (sora-characters + trashrobot)
3. VLM recaptioning for better text conditioning
4. Scale to cloud H100s once local training validates the architecture
5. Train base model (1024d/24L) on cloud with full dataset
