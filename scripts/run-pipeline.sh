#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# Poss Complete Pipeline: Scrape → Preprocess → Caption → Train
#
# This is the full path from zero to a trained video model.
#
# Steps:
#   1. Mass scrape videos from 10K Sora handles
#   2. Preprocess videos into training tensors
#   3. Recaption with VLM for high-quality prompts
#   4. Train the model (locally or on cloud GPUs)
#
# Usage:
#   # Full pipeline
#   SORA_TOKEN="Bearer ..." ./scripts/run-pipeline.sh all
#
#   # Individual steps
#   SORA_TOKEN="..." ./scripts/run-pipeline.sh scrape
#   ./scripts/run-pipeline.sh preprocess
#   OPENAI_API_KEY="..." ./scripts/run-pipeline.sh caption
#   ./scripts/run-pipeline.sh train
# ═══════════════════════════════════════════════════════════════

set -euo pipefail

STEP="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
POSS_DIR="$(dirname "$SCRIPT_DIR")"
ROOT_DIR="$(dirname "$POSS_DIR")"
DATA_DIR="$ROOT_DIR/poss-data"
PROCESSED_DIR="$DATA_DIR/processed"

echo "═══════════════════════════════════════"
echo "  POSS Pipeline — Step: $STEP"
echo "  Data: $DATA_DIR"
echo "═══════════════════════════════════════"

# ── Step 1: Scrape ──
scrape() {
    echo ""
    echo "━━━ STEP 1: Mass Scraping 10K+ Sora Handles ━━━"
    echo ""

    if [ -z "${SORA_TOKEN:-}" ]; then
        echo "ERROR: Set SORA_TOKEN env var"
        echo "  Get it from: sora.chatgpt.com → DevTools → Network → Authorization header"
        exit 1
    fi

    cd "$POSS_DIR"
    node scripts/mass-scrape.mjs --resume --concurrency=3 --max-per-handle=50

    # Stats
    VIDEOS=$(find "$DATA_DIR/videos" -name "*.mp4" 2>/dev/null | wc -l | tr -d ' ')
    SIZE=$(du -sh "$DATA_DIR/videos" 2>/dev/null | cut -f1)
    echo ""
    echo "Scraping done: $VIDEOS videos, $SIZE"
}

# ── Step 2: Preprocess ──
preprocess() {
    echo ""
    echo "━━━ STEP 2: Preprocessing Videos → Training Tensors ━━━"
    echo ""

    # Also process existing scraped videos from sora-profile-ripper
    EXISTING="$ROOT_DIR/sora-profile-ripper/downloads"
    if [ -d "$EXISTING" ]; then
        echo "Including existing scraped videos from $EXISTING"
    fi

    cd "$POSS_DIR"

    # Process newly scraped videos
    if [ -d "$DATA_DIR/videos" ]; then
        echo "Processing scraped videos..."
        python3 -m poss.data.preprocess "$DATA_DIR/videos" "$PROCESSED_DIR" \
            --frames 16 --fps 8 --native-res --workers 4
    fi

    # Process existing sora-profile-ripper downloads
    if [ -d "$EXISTING" ]; then
        echo "Processing sora-profile-ripper downloads..."
        python3 -m poss.data.preprocess "$EXISTING" "$PROCESSED_DIR" \
            --frames 16 --fps 8 --native-res --workers 4
    fi

    # Process character videos
    CHARS="$ROOT_DIR/sora-characters/videos"
    if [ -d "$CHARS" ]; then
        echo "Processing character videos..."
        python3 -m poss.data.preprocess "$CHARS" "$PROCESSED_DIR" \
            --frames 16 --fps 8 --native-res --workers 4
    fi

    CHUNKS=$(find "$PROCESSED_DIR" -name "*.pt" 2>/dev/null | wc -l | tr -d ' ')
    echo ""
    echo "Preprocessing done: $CHUNKS training chunks"
}

# ── Step 3: Caption ──
caption() {
    echo ""
    echo "━━━ STEP 3: Recaptioning with VLM ━━━"
    echo ""

    INDEX="$DATA_DIR/index.jsonl"
    if [ ! -f "$INDEX" ]; then
        # Build index from processed data
        INDEX="$PROCESSED_DIR/index.json"
    fi

    if [ ! -f "$INDEX" ]; then
        echo "No index file found. Run preprocess first."
        exit 1
    fi

    BACKEND="openai"
    if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
        BACKEND="anthropic"
    elif [ -z "${OPENAI_API_KEY:-}" ]; then
        echo "Set OPENAI_API_KEY or ANTHROPIC_API_KEY for VLM captioning"
        echo "Skipping captioning — will use raw prompts from scraping"
        return 0
    fi

    cd "$POSS_DIR"
    python3 -m poss.data.caption "$INDEX" --backend "$BACKEND" --workers 4

    echo "Captioning done!"
}

# ── Step 4: Train ──
train() {
    echo ""
    echo "━━━ STEP 4: Training Poss Model ━━━"
    echo ""

    cd "$POSS_DIR"

    # Detect hardware
    if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        echo "CUDA detected — using GPU training"
        NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
        if [ "$NGPU" -gt 1 ]; then
            echo "Multi-GPU: $NGPU GPUs"
            torchrun --nproc_per_node="$NGPU" -m poss.train_distributed \
                --data-dir "$PROCESSED_DIR" \
                --save-dir ./checkpoints \
                --progressive \
                --grad-checkpoint \
                --batch-size 8
        else
            python3 -m poss.train_distributed \
                --local \
                --data-dir "$PROCESSED_DIR" \
                --save-dir ./checkpoints \
                --progressive \
                --grad-checkpoint \
                --batch-size 4
        fi
    elif python3 -c "import torch; assert torch.backends.mps.is_available()" 2>/dev/null; then
        echo "Apple MPS detected — using Mac GPU training"
        echo "Note: Start with tiny model for local dev, use cloud for full training"
        python3 -m poss.train_distributed \
            --local \
            --data-dir "$PROCESSED_DIR" \
            --save-dir ./checkpoints \
            --model-size tiny \
            --progressive \
            --grad-checkpoint \
            --batch-size 2
    else
        echo "No GPU detected — CPU training (very slow, use for testing only)"
        python3 -m poss.train_distributed \
            --local \
            --data-dir "$PROCESSED_DIR" \
            --save-dir ./checkpoints \
            --model-size tiny \
            --resolution 64 \
            --batch-size 1 \
            --epochs 5
    fi

    echo ""
    echo "Training complete! Checkpoints in ./checkpoints/"
}

# ── Run ──
case "$STEP" in
    scrape)     scrape ;;
    preprocess) preprocess ;;
    caption)    caption ;;
    train)      train ;;
    all)
        scrape
        preprocess
        caption
        train
        echo ""
        echo "═══════════════════════════════════════"
        echo "  PIPELINE COMPLETE"
        echo "  Model: ./checkpoints/poss_final.pt"
        echo "═══════════════════════════════════════"
        echo ""
        echo "Generate a video:"
        echo "  python3 -m poss.generate --prompt 'a possum in the rain' --checkpoint ./checkpoints/poss_final.pt"
        ;;
    *)
        echo "Usage: $0 {scrape|preprocess|caption|train|all}"
        exit 1
        ;;
esac
