#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# Poss Cloud Training Launcher
#
# Provisions a GPU instance, uploads code + data, starts training.
# Supports: Lambda Labs, RunPod, Vast.ai
#
# Usage:
#   ./scripts/launch-cloud.sh lambda    # Lambda Labs H100
#   ./scripts/launch-cloud.sh runpod    # RunPod H100
#   ./scripts/launch-cloud.sh vast      # Vast.ai (cheapest)
#   ./scripts/launch-cloud.sh local     # Local Mac MPS
# ═══════════════════════════════════════════════════════════════

set -euo pipefail

PROVIDER="${1:-local}"
MODEL_SIZE="${2:-base}"
RESOLUTION="${3:-256}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
POSS_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${POSS_DIR}/../poss-data"

echo "═══════════════════════════════════════"
echo "  POSS Training Launcher"
echo "  Provider: $PROVIDER"
echo "  Model: $MODEL_SIZE"
echo "  Resolution: ${RESOLUTION}px"
echo "═══════════════════════════════════════"

# ── Local training (Mac MPS or CPU) ──
if [ "$PROVIDER" = "local" ]; then
    echo "Starting local training..."
    cd "$POSS_DIR"
    python3 -m poss.train_distributed \
        --local \
        --data-dir "$DATA_DIR/processed" \
        --save-dir ./checkpoints \
        --model-size "$MODEL_SIZE" \
        --resolution "$RESOLUTION" \
        --progressive \
        --grad-checkpoint \
        --batch-size 2
    exit 0
fi

# ── Lambda Labs ──
# Pricing: ~$2.49/hr for H100 80GB
# Setup: pip install lambda-cloud; lambda auth
if [ "$PROVIDER" = "lambda" ]; then
    echo "Launching on Lambda Labs..."
    echo "Make sure you have: pip install lambda-cloud && lambda auth"

    # Create instance
    INSTANCE_ID=$(lambda instance create \
        --instance-type gpu_1x_h100_sxm5 \
        --region us-east-1 \
        --name "poss-training" \
        --ssh-key-name default \
        --json | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['instance_ids'][0])")

    echo "Instance: $INSTANCE_ID"
    echo "Waiting for instance to be ready..."
    sleep 60

    # Get IP
    IP=$(lambda instance get "$INSTANCE_ID" --json | python3 -c "import sys,json; d=json.load(sys.stdin)['data']; print(d['ip'])")
    echo "IP: $IP"

    # Upload code + data
    echo "Uploading code..."
    rsync -avz --exclude='__pycache__' --exclude='*.pyc' --exclude='node_modules' \
        "$POSS_DIR/" "ubuntu@$IP:~/poss/"

    if [ -d "$DATA_DIR" ]; then
        echo "Uploading data..."
        rsync -avz "$DATA_DIR/" "ubuntu@$IP:~/poss-data/"
    fi

    # Install deps and train
    ssh "ubuntu@$IP" << 'REMOTE_SCRIPT'
        set -e
        pip install torch torchvision einops transformers accelerate tqdm av
        cd ~/poss
        # Multi-GPU if available
        NGPU=$(nvidia-smi -L | wc -l)
        if [ "$NGPU" -gt 1 ]; then
            torchrun --nproc_per_node=$NGPU -m poss.train_distributed \
                --data-dir ~/poss-data/processed \
                --save-dir ~/checkpoints \
                --progressive \
                --grad-checkpoint \
                --batch-size 8
        else
            python3 -m poss.train_distributed \
                --local \
                --data-dir ~/poss-data/processed \
                --save-dir ~/checkpoints \
                --progressive \
                --grad-checkpoint \
                --batch-size 4
        fi
REMOTE_SCRIPT

    echo "Training complete! Downloading checkpoints..."
    rsync -avz "ubuntu@$IP:~/checkpoints/" "$POSS_DIR/checkpoints/"

    echo "Terminate instance? (y/n)"
    read -r CONFIRM
    if [ "$CONFIRM" = "y" ]; then
        lambda instance terminate "$INSTANCE_ID"
        echo "Instance terminated."
    fi
    exit 0
fi

# ── RunPod ──
# Pricing: ~$2.09/hr for H100 spot
# Setup: pip install runpodctl; runpodctl config --apiKey YOUR_KEY
if [ "$PROVIDER" = "runpod" ]; then
    echo "Launching on RunPod..."
    echo "Make sure you have: pip install runpodctl"

    # Create pod with PyTorch template
    POD_ID=$(runpodctl create pod \
        --name poss-training \
        --gpuType "NVIDIA H100 80GB HBM3" \
        --gpuCount 1 \
        --volumeSize 100 \
        --containerDiskSize 50 \
        --imageName "runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04" \
        --ports "22/tcp,8888/tcp" \
        --json | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")

    echo "Pod: $POD_ID"
    echo "Waiting for pod to start..."
    sleep 90

    # Get SSH info
    SSH_CMD=$(runpodctl get pod "$POD_ID" --json | python3 -c "
import sys, json
d = json.load(sys.stdin)
ip = d.get('runtime', {}).get('ports', [{}])[0].get('ip', '')
port = d.get('runtime', {}).get('ports', [{}])[0].get('publicPort', 22)
print(f'ssh -p {port} root@{ip}')
")

    echo "SSH: $SSH_CMD"
    echo ""
    echo "Upload code manually:"
    echo "  rsync -avz -e 'ssh -p PORT' $POSS_DIR/ root@IP:~/poss/"
    echo ""
    echo "Then SSH in and run:"
    echo "  pip install einops transformers accelerate tqdm av"
    echo "  cd ~/poss && python3 -m poss.train_distributed --progressive --grad-checkpoint"
    exit 0
fi

# ── Vast.ai ──
# Pricing: ~$1.50-2.50/hr for H100 (auction-based)
# Setup: pip install vastai; vastai set api-key YOUR_KEY
if [ "$PROVIDER" = "vast" ]; then
    echo "Launching on Vast.ai..."
    echo "Make sure you have: pip install vastai"

    # Find cheapest H100
    echo "Finding cheapest H100..."
    vastai search offers \
        --type on-demand \
        --gpu-name "H100" \
        --disk 100 \
        --order dph \
        --limit 5

    echo ""
    echo "To rent, run:"
    echo "  vastai create instance OFFER_ID --image pytorch/pytorch:2.2.0-cuda12.1-cudnn8-devel --disk 100"
    echo ""
    echo "Then upload and train as with other providers."
    exit 0
fi

echo "Unknown provider: $PROVIDER"
echo "Options: local, lambda, runpod, vast"
exit 1
