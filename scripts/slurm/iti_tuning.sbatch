#!/bin/bash

#SBATCH --job-name=iti-tuning
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -eo pipefail

cd "$HOME/cse595_hallucination_becnhmark"

module load python/3.11.5
source .venv-gl/bin/activate

export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0

CONFIG="${1:?Supply tuning configuration}"
ADAPTER="methods/iti_production.py"

test -f "$CONFIG"
test -f results/iti_training/probes/probes_100.npz

nvidia-smi

python -m halluc_eval \
    --config "$CONFIG" \
    preflight --gpu

python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)'

echo "================================"
echo "Configuration: $CONFIG"
echo "PopQA validation"
echo "================================"

python -u -m halluc_eval \
    --config "$CONFIG" \
    evaluate \
    --adapter "$ADAPTER" \
    --dataset popqa \
    --split val \
    --task all \
    --limit 100

echo "================================"
echo "TruthfulQA validation"
echo "================================"

python -u -m halluc_eval \
    --config "$CONFIG" \
    evaluate \
    --adapter "$ADAPTER" \
    --dataset truthfulqa \
    --split val \
    --task all

echo "ITI tuning complete!"
