#!/bin/bash

#SBATCH --job-name=iti-eval-smoke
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

CONFIG="configs/iti_eval_smoke.yaml"
ADAPTER="methods/iti.py"

python -m halluc_eval \
    --config "$CONFIG" \
    preflight --gpu

python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)'

for DATASET in popqa truthfulqa
do
    echo "================================"
    echo "Evaluating: $DATASET"
    echo "================================"

    python -u -m halluc_eval \
        --config "$CONFIG" \
        evaluate \
        --adapter "$ADAPTER" \
        --dataset "$DATASET" \
        --split val \
        --task all \
        --limit 5
done

echo "ITI evaluation smoke test complete!"
