#!/bin/bash
#SBATCH --job-name=halluc-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail

# Supply account/partition via sbatch flags; activate Python before submission.
: "${EVAL_CONFIG:?Set EVAL_CONFIG to the reviewed YAML configuration}"
: "${ADAPTER:?Set ADAPTER to your method module path}"
: "${DATASET:?Set DATASET to popqa, truthfulqa, or bios}"
cd "${SLURM_SUBMIT_DIR:?}"
PYTHON="${HALLUC_EVAL_PYTHON:-python}"
"$PYTHON" -m halluc_eval --config "$EVAL_CONFIG" preflight --gpu
"$PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "A CUDA GPU with native bf16 support is required; do not silently change the protocol")'
"$PYTHON" -m halluc_eval --config "$EVAL_CONFIG" evaluate \
  --adapter "$ADAPTER" --dataset "$DATASET" --split "${EVAL_SPLIT:-val}" "$@"
