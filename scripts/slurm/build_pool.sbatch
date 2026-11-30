#!/bin/bash
#SBATCH --job-name=halluc-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail

: "${EVAL_CONFIG:?Set EVAL_CONFIG to the reviewed YAML configuration}"
: "${ADAPTER:?Set ADAPTER to the frozen base model adapter module}"
POOL_STAGE="${POOL_STAGE:-qa}"
if [[ "$POOL_STAGE" != qa ]]; then
  echo "Only the QA pool stage is active." >&2
  exit 2
fi
cd "${SLURM_SUBMIT_DIR:?}"
PYTHON="${HALLUC_EVAL_PYTHON:-python}"
"$PYTHON" -m halluc_eval --config "$EVAL_CONFIG" preflight --gpu
"$PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "A CUDA GPU with native bf16 support is required; do not silently change the protocol")'
"$PYTHON" -m halluc_eval --config "$EVAL_CONFIG" build-pool \
  --adapter "$ADAPTER" --stage "$POOL_STAGE" "$@"
