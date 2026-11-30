#!/bin/bash
#SBATCH --job-name=halluc-smoke-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
PYTHON="${HALLUC_EVAL_PYTHON:?Set HALLUC_EVAL_PYTHON to the activated Python executable}"
config=configs/great_lakes_smoke.yaml
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
"$PYTHON" -c 'import sys, torch; sys.exit(0 if sys.version_info[:2] == (3, 11) and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "Python 3.11 and a native-bf16 CUDA GPU are required")'
"$PYTHON" -m halluc_eval --config "$config" report \
  --adapters greedy,abstain_prompt,template --datasets popqa,truthfulqa \
  --split val --allow-partial
"$PYTHON" -m halluc_eval --config "$config" oracle-check --dataset popqa --limit 20
"$PYTHON" -m halluc_eval --config "$config" oracle-check --dataset truthfulqa --limit 20
echo "QA smoke commands completed. Inspect scores and judge diagnostics; these are not benchmark results."
