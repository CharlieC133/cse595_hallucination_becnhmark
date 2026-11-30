#!/bin/bash
#SBATCH --job-name=halluc-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-5%1
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
PYTHON="${HALLUC_EVAL_PYTHON:?Set HALLUC_EVAL_PYTHON to the activated Python executable}"
index="${SLURM_ARRAY_TASK_ID:?This script requires a Slurm array}"
if [[ ! "$index" =~ ^[0-5]$ ]]; then
  echo "Unexpected smoke array index: $index" >&2
  exit 2
fi
datasets=(popqa truthfulqa)
adapters=(methods/baseline_greedy.py methods/baseline_abstain_prompt.py methods/TEMPLATE_method.py)
dataset="${datasets[index % 2]}"
adapter="${adapters[index / 2]}"
config=configs/great_lakes_smoke.yaml

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
"$PYTHON" -c 'import sys, torch; sys.exit(0 if sys.version_info[:2] == (3, 11) and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "Python 3.11 and a native-bf16 CUDA GPU are required")'
echo "Smoke task $index: $adapter / $dataset / val / limit=20"
"$PYTHON" -m halluc_eval --config "$config" evaluate \
  --adapter "$adapter" --dataset "$dataset" --split val --limit 20
# Matching generation must resume without appending duplicate predictions.
"$PYTHON" -m halluc_eval --config "$config" generate \
  --adapter "$adapter" --dataset "$dataset" --split val --limit 20
