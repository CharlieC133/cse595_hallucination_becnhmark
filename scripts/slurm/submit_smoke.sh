#!/bin/bash
set -euo pipefail

: "${GL_ACCOUNT:?Set GL_ACCOUNT to your Slurm account}"
: "${GL_GPU_PARTITION:?Set GL_GPU_PARTITION to your approved native-bf16 GPU partition}"
: "${GL_WALLTIME:?Set GL_WALLTIME to the allowed per-job time limit}"
export HALLUC_EVAL_PYTHON="${HALLUC_EVAL_PYTHON:-$(command -v python)}"
if [[ ! -f configs/great_lakes_smoke.yaml || ! -f scripts/slurm/smoke.sbatch ]]; then
  echo "Run this script from the repository root." >&2
  exit 2
fi
"$HALLUC_EVAL_PYTHON" -m halluc_eval --config configs/great_lakes_smoke.yaml verify-splits
mkdir -p results/gl_qa_smoke/slurm
options=(--account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" --time="$GL_WALLTIME")
array_id=$(sbatch --parsable "${options[@]}" \
  --output=results/gl_qa_smoke/slurm/evaluate-%A_%a.out scripts/slurm/smoke.sbatch)
array_id="${array_id%%;*}"
if [[ ! "$array_id" =~ ^[0-9]+$ ]]; then
  echo "Unexpected Slurm array submission response: $array_id" >&2
  exit 2
fi
echo "Submitted smoke array: $array_id (six QA tasks, one running at a time)"
diagnostic_id=$(sbatch --parsable "${options[@]}" --dependency="afterok:$array_id" \
  --kill-on-invalid-dep=yes --output=results/gl_qa_smoke/slurm/diagnostics-%j.out \
  scripts/slurm/smoke_diagnostics.sbatch)
echo "Submitted dependent diagnostics: $diagnostic_id"
echo "If the array fails, diagnostics will not run. Inspect sacct and results/gl_qa_smoke/slurm."
