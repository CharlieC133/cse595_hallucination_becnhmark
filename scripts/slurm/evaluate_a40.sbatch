#!/bin/bash
#SBATCH --job-name=halluc-eval-rag
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval-rag-%j.out
#SBATCH --error=logs/eval-rag-%j.err
set -euo pipefail

cd "$HOME/cse595_hallucination_becnhmark"
module load python/3.11.5
source .venv-gl/bin/activate
export RAG_INDEX_DIR=$HOME/llm-hallucination-mitigation/data/corpus/bm25_index

python -m halluc_eval --config configs/great_lakes_a40.yaml evaluate \
  --adapter "${ADAPTER:-methods/rag_bm25.py}" --dataset "${DATASET:-popqa}" --split "${SPLIT:-val}" ${FINAL_FLAG:-}
