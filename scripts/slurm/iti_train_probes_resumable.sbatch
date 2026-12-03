#!/bin/bash

#SBATCH --job-name=iti-probes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -eo pipefail

cd "$HOME/cse595_hallucination_becnhmark"

module load python/3.11.5

source .venv-gl/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

flock -n results/iti_training/probes/probes_100.lock python -u scripts/iti_train_probes_resumable.py "$@"
