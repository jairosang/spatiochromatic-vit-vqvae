#!/bin/bash
#SBATCH --job-name=imagenet-download
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=imagenet-download-%j.out
# CPU-only download: no --gres, so the GPU stays free for training.
# If the cluster has a CPU partition (check `sinfo`), use it instead of gpu.
# Submit from the repository root: sbatch scripts/download_imagenet.sbatch
set -euo pipefail

source venv/bin/activate
python scripts/download_imagenet.py --out-root "$HOME/data/imagenet" "$@"
