#!/bin/bash
#SBATCH --job-name=vit-decode
#SBATCH --partition=gpu
#SBATCH --account=students
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%j.out
# Decode every finished run into results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/ (swatches.png,
# reconstructions.png). Submit from the repository root; arguments go to scripts/decode.py:
#   mkdir -p results    # once: Slurm opens the log before the script runs
#   sbatch scripts/decode.sbatch                         # images from figure_images/test_images
#   sbatch scripts/decode.sbatch --images path/to/images
# Needs matplotlib in the venv:  "$HOME/venvs/vit-vqvae/bin/pip" install matplotlib
set -euo pipefail

PYTHON="${VENV:-$HOME/venvs/vit-vqvae}/bin/python"
"$PYTHON" -u scripts/decode.py "$@"
