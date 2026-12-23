#!/bin/bash
#SBATCH --job-name=vit-p4
#SBATCH --partition=gpu
#SBATCH --account=students
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=checkpoints/slurm-%j.out
# Submit from the repository root; arguments go to scripts/train.py, e.g.
#   sbatch scripts/train_imagenet_p4.sbatch --k 32 --seed 1 --colour rgb2rgb
# If the job hits its time limit, submit the same command again: it resumes from the
# last finished epoch (checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/last.pt).
#
# Python: a personal environment made once with  hpc-venv "$HOME/venvs/vit-vqvae"
# (it inherits the cluster's shared PyTorch). As the cluster guide says for batch jobs,
# its python is called directly, with -u so output reaches the log straight away.
set -euo pipefail

PYTHON="${VENV:-$HOME/venvs/vit-vqvae}/bin/python"
"$PYTHON" -u scripts/train.py --data-root "${DATA:-$HOME/data/imagenet}" "$@"
