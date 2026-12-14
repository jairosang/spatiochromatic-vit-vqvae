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
set -euo pipefail

source venv/bin/activate
python scripts/train.py --data-root "${DATA:-$HOME/data/imagenet}" "$@"
