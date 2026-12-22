# Scripts

Everything here runs on the cluster through Slurm. **Submit every job from the repository root**: the scripts use paths relative to it (`scripts/…`, `checkpoints/`).

| File | What it does |
|------|--------------|
| `download_imagenet.py` / `.sbatch` | Downloads the ImageNet-1K train split from Hugging Face as JPEG folders |
| `train.py` / `train_imagenet_p4.sbatch` | Trains the patch-size-4 ViT-VQ-VAE on ImageNet |

## One-time setup

1. **Python environment.** Training uses a personal venv built on the cluster's shared PyTorch:

   ```bash
   hpc-venv "$HOME/venvs/vit-vqvae"
   "$HOME/venvs/vit-vqvae/bin/pip" install einops datasets
   ```

   Training needs only `einops` on top of the cluster's `torch` and `torchvision`. The download needs `datasets`. Don't install `requirements.txt` here: it pins its own `torch` (and Mac-only packages), which would replace the cluster's build.

2. **Hugging Face access.** ImageNet-1K (`ILSVRC/imagenet-1k`) is gated. Accept its terms on the Hugging Face website, then run `hf auth login` on the cluster.

3. **Download ImageNet** (about 140 GB, CPU only, up to 24 h):

   ```bash
   sbatch scripts/download_imagenet.sbatch --limit 100   # dry run: 100 images
   sbatch scripts/download_imagenet.sbatch               # full train split
   ```

   This writes `~/data/imagenet/train/<0000–0999>/*.JPEG`, with the folders in the standard class order. The log goes to `imagenet-download-<jobid>.out` in the repo root. If the job is interrupted, submit it again: files already on disk are skipped.

   > Note: `download_imagenet.sbatch` activates `venv/` in the repo, not `~/venvs/vit-vqvae`. Make sure that venv exists, or change the line to match.

## Training

```bash
sbatch scripts/train_imagenet_p4.sbatch --k 8 --seed 1 --colour rgb2rgb
```

Arguments after the `.sbatch` file are passed to `train.py`:

| Argument | Values | Default |
|----------|--------|---------|
| `--k` | codebook size: 6, 8, 11, 16 or 32 | 32 |
| `--seed` | random seed (3 per configuration) | 1 |
| `--colour` | `rgb2rgb`, `rgb2ycbcr`, `ycbcr2rgb`, `ycbcr2ycbcr` (input space → target space) | `rgb2rgb` |
| `--epochs` | epochs of 50,000 images (the baseline used 30) | 60 |

Environment variables override where the job looks for the venv and the data:

```bash
VENV=/path/to/venv DATA=/path/to/imagenet sbatch scripts/train_imagenet_p4.sbatch --k 8
```

### Several runs at once

```bash
# 3 seeds of one configuration
for s in 1 2 3; do sbatch scripts/train_imagenet_p4.sbatch --k 8 --seed $s; done

# every K, every seed, RGB → RGB
for k in 6 8 11 16 32; do
  for s in 1 2 3; do
    sbatch scripts/train_imagenet_p4.sbatch --k $k --seed $s --colour rgb2rgb
  done
done
```

### Fixed settings

Everything else is a constant at the top of `train.py`, so it is the same for every run:

- each epoch is a fresh random 50,000 images from the train split (`--epochs` sets how many)
- batch size 32, AdamW at lr 2e-4, 1 epoch of linear warmup and then cosine decay to 0
- 224×224 input, patch size 4 (a 56×56 grid of codes), embed dim 96, 3 + 3 transformer blocks, 4 heads, code dim 128, commitment β 0.5 (about 1.3M parameters)

Slurm resources (1 GPU, 16 CPUs, 64 GB, 12 h) are set in the `#SBATCH` lines of the `.sbatch` file.

## Outputs

Each run is named `p4_k<K>_<colour>_e<epochs>_seed<seed>`, for example `p4_k8_rgb2rgb_e60_seed1`. Runs from before the epoch count was added to the name (`p4_k8_rgb2rgb_seed1`) trained for 30 epochs.

| File | Contents |
|------|----------|
| `checkpoints/slurm-<jobid>.out` | Log: one line per epoch with time, img/s, loss, MSE and codebook perplexity |
| `checkpoints/<run>/epoch_<NNN>.pt` | Weights and model arguments after `NNN` finished epochs (the log's `epoch NNN-1` line), one file per epoch |
| `checkpoints/<run>/last.pt` | Full training state of the last finished epoch, with optimizer and scheduler (used for resuming) |
| `checkpoints/<run>/final.pt` | Final weights and model arguments, written when training finishes |

Each epoch snapshot is about 5.3 MB and `last.pt` about 16 MB, so a 90-epoch run takes about 0.5 GB.

Runs started before the per-run folders keep their files at `checkpoints/<run>_last.pt` and `checkpoints/<run>.pt`; resuming one of them still works.

Follow a running job with `tail -f checkpoints/slurm-<jobid>.out`, and list your jobs with `squeue --me`.

### Loading a trained model

```python
import torch
from src.vit_vqvae import ViTVQVAE

checkpoint = torch.load("checkpoints/p4_k8_rgb2rgb_e60_seed1/final.pt", map_location="cpu")  # or epoch_030.pt, …
model = ViTVQVAE(**checkpoint["model_args"])
model.load_state_dict(checkpoint["state_dict"])
```

## Time limit and resuming

An epoch takes about 8.5 min on an A100, so 60 epochs (about 8.5 h) fit in the 12 h job limit, and 120 epochs (about 17 h) do not. When a job is stopped, **submit exactly the same command again**: it loads `checkpoints/<run>/last.pt` and continues from the last finished epoch.

This means that whenever a run's `last.pt` file exists, the run continues from it instead of starting over. Delete (or rename) the run's folder `checkpoints/<run>/` before:

- re-running a configuration from scratch, or
- running after a change to the training settings in `train.py` (learning rate, model size). The epoch count is in the run name, so changing `--epochs` starts a new run by itself. The saved scheduler and optimizer would otherwise carry the old settings into the new run.
