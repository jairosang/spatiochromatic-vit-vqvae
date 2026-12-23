# Scripts

Everything here runs on the cluster through Slurm. **Submit every job from the repository root**: the scripts use paths relative to it (`scripts/…`, `checkpoints/`).

| File | What it does |
|------|--------------|
| `download_imagenet.py` / `.sbatch` | Downloads the ImageNet-1K train split from Hugging Face as JPEG folders |
| `train.py` / `train_imagenet_p4.sbatch` | Trains the patch-size-4 ViT-VQ-VAE on ImageNet |
| `decode.py` / `decode.sbatch` | Decodes every finished run: codebook swatches and reconstructions of the test images |
| `swatch_shapes.py` | The shapes inside each swatch: minus its mean colour, amplified (`results/…/swatch_shapes.png`) |
| `move_checkpoints.py` | One-off: moves the old flat `checkpoints/` files into the per-run folders |
| `select_images.py` | Picks the ImageNet val images for the CNN vs ViT figure (and the decode job's test images) |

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
| `--epochs` | epochs of 100,000 images (the baseline used 90) | 90 |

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

- each epoch is a fresh random 100,000 images from the train split (`--epochs` sets how many): 90 epochs, 9M images in all, as in the CNN baseline paper (Akbarinia et al. 2020, Section 3). The DecomposeNet code's defaults (30 epochs of 50,000) are not what the paper ran
- batch size 32, AdamW at lr 2e-4, 1 epoch of linear warmup and then cosine decay to 0
- 224×224 input, patch size 4 (a 56×56 grid of codes), embed dim 96, 3 + 3 transformer blocks, 4 heads, code dim 128, commitment β 0.5 (about 1.3M parameters)

Slurm resources (1 GPU, 16 CPUs, 64 GB, 12 h) are set in the `#SBATCH` lines of the `.sbatch` file.

## Outputs

Every run has its own folder, `checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/`, for example `checkpoints/rgb2rgb/e90x100k/k8/seed1/` (90 epochs of 100,000 images). Runs from before the switch to 100,000-image epochs are the `e30x50k` and `e60x50k` folders:

| File | Contents |
|------|----------|
| `final.pt` | Final weights and model arguments, written when training finishes |
| `last.pt` | Full training state of the last finished epoch, with optimizer and scheduler (used for resuming) |
| `slurm-<jobid>.out` | Log: one line per epoch with time, img/s, loss, MSE and codebook perplexity. A resumed run has one log per job |

Slurm starts each log as `checkpoints/slurm-<jobid>.out`, and `train.py` moves it into the run's folder as soon as it starts. The log's first line still names the run, `p4_k8_rgb2rgb_e60_seed1`.

Follow a running job with `tail -f checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/slurm-<jobid>.out`, and list your jobs with `squeue --me`.

### Loading a trained model

```python
import torch
from src.vit_vqvae import ViTVQVAE

checkpoint = torch.load("checkpoints/rgb2rgb/e90x100k/k8/seed1/final.pt", map_location="cpu")
model = ViTVQVAE(**checkpoint["model_args"])
model.load_state_dict(checkpoint["state_dict"])
```

## Time limit and resuming

An epoch of 100,000 images takes about 17 min on an A100, so a 12 h job finishes about 42 epochs and a 90-epoch run (about 25 h) needs 3 jobs. When a job is stopped, **submit exactly the same command again**: it loads the run's `last.pt` and continues from the last finished epoch.

To queue all 3 jobs at once, chain them: each starts when the one before it ends, for whatever reason. A job that starts after the run has finished just saves `final.pt` again and exits.

```bash
args="--k 32 --seed 1 --colour rgb2rgb"
j=$(sbatch --parsable scripts/train_imagenet_p4.sbatch $args)
j=$(sbatch --parsable --dependency=afterany:$j scripts/train_imagenet_p4.sbatch $args)
sbatch --dependency=afterany:$j scripts/train_imagenet_p4.sbatch $args
```

This means that whenever a run's `last.pt` file exists, the run continues from it instead of starting over. Delete (or rename) the run's folder `checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/` before:

- re-running a configuration from scratch, or
- running after a change to the training settings in `train.py` (learning rate, model size). The epoch count and epoch size are part of the folder, so changing `--epochs` or `EPOCH_SAMPLES` starts a new run by itself. The saved scheduler and optimizer would otherwise carry the old settings into the new run.

## Decoding all runs

`decode.py` decodes every run that has a `final.pt`, and writes into the same tree under `results/`, overwriting:

| File | Contents |
|------|----------|
| `results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/swatches.png` | The 56×56 grid filled with code i and decoded, one panel per code, with its use count |
| `results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/reconstructions.png` | Each test image beside its reconstruction, with the MSE |

```bash
mkdir -p results                 # once: Slurm writes the log there
sbatch scripts/decode.sbatch     # test images from figure_images/test_images (select_images.py --count N)
```

It takes `--images <folder>` for other images. It needs `matplotlib` in the venv (`"$HOME/venvs/vit-vqvae/bin/pip" install matplotlib`). Copy the results to your laptop with `rsync -av <cluster>:<repo>/results/ results/`.

It decodes in batches of at most 16, so it also runs correctly on a Mac (`python scripts/decode.py --device mps`). On the Mac GPU, batches of 27 or more come out wrong without an error.

## Moving old checkpoints (once)

Runs trained before the per-run folders sit flat in `checkpoints/` (`p4_k32_rgb2rgb_e60_seed3.pt`, `..._last.pt`, `slurm-<jobid>.out`; names without `_e<N>` are 30-epoch runs). Move them, with no training job running (`squeue --me`):

```bash
python scripts/move_checkpoints.py           # shows what would move
python scripts/move_checkpoints.py --apply   # moves it
```

It never overwrites a file, and leaves anything it doesn't recognise in place.

Runs already moved into the earlier tree without the epoch size (`checkpoints/rgb2rgb/e30/…`, `e60/…`) all used 50,000-image epochs. Rename their folders, in `checkpoints/` and `results/`:

```bash
for root in checkpoints results; do for e in 30 60; do
  for d in "$root"/*/e$e; do [ -d "$d" ] && [ ! -e "${d}x50k" ] && mv "$d" "${d}x50k"; done
done; done
```
