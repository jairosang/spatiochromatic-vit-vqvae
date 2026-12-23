"""Train the ViT-VQ-VAE on ImageNet, printing the wall time of every epoch.

Run from the repository root:
    python scripts/train.py --data-root ~/data/imagenet --k 32 --seed 1 --colour rgb2rgb --epochs 90

Only the settings that vary between runs (K, seed, colour pair, training length) are
arguments. Everything else matches the CNN baseline (DecomposeNet, stride 2).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Make the repo root importable so `src.…` resolves when run as `python scripts/train.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dataloader import ImageData
from src.runs import run_dir
from src.vit_vqvae import ViTVQVAE

# Training budget: the CNN baseline's, 90 epochs of 100,000 random images (Akbarinia et al. 2020,
# Section 3; the DecomposeNet code defaults of 30 x 50,000 are not what the paper ran). Batch 32, lr 2e-4.
EPOCHS = 90
EPOCH_SAMPLES = 100_000
BATCH_SIZE = 32
LR = 2e-4
# One data-loading worker per CPU that Slurm gave the job (--cpus-per-task).
NUM_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def parse_args() -> argparse.Namespace:
    """The settings that vary between runs, plus where the data lives."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="folder containing train/<class>/*.JPEG")
    parser.add_argument("--k", type=int, default=32, help="codebook size: 6, 8, 11, 16 or 32")
    parser.add_argument("--seed", type=int, default=1, help="random seed (3 per configuration)")
    parser.add_argument("--colour", default="rgb2rgb", help="rgb2rgb, rgb2ycbcr, ycbcr2rgb or ycbcr2ycbcr")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"epochs of {EPOCH_SAMPLES:,} images (baseline: 90)")
    return parser.parse_args()


def train_one_epoch(model, loader, optimizer, scheduler, device) -> dict:
    """One pass over the epoch's images. Loss = MSE(reconstruction, target) + VQ loss.

    Returns the metrics of the last batch.
    """
    model.train()
    for images_in, images_out, _labels in loader:
        images_in = images_in.to(device, non_blocking=True)
        images_out = images_out.to(device, non_blocking=True)   # target: may be another colour space

        prediction = model(images_in)
        mse = F.mse_loss(prediction["reconstruction"], images_out)
        loss = mse + prediction["vq_loss"]   # vq_loss = codebook loss + beta * commitment loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()   # stepped per batch

    return {"loss": loss.item(), "mse": mse.item(), "perplexity": prediction["perplexity"].item()}


def save_atomically(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename, so a job killed mid-save never leaves a broken file."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True   # faster fp32 matmuls on A100
    device = torch.device("cuda")

    # Model, sized to match the CNN baseline at the same 56 x 56 grid:
    # P = 4 gives the baseline's stride-2 grid, embed 96 with 3 + 3 blocks gives
    # ~1.3M parameters (baseline 1.2M).
    model_args = dict(
        patch_size=4,
        num_codes=args.k,
        embed_dim=96,
        encoder_depth=3,
        decoder_depth=3,
        num_heads=4,
        code_dim=128,            # baseline code vector length (kl = hidden = 128)
        commitment_beta=0.5,     # baseline commit_coef
        dead_code_threshold=0,   # no dead-code restarts, as in the baseline
    )
    model = ViTVQVAE(**model_args).to(device)

    # Data: ImageNet train only, a fresh random EPOCH_SAMPLES images each epoch.
    data = ImageData(
        "imagenet", root=args.data_root, colour=args.colour, batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS, max_epoch_samples=EPOCH_SAMPLES, with_val=False,
    )
    loader = data.train_loader

    # AdamW with one epoch of linear warmup, then cosine decay to 0 (proposal, Optimization).
    steps_per_epoch = len(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / steps_per_epoch, total_iters=steps_per_epoch)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(args.epochs - 1) * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[steps_per_epoch])

    # The epoch count is part of the name, so runs of different lengths never resume from
    # (or overwrite) each other's checkpoints.
    run_name = f"p4_k{args.k}_{args.colour}_e{args.epochs}_seed{args.seed}"
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{run_name} | {torch.cuda.get_device_name()} | {n_params:,} params "
        f"| grid {model.grid_size}x{model.grid_size} | compression {model.bit_compression_ratio():.1f}",
        flush=True,
    )

    # Every file of the run goes in checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/.
    checkpoint_dir = REPO_ROOT / "checkpoints"
    run_folder = run_dir(checkpoint_dir, args.colour, args.epochs, EPOCH_SAMPLES, args.k, args.seed)
    run_folder.mkdir(parents=True, exist_ok=True)

    # Slurm writes the log to checkpoints/slurm-<jobid>.out (the sbatch file can't know the run's
    # folder). Move it into the run's folder: a rename on the same filesystem, so Slurm keeps
    # writing to it.
    log = checkpoint_dir / f"slurm-{os.environ.get('SLURM_JOB_ID')}.out"
    if log.exists():
        os.replace(log, run_folder / log.name)
        print(f"log moved to {run_folder / log.name}", flush=True)

    # Slurm stops the job at its time limit, so the full training state is saved after
    # every epoch. Resubmitting the same command continues from the last finished epoch.
    resume_path = run_folder / "last.pt"
    first_epoch = 0
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        first_epoch = state["epoch"] + 1
        print(f"resumed from {resume_path}: continuing at epoch {first_epoch}", flush=True)

    # Time every epoch. synchronize() makes sure the GPU has finished before the clock stops.
    start = time.perf_counter()
    for epoch in range(first_epoch, args.epochs):
        epoch_start = time.perf_counter()
        metrics = train_one_epoch(model, loader, optimizer, scheduler, device)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - epoch_start
        print(
            f"epoch {epoch}: {seconds / 60:.1f} min ({EPOCH_SAMPLES / seconds:.0f} img/s), "
            f"total {(time.perf_counter() - start) / 3600:.2f} h | last batch: loss {metrics['loss']:.4f} "
            f"mse {metrics['mse']:.4f} perplexity {metrics['perplexity']:.1f}/{args.k}",
            flush=True,
        )
        save_atomically({
            "model_args": model_args, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "epoch_samples": EPOCH_SAMPLES, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        }, resume_path)

    # Save the weights with the model arguments, so a notebook can rebuild the model:
    #   checkpoint = torch.load(path); model = ViTVQVAE(**checkpoint["model_args"])
    #   model.load_state_dict(checkpoint["state_dict"])
    checkpoint_path = run_folder / "final.pt"
    save_atomically({"model_args": model_args, "state_dict": model.state_dict(),
                     "epochs": args.epochs, "epoch_samples": EPOCH_SAMPLES}, checkpoint_path)
    print(f"saved {checkpoint_path}")


if __name__ == "__main__":
    main()
