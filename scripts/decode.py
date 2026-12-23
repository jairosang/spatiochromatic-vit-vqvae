"""Decode every finished run: its codebook swatches and its reconstructions of the test images.

Run from the repository root (on the cluster: sbatch scripts/decode.sbatch):
    python scripts/decode.py --images figure_images/test_images

For every checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/final.pt it writes, overwriting:
    results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/swatches.png         the grid filled with code i, decoded
    results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/reconstructions.png  original | reconstruction per image

Decodes in batches of at most 16: on the Mac GPU (MPS), batches of 27 or more come out wrong
without an error (ideas.md, finding 2).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.colour_spaces import COLOUR_SPACES, parse_colour_pair
from src.dataloader import IMAGE_EXTENSIONS, denormalise, preprocess, to_float
from src.runs import Run, find_runs
from src.vit_vqvae import ViTVQVAE

BATCH = 16


def in_batches(fn, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([fn(x[i : i + BATCH]).cpu() for i in range(0, len(x), BATCH)])


def for_display(images: torch.Tensor, space: str) -> torch.Tensor:
    """Model-space images in [-1, 1] -> RGB in [0, 1], (B, H, W, C) for imshow."""
    images = denormalise(images)
    to_rgb = COLOUR_SPACES[space].to_rgb
    if to_rgb is not None:
        images = to_rgb(images)
    return images.clamp(0, 1).permute(0, 2, 3, 1)


def load_model(run: Run, checkpoints: Path, device: torch.device) -> ViTVQVAE:
    checkpoint = torch.load(checkpoints / run.subpath / "final.pt", map_location="cpu")
    model = ViTVQVAE(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def decode_swatches(model: ViTVQVAE) -> torch.Tensor:
    """(K, C, H, W) in [-1, 1], on the CPU: the whole latent grid filled with code i, decoded."""
    K, g = model.num_codes, model.grid_size
    grid = torch.arange(K).view(K, 1, 1).expand(K, g, g).to(next(model.parameters()).device)
    return in_batches(model.decode_from_indices, grid)


@torch.no_grad()
def decode_run(run: Run, checkpoints: Path, results: Path, image_paths: list[Path], device: torch.device) -> Path:
    model = load_model(run, checkpoints, device)
    in_space, out_space = parse_colour_pair(run.colour)
    out_dir = results / run.subpath
    out_dir.mkdir(parents=True, exist_ok=True)

    K = model.num_codes
    swatches = for_display(decode_swatches(model), out_space)
    usage = model.quantizer.usage.cpu()
    fig, axes = plt.subplots(1, K, figsize=(1.6 * K, 2.4), squeeze=False, layout="constrained")
    for i, ax in enumerate(axes[0]):
        ax.imshow(swatches[i])
        ax.set_title(f"code {i}\nuse {usage[i]:.0f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(str(run.subpath))
    fig.savefig(out_dir / "swatches.png", dpi=150)
    plt.close(fig)

    # Reconstructions, with the same 256 resize + 224 centre crop as training.
    originals = [to_float(Image.open(p).convert("RGB")) for p in image_paths]
    inputs = torch.stack([preprocess(x, COLOUR_SPACES[in_space].to_space) for x in originals])
    targets = torch.stack([preprocess(x, COLOUR_SPACES[out_space].to_space) for x in originals])
    recons = in_batches(lambda x: model(x.to(device))["reconstruction"], inputs)
    fig, axes = plt.subplots(len(image_paths), 2, figsize=(6, 3 * len(image_paths)), squeeze=False, layout="constrained")
    for row, (path, target, recon, shown_target, shown_recon) in enumerate(
        zip(image_paths, targets, recons, for_display(targets, out_space), for_display(recons, out_space))
    ):
        axes[row, 0].imshow(shown_target)
        axes[row, 0].set_title(path.stem, fontsize=8)
        axes[row, 1].imshow(shown_recon)
        axes[row, 1].set_title(f"reconstruction (mse {F.mse_loss(recon, target).item():.4f})", fontsize=8)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(str(run.subpath))
    fig.savefig(out_dir / "reconstructions.png", dpi=150)
    plt.close(fig)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--images", type=Path, default=Path("figure_images/test_images"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.images.is_dir():
        sys.exit(f"image folder {args.images} not found: pass --images <folder> (where select_images.py --count N put test_images/)")
    image_paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        sys.exit(f"no images in {args.images}")
    runs = find_runs(args.checkpoints)
    if not runs:
        sys.exit(f"no runs (<colour>/e<N>x<M>k/k<K>/seed<S>/final.pt) under {args.checkpoints}")

    print(f"{len(runs)} runs, {len(image_paths)} images, on {args.device}", flush=True)
    for run in runs:
        out_dir = decode_run(run, args.checkpoints, args.results, image_paths, torch.device(args.device))
        print(f"{run.subpath} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
