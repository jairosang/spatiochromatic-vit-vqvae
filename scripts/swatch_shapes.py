"""The shapes inside each codebook swatch: the swatch minus its mean colour, amplified.

A swatch (the grid filled with one code, decoded) is almost one flat colour; the spatial
structure on top of it (e.g. the dome in ideas.md, finding 1) is only a few /255. This removes
each swatch's mean colour, averages every patch to one colour (so the patch texture doesn't hide
larger shapes) and amplifies what is left. Grey = no structure.

Run from the repository root:
    python scripts/swatch_shapes.py                  # every run, 8x
    python scripts/swatch_shapes.py --amplify 16

Writes results/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/swatch_shapes.png: swatches on top, shapes below,
each titled with its largest deviation from the mean colour, in /255.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from decode import decode_swatches, for_display, load_model, plt   # scripts/decode.py (same folder)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.colour_spaces import parse_colour_pair
from src.runs import find_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--amplify", type=float, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    runs = find_runs(args.checkpoints)
    if not runs:
        sys.exit(f"no runs (<colour>/e<N>x<M>k/k<K>/seed<S>/final.pt) under {args.checkpoints}")

    for run in runs:
        model = load_model(run, args.checkpoints, torch.device(args.device))
        swatches = for_display(decode_swatches(model), parse_colour_pair(run.colour)[1])   # (K, H, W, C) RGB [0, 1]
        tokens = F.avg_pool2d(swatches.permute(0, 3, 1, 2), model.patch_size).permute(0, 2, 3, 1)   # (K, g, g, C)
        structure = tokens - tokens.mean((1, 2), keepdim=True)
        shapes = (0.5 + args.amplify * structure).clamp(0, 1)

        K = model.num_codes
        fig, axes = plt.subplots(2, K, figsize=(1.6 * K, 4.4), squeeze=False, layout="constrained")
        for i in range(K):
            axes[0, i].imshow(swatches[i])
            axes[0, i].set_title(f"code {i}", fontsize=9)
            axes[1, i].imshow(shapes[i])
            axes[1, i].set_title(f"±{structure[i].abs().max() * 255:.0f}/255", fontsize=9)
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(f"{run.subpath}: swatches (top), minus their mean colour x{args.amplify:g} (bottom)")
        out = args.results / run.subpath / "swatch_shapes.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"{run.subpath} -> {out}", flush=True)


if __name__ == "__main__":
    main()
