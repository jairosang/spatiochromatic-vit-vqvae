"""One-off: move the old flat checkpoints into checkpoints/<colour>/e<epochs>x50k/k<K>/seed<seed>/.

Run once on the cluster, from the repository root, when `squeue --me` shows no training job:
    python scripts/move_checkpoints.py           # shows what would move
    python scripts/move_checkpoints.py --apply   # moves it

    <run>.pt          -> <folder>/final.pt
    <run>_last.pt     -> <folder>/last.pt
    slurm-<id>.out    -> <folder>/slurm-<id>.out   (the run is the log's first word)

Names without an epoch count (p4_k8_rgb2rgb_seed1) are the 30-epoch runs; every flat-named run
used 50k-image epochs. Never overwrites a file; anything it doesn't recognise stays where it is.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runs import parse_flat_name


def destination(root: Path, path: Path) -> Path | None:
    if path.suffix == ".pt":
        name = path.stem
        target = "final.pt"
        if name.endswith("_last"):
            name, target = name[: -len("_last")], "last.pt"
    elif path.name.startswith("slurm-") and path.suffix == ".out":
        first_line = path.read_text(errors="replace").split("\n", 1)[0]
        name, target = first_line.split(" | ")[0].strip(), path.name
    else:
        return None
    run = parse_flat_name(name)
    return None if run is None else root / run.subpath / target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--apply", action="store_true", help="move the files (default: only show)")
    args = parser.parse_args()

    moves, skipped = [], []
    for path in sorted(p for p in args.root.iterdir() if p.is_file()):
        target = destination(args.root, path)
        if target is None:
            skipped.append(path.name)
        elif target.exists():
            sys.exit(f"{target} already exists (from {path}); nothing moved")
        else:
            moves.append((path, target))

    for source, target in moves:
        print(f"{source} -> {target}")
    if skipped:
        print(f"left in place: {', '.join(skipped)}")
    finals = {t for _, t in moves if t.name == "final.pt"}
    for _, target in moves:
        final = target.with_name("final.pt")
        if target.name == "last.pt" and final not in finals and not final.exists():
            print(f"warning: {target.parent} has no final weights (unfinished, or still training)")

    if not args.apply:
        print(f"dry run: nothing moved. Add --apply to move {len(moves)} files.")
        return
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
    print(f"moved {len(moves)} files")


if __name__ == "__main__":
    main()
