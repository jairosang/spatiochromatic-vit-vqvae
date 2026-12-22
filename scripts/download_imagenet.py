"""Download an ImageNet-1K split from Hugging Face as a folder of JPEGs.

    python scripts/download_imagenet.py --out-root ~/data/imagenet --limit 100   # dry run: 100 images
    python scripts/download_imagenet.py --out-root ~/data/imagenet               # full train split (~140 GB)
    python scripts/download_imagenet.py --out-root ~/data/imagenet --split val   # validation split (50,000 images, ~6.7 GB)

Writes <out-root>/<train or val>/<class index 0000-0999>/<original file name>, the layout
torchvision's ImageFolder (and so scripts/train.py) reads. Folder names are the class
index zero-padded, so ImageFolder's sorted order gives the standard ImageNet-1K labels.

The dataset (ILSVRC/imagenet-1k) is gated: accept its terms on the Hugging Face website
and run `hf auth login` first. Images are streamed and written as downloaded (no
decode/re-encode), so the disk only holds the JPEGs. Re-running skips files that are
already there, so an interrupted download can be restarted.
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

REPO_ID = "ILSVRC/imagenet-1k"
NUM_CLASSES = 1000
SPLITS = {"train": "train", "val": "validation"}   # folder name -> Hugging Face split name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", type=Path, required=True, help="the train/ or val/ folder is created inside it")
    parser.add_argument("--split", choices=list(SPLITS), default="train", help="train (default) or val")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (dry run)")
    return parser.parse_args()


def check_label_order(label_names: list[str]) -> None:
    """Stop unless the dataset uses the standard ImageNet-1K class order (class 0 = tench)."""
    if len(label_names) != NUM_CLASSES or not label_names[0].lower().startswith("tench"):
        sys.exit(f"unexpected labels: {len(label_names)} classes, class 0 = {label_names[0]!r}")
    print(f"labels ok: {len(label_names)} classes, 0 = {label_names[0]!r}, 999 = {label_names[-1]!r}")


def write_image(item: dict, index: int, split_dir: Path) -> bool:
    """Write one image's JPEG bytes into its class folder. Returns False if it was already there."""
    image = item["image"]   # {"bytes": ..., "path": ...} because decoding is turned off
    file_name = Path(image["path"]).name if image.get("path") else f"{index:08d}.JPEG"
    target = split_dir / f"{item['label']:04d}" / file_name
    if target.exists():
        return False

    # Write to a temporary name, then rename: a file that exists is always complete.
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(image["bytes"])
    os.replace(partial, target)
    return True


def main() -> None:
    args = parse_args()
    from datasets import Image, load_dataset   # imported here so --help works without the package

    dataset = load_dataset(REPO_ID, split=SPLITS[args.split], streaming=True)
    check_label_order(dataset.features["label"].names)
    dataset = dataset.cast_column("image", Image(decode=False))   # keep the raw JPEG bytes

    split_dir = args.out_root.expanduser() / args.split
    written = skipped = 0
    for index, item in enumerate(itertools.islice(dataset, args.limit)):
        if write_image(item, index, split_dir):
            written += 1
        else:
            skipped += 1
        if (index + 1) % 10_000 == 0:
            print(f"{index + 1:,} images: {written:,} written, {skipped:,} already present", flush=True)

    print(f"done: {written:,} written, {skipped:,} already present, in {split_dir}", flush=True)
    # Exit straight away: when the stream is stopped early (--limit), its background
    # download threads can otherwise keep Python from shutting down. Every file is
    # already complete on disk at this point.
    os._exit(0)


if __name__ == "__main__":
    main()