"""Pick ImageNet images for the CNN vs ViT comparison figure.

Each figure row shows one image attribute where the ViT-VQ-VAE (global self-attention)
or the CNN VQ-VAE (local convolution) is expected to behave differently. For every row
this script scores the images of a few hand-picked ImageNet classes with a simple,
measurable image statistic, keeps the best candidates, and draws a contact sheet so you
can choose the final image by eye.

    python scripts/select_figure_images.py --data-root ~/data/imagenet --split val
    python scripts/select_figure_images.py --data-root ~/data/imagenet --split train --max-per-class 200

Use the val split for the figure: the models never trained on it. Class folders may be
named by WordNet id (n01440764, the usual val layout) or by class index (0000-0999, the
layout scripts/download_imagenet.py writes).

Writes into --out (default figure_images/):
    candidates.csv      every scored image, all statistics, ranked per row
    sheet_<row>.jpg     the top candidates of each row, as the model sees them (224 crop)
    selection.json      one image per row (the top-ranked one); edit it to change a pick
    test_images/        with --count N: copies of the N best images, spread over the rows
                        (top pick of every row first, then the next best of each in turn)

Statistics are computed on the same 256-resize + 224 centre crop the models see.
Needs only numpy and Pillow.
"""
import argparse
import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMAGE_SIZE = 224
RESIZE = 256
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Figure rows: attribute, expected behaviour, candidate classes (ImageNet-1K index)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    key: str
    title: str
    favours: str            # "ViT" or "CNN": the architecture expected to do better
    classes: dict           # {class index: name}
    score: str              # name of the statistic used to rank (see image_statistics)


ROWS = [
    Row("uniform_regions", "Large uniform regions", "ViT",
        {978: "seashore", 970: "alp", 977: "sandbar", 975: "lakeside", 701: "parachute", 404: "airliner"},
        "uniform_score"),
    Row("illuminant_cast", "Global illuminant colour cast", "ViT",
        {973: "coral reef", 983: "scuba diver", 107: "jellyfish", 980: "volcano", 819: "stage", 974: "geyser"},
        "cast_score"),
    Row("large_focal_colour", "Large object in one basic colour", "ViT",
        {779: "school bus", 555: "fire engine", 625: "lifeboat", 468: "cab", 948: "Granny Smith", 951: "lemon"},
        "focal_score"),
    Row("global_shape", "Identity carried by global shape", "ViT",
        {405: "airship", 417: "balloon", 879: "umbrella", 919: "street sign", 920: "traffic light", 895: "warplane"},
        "shape_score"),
    Row("fine_texture", "Fine periodic texture", "CNN",
        {599: "honeycomb", 490: "chain mail", 489: "chainlink fence", 904: "window screen", 340: "zebra", 109: "brain coral"},
        "texture_score"),
    Row("thin_structures", "Thin structures and small detail", "CNN",
        {815: "spider web", 839: "suspension bridge", 716: "picket fence", 984: "rapeseed", 985: "daisy"},
        "thin_score"),
    Row("smooth_gradients", "Smooth gradients across patch borders", "CNN",
        {971: "bubble", 417: "balloon", 404: "airliner", 978: "seashore", 701: "parachute"},
        "ramp_score"),
]

# Approximate sRGB focal colours of the chromatic basic colour terms. Used only to name
# and score an image's dominant colour, not as a model of human colour categories.
FOCAL_SRGB = {
    "red": (200, 30, 40), "orange": (240, 130, 20), "yellow": (245, 220, 30),
    "green": (40, 150, 60), "blue": (30, 80, 190), "purple": (120, 50, 150),
    "pink": (240, 150, 180), "brown": (120, 70, 30),
}


# ---------------------------------------------------------------------------
# Image loading, matching the training transform (resize short side 256, crop 224)
# ---------------------------------------------------------------------------
def load_crop(path: Path) -> np.ndarray:
    """Image file -> (224, 224, 3) float RGB in [0, 1]."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = RESIZE / min(w, h)
    image = image.resize((max(RESIZE, round(w * scale)), max(RESIZE, round(h * scale))), Image.BILINEAR)
    w, h = image.size
    left, top = (w - IMAGE_SIZE) // 2, (h - IMAGE_SIZE) // 2
    image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    return np.asarray(image, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Colour and filtering helpers
# ---------------------------------------------------------------------------
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], shape (..., 3) -> CIELAB (D65), shape (..., 3)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124, 0.3576, 0.1805],
                             [0.2126, 0.7152, 0.0722],
                             [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


FOCAL_NAMES = list(FOCAL_SRGB)
FOCAL_LAB = srgb_to_lab(np.array([FOCAL_SRGB[n] for n in FOCAL_NAMES], dtype=np.float32) / 255.0)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """2D Gaussian blur of a (H, W) array in the Fourier domain, with reflected borders."""
    pad = int(np.ceil(3 * sigma))
    padded = np.pad(image, pad, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.rfftfreq(padded.shape[1])[None, :]
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * kernel, s=padded.shape)
    return blurred[pad:-pad, pad:-pad]


def blocks(image: np.ndarray, size: int) -> np.ndarray:
    """(H, W) -> (H/size * W/size, size*size), non-overlapping blocks."""
    h, w = image.shape
    return image.reshape(h // size, size, w // size, size).transpose(0, 2, 1, 3).reshape(-1, size * size)


# Design matrix for fitting a plane a + b*x + c*y to a 16 x 16 block.
_ys, _xs = np.mgrid[0:16, 0:16]
PLANE = np.stack([np.ones(256), _xs.ravel(), _ys.ravel()], 1).astype(np.float64)
PLANE_PINV = np.linalg.pinv(PLANE)


# ---------------------------------------------------------------------------
# Per-image statistics
# ---------------------------------------------------------------------------
def image_statistics(rgb: np.ndarray) -> dict:
    """All statistics for one (224, 224, 3) image in [0, 1]. Scores are higher = better fit."""
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)    # luma, as in YCbCr
    stats = {}

    # Fit a plane to every 16 x 16 block (each spans several 4-pixel patch borders).
    # `rise` is how much the fitted plane changes across the block, `residual` what the
    # plane leaves unexplained (texture, edges, noise).
    b = blocks(y, 16).astype(np.float64)
    coefficients = PLANE_PINV @ b.T                              # (3, blocks): a, slope x, slope y
    rise = 15 * (np.abs(coefficients[1]) + np.abs(coefficients[2]))
    residual = (b - (PLANE @ coefficients).T).std(1)
    colour_range = np.stack([blocks(rgb[..., c], 16).std(1) for c in range(3)], 1).max(1)

    # Uniform regions: share of blocks that are flat in luma and in colour. Many flat
    # blocks = large regions one code should cover without flickering between codes.
    flat = (rise < 0.01) & (residual < 0.008) & (colour_range < 0.012)
    stats["flat_fraction"] = float(flat.mean())
    stats["uniform_score"] = stats["flat_fraction"]

    # Smooth gradients: share of blocks whose luma changes, but almost entirely as a
    # plane (sky near the horizon, lit curved surfaces). These show banding with few
    # codes, and seams if a decoder treats each patch separately.
    ramp = (rise > 0.015) & (rise < 0.25) & (residual < 0.006 + 0.1 * rise)
    stats["ramp_fraction"] = float(ramp.mean())
    stats["ramp_score"] = stats["ramp_fraction"]

    # Frequency bands of luma: fine (< ~2 px), middle, coarse (> ~8 px) structure.
    g1, g4, g16 = gaussian_blur(y, 1), gaussian_blur(y, 4), gaussian_blur(y, 16)
    fine, middle, coarse = y - g1, g1 - g4, g4 - g16
    e_fine, e_mid, e_coarse = (float(np.mean(x ** 2)) for x in (fine, middle, coarse))
    e_total = e_fine + e_mid + e_coarse + 1e-12
    stats["fine_share"] = e_fine / e_total
    stats["coarse_share"] = e_coarse / e_total
    stats["structure_energy"] = e_total

    # Periodicity: highest autocorrelation peak of the fine + middle band away from
    # zero lag. Regular textures (honeycomb, mesh, fences) repeat; most scenes do not.
    detail = y - g4
    detail = detail - detail.mean()
    spectrum = np.abs(np.fft.rfft2(detail)) ** 2
    autocorr = np.fft.irfft2(spectrum, s=detail.shape)
    autocorr = np.fft.fftshift(autocorr / (autocorr[0, 0] + 1e-12))
    cy, cx = np.array(autocorr.shape) // 2
    yy, xx = np.ogrid[:autocorr.shape[0], :autocorr.shape[1]]
    autocorr[(yy - cy) ** 2 + (xx - cx) ** 2 < 4 ** 2] = -1
    stats["periodicity"] = float(autocorr.max())

    # Fine texture: lots of fine-scale energy, ideally periodic.
    detail_level = min(1.0, e_total / 0.01)                  # ignore near-blank images
    stats["texture_score"] = (stats["fine_share"] + e_mid / e_total) * (0.5 + stats["periodicity"]) * detail_level

    # Thin structures: strong, sparse fine-scale edges (threads, cables, petals).
    edges = np.abs(fine) > 0.06
    stats["edge_density"] = float(edges.mean())
    stats["thin_score"] = stats["fine_share"] * np.sqrt(stats["edge_density"]) * detail_level

    # Global shape: one large silhouette on a plain background. Strong edges at a coarse
    # scale (the outline), little fine texture, and a good share of flat background.
    gy, gx = np.gradient(g4)
    outline = np.hypot(gx, gy) > 0.01
    stats["outline_fraction"] = float(outline.mean())
    stats["shape_score"] = min(1.0, stats["outline_fraction"] / 0.1) * (1 - stats["fine_share"]) \
        * np.sqrt(stats["flat_fraction"])

    # Illuminant cast: a colour bias shared by the dark, middle and bright pixels alike.
    # A single coloured object on a neutral background tints only some of them, so the
    # weakest of the three biases (in the shared direction) is the score.
    pixels = rgb.reshape(-1, 3)
    unclipped = pixels.max(1) < 0.98
    pixels, luma = pixels[unclipped], y.ravel()[unclipped]
    def chroma(group):
        mean = group.mean(0)
        return mean / (mean.sum() + 1e-6) - 1 / 3
    if len(luma) > 300:
        low, high = np.quantile(luma, [1 / 3, 2 / 3])
        groups = [luma < low, (luma >= low) & (luma < high), luma >= high]
        tertiles = [chroma(pixels[g]) for g in groups if g.sum() > 50]   # flat images: fewer groups
        overall = chroma(pixels)
        direction = overall / (np.linalg.norm(overall) + 1e-9)
        shared = min(float(np.dot(t, direction)) for t in tertiles)
    else:
        shared = 0.0
    stats["cast_score"] = max(0.0, shared)

    # Dominant basic colour: chromatic pixels (C* > 25) labelled by nearest focal colour.
    lab = srgb_to_lab(rgb).reshape(-1, 3)
    chroma_star = np.hypot(lab[:, 1], lab[:, 2])
    chromatic = chroma_star > 25
    if chromatic.sum() > 0:
        distance = ((lab[chromatic, None, :] - FOCAL_LAB[None]) ** 2).sum(-1)
        counts = np.bincount(distance.argmin(1), minlength=len(FOCAL_NAMES))
        dominant = int(counts.argmax())
        coverage = counts[dominant] / lab.shape[0]
        purity = counts[dominant] / chromatic.sum()
        stats["dominant_colour"] = FOCAL_NAMES[dominant]
        stats["colour_coverage"] = float(coverage)
        stats["colour_purity"] = float(purity)
        stats["focal_score"] = float(coverage * purity * min(1.0, chroma_star[chromatic].mean() / 60))
    else:
        stats.update(dominant_colour="none", colour_coverage=0.0, colour_purity=0.0, focal_score=0.0)
    return stats


# ---------------------------------------------------------------------------
# Finding class folders
# ---------------------------------------------------------------------------
def class_folder(split_dir: Path, index: int, wnids: list[str] | None) -> Path | None:
    """Folder of class `index`: named '0000'-'0999' or by WordNet id."""
    for name in (f"{index:04d}", str(index)):
        if (split_dir / name).is_dir():
            return split_dir / name
    if wnids is not None and (split_dir / wnids[index]).is_dir():
        return split_dir / wnids[index]
    return None


def load_wnids(split_dir: Path) -> list[str] | None:
    """If the class folders are WordNet ids, their sorted order is the class index order."""
    names = sorted(p.name for p in split_dir.iterdir() if p.is_dir() and p.name.startswith("n"))
    return names if len(names) == 1000 else None


# ---------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------
def contact_sheet(entries: list[dict], title: str, path: Path, columns: int = 4) -> None:
    thumb, caption = IMAGE_SIZE, 34
    rows = (len(entries) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb, 30 + rows * (thumb + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill="black")
    for i, entry in enumerate(entries):
        x, y = (i % columns) * thumb, 30 + (i // columns) * (thumb + caption)
        crop = (load_crop(Path(entry["path"])) * 255).astype(np.uint8)
        sheet.paste(Image.fromarray(crop), (x, y))
        draw.text((x + 4, y + thumb + 2), f"#{entry['rank']} {entry['class_name']}  score {entry['score']:.3f}", fill="black")
        draw.text((x + 4, y + thumb + 16), Path(entry["path"]).name[:34], fill="gray")
    sheet.save(path, quality=90)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="folder containing <split>/<class>/*.JPEG")
    parser.add_argument("--split", default="val", help="val (recommended: unseen in training) or train")
    parser.add_argument("--out", type=Path, default=Path("figure_images"))
    parser.add_argument("--max-per-class", type=int, default=300, help="random sample per class (val has 50)")
    parser.add_argument("--top", type=int, default=12, help="candidates per row on the contact sheet")
    parser.add_argument("--per-class-cap", type=int, default=3, help="most candidates per class on a sheet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=0, help="also copy this many images into <out>/test_images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dir = args.data_root / args.split
    wnids = load_wnids(split_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Score each image once, even if its class serves several rows.
    all_classes = {}
    for row in ROWS:
        all_classes.update(row.classes)
    stats_by_path, class_of = {}, {}
    for index, name in sorted(all_classes.items()):
        folder = class_folder(split_dir, index, wnids)
        if folder is None:
            print(f"skip class {index} ({name}): no folder in {split_dir}")
            continue
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if len(paths) > args.max_per_class:
            paths = sorted(rng.sample(paths, args.max_per_class))
        for path in paths:
            try:
                stats_by_path[path] = image_statistics(load_crop(path))
                class_of[path] = (index, name)
            except OSError as error:
                print(f"skip {path}: {error}")
        print(f"class {index:4d} {name:<18} {len(paths):4d} images")

    # Rank per row; pick the top-ranked image not already used by an earlier row.
    table, selection, used, sheets = [], {}, set(), {}
    for row in ROWS:
        ranked = sorted(
            (p for p in stats_by_path if class_of[p][0] in row.classes),
            key=lambda p: stats_by_path[p][row.score], reverse=True,
        )
        sheet, per_class = [], {}
        for rank, path in enumerate(ranked, 1):
            index, name = class_of[path]
            entry = {"row": row.key, "favours": row.favours, "rank": rank, "class_index": index,
                     "class_name": name, "path": str(path), "score": stats_by_path[path][row.score],
                     **stats_by_path[path]}
            table.append(entry)
            if len(sheet) < args.top and per_class.get(index, 0) < args.per_class_cap:
                sheet.append(entry)
                per_class[index] = per_class.get(index, 0) + 1
        if not sheet:
            print(f"row {row.key}: no images found")
            continue
        sheets[row.key] = sheet
        pick = next((e for e in sheet if e["path"] not in used), sheet[0])
        used.add(pick["path"])
        selection[row.key] = {"title": row.title, "favours": row.favours, "path": pick["path"],
                              "class_index": pick["class_index"], "class_name": pick["class_name"],
                              "score": round(pick["score"], 4)}
        contact_sheet(sheet, f"{row.title}  (expected to favour {row.favours}; ranked by {row.score})",
                      args.out / f"sheet_{row.key}.jpg")

    columns = list(table[0].keys()) if table else []
    with open(args.out / "candidates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    with open(args.out / "selection.json", "w") as f:
        json.dump(selection, f, indent=2)
    print(f"wrote {args.out}/candidates.csv, selection.json and {len(selection)} contact sheets")
    if args.count:
        copy_test_images(sheets, selection, args.count, args.out / "test_images")


def copy_test_images(sheets: dict, selection: dict, count: int, folder: Path) -> None:
    """Copy `count` images: each row's pick, then each row's next best in turn. Files are
    named <row>_<rank>_<class>.<ext>; test_images.json lists where each came from."""
    chosen, seen = [], set()
    for key, entry in selection.items():                     # every row's pick first
        chosen.append(next(e for e in sheets[key] if e["path"] == entry["path"]))
        seen.add(entry["path"])
    queues = {key: [e for e in sheet if e["path"] not in seen] for key, sheet in sheets.items()}
    while len(chosen) < count and any(queues.values()):      # then round-robin over the rows
        for key in queues:
            while queues[key] and queues[key][0]["path"] in seen:
                queues[key].pop(0)
            if queues[key] and len(chosen) < count:
                entry = queues[key].pop(0)
                chosen.append(entry)
                seen.add(entry["path"])
    chosen = chosen[:count]

    folder.mkdir(parents=True, exist_ok=True)
    listing = []
    for entry in chosen:
        source = Path(entry["path"])
        name = f"{entry['row']}_{entry['rank']:02d}_{entry['class_name'].replace(' ', '-')}{source.suffix}"
        shutil.copy2(source, folder / name)
        listing.append({"file": name, "row": entry["row"], "favours": entry["favours"],
                        "class_index": entry["class_index"], "class_name": entry["class_name"],
                        "source": str(source), "score": round(entry["score"], 4)})
    (folder / "test_images.json").write_text(json.dumps(listing, indent=2))
    print(f"copied {len(chosen)} images into {folder}")


if __name__ == "__main__":
    main()