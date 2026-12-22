"""Where a run's files live: checkpoints/<colour>/e<epochs>/k<K>/seed<seed>/ (and the same
tree under results/ for its figures)."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    colour: str   # e.g. "rgb2rgb"
    epochs: int
    k: int
    seed: int

    @property
    def subpath(self) -> Path:
        """rgb2rgb/e60/k32/seed3"""
        return Path(self.colour, f"e{self.epochs}", f"k{self.k}", f"seed{self.seed}")


def run_dir(root: Path, colour: str, epochs: int, k: int, seed: int) -> Path:
    return Path(root) / Run(colour, epochs, k, seed).subpath


def find_runs(root: Path) -> list[Run]:
    """Every finished run (one with a final.pt) under `root`, sorted."""
    runs = []
    for path in Path(root).glob("*/e*/k*/seed*/final.pt"):
        colour, epochs, k, seed = path.parent.relative_to(root).parts
        runs.append(Run(colour, int(epochs[1:]), int(k[1:]), int(seed[4:])))
    return sorted(runs, key=lambda r: (r.colour, r.epochs, r.k, r.seed))


FLAT_NAME = re.compile(r"^p\d+_k(\d+)_((?:rgb|ycbcr)2(?:rgb|ycbcr))(?:_e(\d+))?_seed(\d+)$")


def parse_flat_name(name: str) -> Run | None:
    """Old flat run name -> Run: "p4_k32_rgb2rgb_e60_seed3", or "p4_k8_rgb2rgb_seed1" (no
    epoch count: the 30-epoch runs). None if the name doesn't match."""
    match = FLAT_NAME.match(name)
    if not match:
        return None
    k, colour, epochs, seed = match.groups()
    return Run(colour, int(epochs or 30), int(k), int(seed))
