"""Where a run's files live: checkpoints/<colour>/e<epochs>x<epoch size>k/k<K>/seed<seed>/ (and the
same tree under results/ for its figures), e.g. checkpoints/rgb2rgb/e90x100k/k32/seed3/."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    colour: str          # e.g. "rgb2rgb"
    epochs: int
    epoch_samples: int   # images per epoch, e.g. 100_000
    k: int
    seed: int

    @property
    def subpath(self) -> Path:
        """rgb2rgb/e90x100k/k32/seed3"""
        if self.epoch_samples % 1000:
            raise ValueError(f"epoch size {self.epoch_samples} is not a whole number of thousands")
        budget = f"e{self.epochs}x{self.epoch_samples // 1000}k"
        return Path(self.colour, budget, f"k{self.k}", f"seed{self.seed}")


def run_dir(root: Path, colour: str, epochs: int, epoch_samples: int, k: int, seed: int) -> Path:
    return Path(root) / Run(colour, epochs, epoch_samples, k, seed).subpath


BUDGET = re.compile(r"^e(\d+)x(\d+)k$")


def find_runs(root: Path) -> list[Run]:
    """Every finished run (one with a final.pt) under `root`, sorted."""
    runs = []
    for path in Path(root).glob("*/e*/k*/seed*/final.pt"):
        colour, budget, k, seed = path.parent.relative_to(root).parts
        match = BUDGET.match(budget)
        if match:
            epochs, thousands = match.groups()
            runs.append(Run(colour, int(epochs), int(thousands) * 1000, int(k[1:]), int(seed[4:])))
    return sorted(runs, key=lambda r: (r.colour, r.epochs * r.epoch_samples, r.epochs, r.k, r.seed))


FLAT_NAME = re.compile(r"^p\d+_k(\d+)_((?:rgb|ycbcr)2(?:rgb|ycbcr))(?:_e(\d+))?_seed(\d+)$")


def parse_flat_name(name: str) -> Run | None:
    """Old flat run name -> Run: "p4_k32_rgb2rgb_e60_seed3", or "p4_k8_rgb2rgb_seed1" (no
    epoch count: the 30-epoch runs). All flat-named runs used 50k-image epochs. None if the
    name doesn't match."""
    match = FLAT_NAME.match(name)
    if not match:
        return None
    k, colour, epochs, seed = match.groups()
    return Run(colour, int(epochs or 30), 50_000, int(k), int(seed))
