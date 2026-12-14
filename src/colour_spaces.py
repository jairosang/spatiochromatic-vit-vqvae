"""Colour spaces and their registry.

Every space has a forward conversion from RGB and an inverse back to RGB. Both take
and return float tensors in [0, 1], shaped (C, H, W) or (B, C, H, W), on any device.
RGB has no conversion (None).

Pairs are written as in the DecomposeNet baseline: "<in>2<out>", e.g. "rgb2ycbcr"
means the model sees RGB and reconstructs YCbCr.
"""
from typing import Callable, NamedTuple

import torch

ColourFn = Callable[[torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# YCbCr, ITU-R BT.601 full range (the JPEG convention)
# Y is luma, Cb/Cr are chroma shifted by +0.5, so both directions map [0, 1] -> [0, 1].
# ---------------------------------------------------------------------------
YCC_FROM_RGB = torch.tensor([
    [ 0.299,     0.587,     0.114   ],
    [-0.168736, -0.331264,  0.5     ],
    [ 0.5,      -0.418688, -0.081312],
], dtype=torch.float64)
RGB_FROM_YCC = torch.linalg.inv(YCC_FROM_RGB)
YCC_OFFSET = torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64).view(3, 1, 1)


def _apply(matrix: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Multiply every pixel's 3-vector by `matrix`."""
    return torch.einsum("ij,...jhw->...ihw", matrix.to(image), image)


def rgb_to_ycbcr(image: torch.Tensor) -> torch.Tensor:
    return _apply(YCC_FROM_RGB, image) + YCC_OFFSET.to(image)


def ycbcr_to_rgb(image: torch.Tensor) -> torch.Tensor:
    return _apply(RGB_FROM_YCC, image - YCC_OFFSET.to(image))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class ColourSpace(NamedTuple):
    to_space: ColourFn | None   # RGB [0, 1] -> this space [0, 1]
    to_rgb: ColourFn | None     # this space [0, 1] -> RGB [0, 1]


COLOUR_SPACES: dict[str, ColourSpace] = {
    "rgb": ColourSpace(None, None),
    "ycbcr": ColourSpace(rgb_to_ycbcr, ycbcr_to_rgb),
}


def parse_colour_pair(pair: str) -> tuple[str, str]:
    """"rgb2ycbcr" -> ("rgb", "ycbcr"), checking both names exist."""
    names = pair.lower().split("2")
    if len(names) != 2 or any(name not in COLOUR_SPACES for name in names):
        valid = ", ".join(COLOUR_SPACES)
        raise ValueError(f"Invalid colour pair {pair!r}: expected '<in>2<out>' with spaces from: {valid}")
    return names[0], names[1]
