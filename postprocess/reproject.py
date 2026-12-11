"""Re-project decomposed layers onto the image they were split from.

A layer decomposition (Nano Banana 3: send an image, ask for N
registered, full-canvas layers) gets the structure right but not every
pixel: an outfit layer paints fabric the input never showed (the back
panel of a skirt behind a leg in its slit), hems land a few pixels off,
and the base redraws skin and tattoos a little differently. Stacked, the
layers drift from the input.

The input is the ground truth for everything it shows, so this keeps
only two things from the model:

- **Ownership**: which layer is in front at each visible pixel. Layer
  `k` owns a pixel when the stack with it matches the input at least as
  well as the stack without it (within a tolerance) and it is opaque
  there. The topmost such layer wins; a pixel no upper layer owns
  belongs to the base (layer 0).
- **What is hidden**: a layer's own painting where a layer above owns
  the pixel (the skin and underwear under an outfit).

Every visible pixel is then copied from the input into the layer that
owns it, and an upper layer is cleared wherever a layer below it owns
the pixel. Stacked, the new layers rebuild the input almost exactly;
the seams left are inside a base layer, where the input's pixels meet
the model's hidden painting, and show only when an upper layer comes
off.

Layer 0 is the base and is never cleared where the input shows nothing
but a hidden layer would; outside the input's silhouette every layer is
cleared.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .pipeline import flag_enabled

if TYPE_CHECKING:
    from prompts.parser import ArtPrompt


# A neutral backdrop for comparing stacks: transparent pixels compare as
# this color, so "nothing" and "a layer" differ wherever the layer shows.
_BACKDROP = np.array([128.0, 128.0, 134.0])
# Reference pixels at or below this alpha count as not shown.
_VISIBLE_ALPHA = 8
# A layer must be at least this opaque to own a pixel.
_OWN_ALPHA = 64


@dataclass
class ReprojectConfig:
    """Tuning for ownership. `tolerance` is in mean 0-255 RGB units: how
    much worse the stack with a layer may match and the layer still own
    the pixel (it keeps thin edges). `min_island` drops owned specks
    smaller than this many pixels."""

    tolerance: float = 4.0
    min_island: int = 200

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "ReprojectConfig":
        raw = raw or {}
        return cls(
            tolerance=float(raw.get("tolerance", cls.tolerance)),
            min_island=int(raw.get("min_island", cls.min_island)),
        )


@dataclass
class ReprojectResult:
    """The new layers (RGBA, the layers' size), the owner of each pixel
    (-1 where the reference shows nothing), and how far the new and old
    stacks are from the reference (mean 0-255 RGB difference)."""

    layers: List[Image.Image]
    owner: np.ndarray
    mean_diff_before: float
    mean_diff_after: float


def _stack(layers: Sequence[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    out = np.broadcast_to(_BACKDROP, (*shape, 3)).copy()
    for layer in layers:
        alpha = layer[..., 3:] / 255.0
        out = layer[..., :3] * alpha + out * (1.0 - alpha)
    return out


def _clean(mask: np.ndarray, min_island: int) -> np.ndarray:
    from scipy import ndimage

    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    if min_island > 0 and mask.any():
        labels, count = ndimage.label(mask)
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        keep = 1 + np.flatnonzero(np.asarray(sizes) >= min_island)
        mask = np.isin(labels, keep)
    return mask


def reproject_layers(
    reference: Image.Image,
    layers: Sequence[Image.Image],
    config: Optional[ReprojectConfig] = None,
) -> ReprojectResult:
    """Rebuild `layers` (bottom first) so their stack matches `reference`.

    The reference is resized to the layers' size when they differ (the
    model can return a decomposition at a different resolution).
    """
    if len(layers) < 2:
        raise ValueError("reproject needs at least two layers")
    config = config or ReprojectConfig()
    size = layers[0].size
    if any(layer.size != size for layer in layers):
        raise ValueError(
            "layers differ in size: " + ", ".join(str(layer.size) for layer in layers)
        )
    ref_img = reference.convert("RGBA")
    if ref_img.size != size:
        ref_img = ref_img.resize(size, Image.LANCZOS)

    ref = np.asarray(ref_img, dtype=float)
    arrs = [np.asarray(layer.convert("RGBA"), dtype=float) for layer in layers]
    shape = (size[1], size[0])
    target = _stack([ref], shape)
    visible = ref[..., 3] > _VISIBLE_ALPHA

    full = _stack(arrs, shape)
    d_full = np.abs(full - target).mean(axis=2)

    owner = np.where(visible, 0, -1)
    for k in range(1, len(arrs)):
        without = _stack(arrs[:k] + arrs[k + 1 :], shape)
        d_without = np.abs(without - target).mean(axis=2)
        claims = (
            visible
            & (arrs[k][..., 3] > _OWN_ALPHA)
            & (d_full <= d_without + config.tolerance)
        )
        claims = _clean(claims, config.min_island) & visible
        owner[claims] = k

    out: List[np.ndarray] = []
    for k, arr in enumerate(arrs):
        new = arr.copy()
        mine = owner == k
        new[mine] = ref[mine]
        if k > 0:
            new[(owner >= 0) & (owner < k), 3] = 0
        new[~visible, 3] = 0
        out.append(new)

    after = np.abs(_stack(out, shape) - target).mean(axis=2)
    return ReprojectResult(
        layers=[Image.fromarray(a.clip(0, 255).astype(np.uint8)) for a in out],
        owner=owner,
        mean_diff_before=float(d_full[visible].mean()) if visible.any() else 0.0,
        mean_diff_after=float(after[visible].mean()) if visible.any() else 0.0,
    )


def reprojected_path(layer_path: Path) -> Path:
    """`<stem>.png` → `<stem>-reproj.png`, beside the model's layer."""
    return layer_path.with_name(f"{layer_path.stem}-reproj.png")


def reproject_files(
    reference: Image.Image,
    layer_paths: Sequence[Path],
    config: Optional[ReprojectConfig] = None,
    *,
    verbose: bool = True,
) -> List[Path]:
    """Reproject layer files and save each as `<stem>-reproj.png`."""
    images = []
    for path in layer_paths:
        with Image.open(path) as img:
            img.load()
            images.append(img.copy())
    result = reproject_layers(reference, images, config)
    written = []
    for path, layer in zip(layer_paths, result.layers):
        out = reprojected_path(Path(path))
        layer.save(out, optimize=True)
        written.append(out)
    if verbose:
        print(
            f"  ✓ reprojected {len(written)} layers onto the input "
            f"(stack off by {result.mean_diff_before:.2f} → "
            f"{result.mean_diff_after:.2f}/255 on average)"
        )
    return written


class ReprojectLayersStage:
    """Group stage: runs once on all the layers of one response.

    Gated by `reproject_layers:` in the `.prompts` file (entry wins over
    header). The reference is the first of `input_images`. Tuning comes
    from `postprocess.reproject_layers` in config.yaml.
    """

    name = "reproject_layers"

    def applies(self, prompt: "ArtPrompt") -> bool:
        return flag_enabled(getattr(prompt, "reproject_layers", None))

    def apply_group(
        self,
        layer_paths: Sequence[Path],
        reference: Image.Image,
        prompt: "ArtPrompt",
        config,
    ) -> None:
        if len(layer_paths) < 2:
            print("  ⚠ reproject_layers: the response has one image, skipped")
            return
        raw = config.get("postprocess.reproject_layers", {}) if config else {}
        reproject_files(reference, layer_paths, ReprojectConfig.from_dict(raw))
