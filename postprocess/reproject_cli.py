"""`art-generator-reproject-layers`: re-project decomposed layers onto
the image they were split from, outside a generation run.

    art-generator-reproject-layers <reference.png> <layer.png>
    art-generator-reproject-layers <reference.png> <l0.png> <l1.png> ...

Given one layer, `<stem>.png`, its siblings `<stem>-2.png`, `<stem>-3.png`
... are picked up in order, as the generator names a decomposition's
layers. Each new layer is written beside its source as
`<stem>-reproj.png`. Tuning comes from `postprocess.reproject_layers` in
config.yaml, like the generation pipeline's, so the two never drift.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from PIL import Image

from .reproject import ReprojectConfig, reproject_files


def sibling_layers(first: Path) -> List[Path]:
    """`<stem>.png` and its `<stem>-2.png`, `<stem>-3.png`... in order."""
    paths = [first]
    n = 2
    while True:
        nxt = first.with_name(f"{first.stem}-{n}{first.suffix}")
        if not nxt.exists():
            return paths
        paths.append(nxt)
        n += 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="art-generator-reproject-layers",
        description=(
            "Rebuild decomposed layers so they stack back into the "
            "reference image they were split from."
        ),
    )
    parser.add_argument("reference", type=Path, help="the image that was decomposed")
    parser.add_argument(
        "layers",
        type=Path,
        nargs="+",
        help="layers, bottom first; one path picks up its -2, -3... siblings",
    )
    args = parser.parse_args(argv)

    raw = {}
    try:
        from config import get_config

        raw = get_config().get("postprocess.reproject_layers", {}) or {}
    except Exception:
        pass

    layers = sibling_layers(args.layers[0]) if len(args.layers) == 1 else args.layers
    for path in [args.reference, *layers]:
        if not path.exists():
            print(f"Not found: {path}", file=sys.stderr)
            return 1
    if len(layers) < 2:
        print("Need at least two layers.", file=sys.stderr)
        return 1
    with Image.open(args.reference) as ref:
        ref.load()
        reference = ref.copy()
    print(f"Layers (bottom first): {', '.join(p.name for p in layers)}")
    for out in reproject_files(reference, layers, ReprojectConfig.from_dict(raw)):
        print(f"  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
