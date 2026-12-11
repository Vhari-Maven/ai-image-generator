"""Layer re-projection: rebuild decomposed layers so they stack back
into the image they were split from."""
from __future__ import annotations


import numpy as np
import pytest
from PIL import Image

from postprocess.reproject import (
    ReprojectConfig,
    ReprojectLayersStage,
    reproject_files,
    reproject_layers,
)
from postprocess.reproject_cli import main as cli_main, sibling_layers

SKIN = (200, 150, 200, 255)
SKIN_MODEL = (190, 140, 205, 255)  # the model's slightly-off redraw
UNDER = (40, 26, 74, 255)
SKIRT = (60, 40, 110, 255)
W, H = 120, 160


def _rect(img, box, color):
    a = np.asarray(img).copy()
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1] = color
    return Image.fromarray(a)


def _scene():
    """A body with a skirt that has a slit; the model's outfit layer
    paints the slit shut (the hidden back panel) and its base redraws
    the skin a little off."""
    clear = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    body = (30, 10, 90, 150)
    skirt = (20, 70, 100, 130)
    slit = (40, 90, 60, 130)

    ref = _rect(clear, body, SKIN)
    ref = _rect(ref, skirt, SKIRT)
    ref = _rect(ref, slit, SKIN)

    base = _rect(clear, body, SKIN_MODEL)
    base = _rect(base, (35, 70, 85, 90), UNDER)  # underwear, hidden
    outfit = _rect(clear, skirt, SKIRT)  # slit painted shut
    return ref, [base, outfit], slit


def _stack(layers):
    out = Image.new("RGBA", (W, H), (128, 128, 134, 255))
    for layer in layers:
        out.alpha_composite(layer)
    return np.asarray(out.convert("RGB"), dtype=float)


def test_stack_rebuilds_reference():
    ref, layers, _ = _scene()
    result = reproject_layers(ref, layers, ReprojectConfig(min_island=0))
    assert result.mean_diff_before > 1
    assert result.mean_diff_after < 0.01
    assert np.abs(_stack(result.layers) - _stack([ref])).max() == 0


def test_slit_cleared_from_outfit_and_shown_in_base():
    ref, layers, (x0, y0, x1, y1) = _scene()
    base, outfit = reproject_layers(ref, layers, ReprojectConfig(min_island=0)).layers
    o = np.asarray(outfit)
    b = np.asarray(base)
    assert (o[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2, 3] == 0).all()
    assert tuple(b[(y0 + y1) // 2, (x0 + x1) // 2]) == SKIN


def test_hidden_painting_kept_and_visible_skin_from_reference():
    ref, layers, _ = _scene()
    base = reproject_layers(ref, layers, ReprojectConfig(min_island=0)).layers[0]
    b = np.asarray(base)
    assert tuple(b[80, 37]) == UNDER  # under the skirt, outside the slit
    assert tuple(b[40, 50]) == SKIN  # visible chest: the input's color


def test_outside_silhouette_cleared():
    ref, layers, _ = _scene()
    clear = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    stray = _rect(layers[1], (0, 0, 10, 10), SKIRT)
    out = reproject_layers(ref, [layers[0], stray], ReprojectConfig(min_island=0))
    assert (np.asarray(out.layers[1])[0:10, 0:10, 3] == 0).all()
    assert clear.size == out.layers[1].size


def test_reference_resized_to_layers():
    ref, layers, _ = _scene()
    big = ref.resize((W * 2, H * 2), Image.NEAREST)
    result = reproject_layers(big, layers, ReprojectConfig(min_island=0))
    assert result.layers[0].size == (W, H)


def test_needs_two_layers_of_one_size():
    ref, layers, _ = _scene()
    with pytest.raises(ValueError):
        reproject_layers(ref, layers[:1])
    with pytest.raises(ValueError):
        reproject_layers(ref, [layers[0], layers[1].resize((10, 10))])


def _write_layers(tmp_path):
    ref, layers, _ = _scene()
    ref_path = tmp_path / "ref.png"
    ref.save(ref_path)
    paths = [tmp_path / "split.png", tmp_path / "split-2.png"]
    for layer, path in zip(layers, paths):
        layer.save(path)
    return ref, ref_path, paths


def test_files_written_beside_sources(tmp_path):
    ref, _, paths = _write_layers(tmp_path)
    out = reproject_files(ref, paths, verbose=False)
    assert [p.name for p in out] == ["split-reproj.png", "split-2-reproj.png"]
    assert all(p.exists() for p in out)


def test_cli_picks_up_siblings(tmp_path, capsys):
    _, ref_path, paths = _write_layers(tmp_path)
    assert sibling_layers(paths[0]) == paths
    assert cli_main([str(ref_path), str(paths[0])]) == 0
    assert (tmp_path / "split-2-reproj.png").exists()


class _Prompt:
    def __init__(self, flag):
        self.reproject_layers = flag


def test_stage_gate():
    stage = ReprojectLayersStage()
    assert stage.applies(_Prompt("true"))
    assert not stage.applies(_Prompt("false"))
    assert not stage.applies(_Prompt(None))


def test_stage_runs_on_group(tmp_path):
    ref, _, paths = _write_layers(tmp_path)
    ReprojectLayersStage().apply_group(paths, ref, _Prompt("true"), None)
    assert (tmp_path / "split-reproj.png").exists()
