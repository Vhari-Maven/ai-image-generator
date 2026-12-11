"""Unit tests for the Gemini generator's request assembly and saving.

No network: the client is replaced by a stub that records the request and
returns a canned response.
"""
from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from generators.google_genai import (
    GoogleGenAIGenerator,
    normalize_image_size,
    supports_native_transparency,
)
from pricing import get_cost_usd


def _png_bytes(mode="RGB"):
    buf = BytesIO()
    Image.new(mode, (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


def _part(data, mime="image/png", thought=False):
    return SimpleNamespace(
        thought=thought,
        inline_data=SimpleNamespace(data=data, mime_type=mime),
    )


def _response(parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=1120,
            total_token_count=1500,
            thoughts_token_count=280,
        ),
    )


class _StubModels:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _Prompt:
    def __init__(self, overrides=None, remove_background=None):
        self.id = "p"
        self.filename = "p.png"
        self.prompt = "a red apple"
        self.title = "t"
        self.description = "d"
        self.tags = []
        self.overrides = overrides or {}
        self.remove_background = remove_background
        self.pixel_art_knockout = None
        self.slice_grid = None
        self.input_images = []


@pytest.fixture
def gen(monkeypatch):
    monkeypatch.setenv("GOOGLE_AI_API_KEY", "test-key")
    g = GoogleGenAIGenerator()
    g.model_name = "gemini-nano-banana-3"
    return g


def _run(gen, tmp_path, parts, prompt=None, **kwargs):
    gen.client = SimpleNamespace(models=_StubModels(_response(parts)))
    paths = gen.generate_image(prompt or _Prompt(), str(tmp_path), 1, **kwargs)
    return paths, gen.client.models.calls[0]["config"]


class TestImageSize:
    @pytest.mark.parametrize("raw,want", [
        ("2k", "2K"), ("8K", "8K"), ("512", "512"),
        ("1024X768", "1024x768"), (None, None),
    ])
    def test_normalize(self, raw, want):
        assert normalize_image_size(raw) == want

    def test_rejects_junk(self):
        with pytest.raises(ValueError):
            normalize_image_size("huge")


class TestRequestAssembly:
    def test_defaults_send_only_aspect(self, gen, tmp_path):
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())])
        assert cfg.image_config.aspect_ratio == "1:1"
        assert cfg.image_config.image_size is None
        assert cfg.image_config.background is None
        assert cfg.thinking_config is None

    def test_size_and_thinking_from_entry(self, gen, tmp_path):
        prompt = _Prompt({"image_size": "2k", "thinking_level": "High",
                          "aspect_ratio": "2:3"})
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        assert cfg.image_config.image_size == "2K"
        assert cfg.image_config.aspect_ratio == "2:3"
        assert cfg.thinking_config.thinking_level.value == "HIGH"

    def test_cli_wins_over_entry(self, gen, tmp_path):
        prompt = _Prompt({"image_size": "1K"})
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())], prompt,
                      image_size="4K")
        assert cfg.image_config.image_size == "4K"

    def test_custom_pixels_drop_aspect(self, gen, tmp_path):
        prompt = _Prompt({"image_size": "1536x2304", "aspect_ratio": "2:3"})
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        assert cfg.image_config.image_size == "1536x2304"
        assert cfg.image_config.aspect_ratio is None

    def test_bad_thinking_level(self, gen, tmp_path):
        with pytest.raises(ValueError):
            _run(gen, tmp_path, [_part(_png_bytes())],
                 _Prompt({"thinking_level": "max"}))


class TestTransparency:
    def test_supported_models(self):
        assert supports_native_transparency("gemini-nano-banana-3")
        assert supports_native_transparency("gemini-nano-banana-3-2026-12-08")
        assert not supports_native_transparency("gemini-3-pro-image")

    def test_native_skips_rembg(self, gen, tmp_path, monkeypatch):
        ran = []
        monkeypatch.setattr(gen, "_run_postprocess", lambda *a: ran.append(a))
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes("RGBA"))],
                      _Prompt(remove_background="true"))
        assert cfg.image_config.background.value == "TRANSPARENT"
        assert ran == []

    def test_rembg_model_name_stays_local(self, gen, tmp_path, monkeypatch):
        ran = []
        monkeypatch.setattr(gen, "_run_postprocess", lambda *a: ran.append(a))
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())],
                      _Prompt(remove_background="birefnet-portrait"))
        assert cfg.image_config.background is None
        assert len(ran) == 1

    def test_older_model_uses_rembg(self, gen, tmp_path, monkeypatch):
        gen.model_name = "gemini-3.1-flash-image-preview"
        ran = []
        monkeypatch.setattr(gen, "_run_postprocess", lambda *a: ran.append(a))
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())],
                      _Prompt(remove_background="true"))
        assert cfg.image_config.background is None
        assert len(ran) == 1


class TestSaving:
    def test_skips_thought_parts(self, gen, tmp_path):
        paths, _ = _run(gen, tmp_path, [
            _part(_png_bytes(), thought=True), _part(_png_bytes()),
        ])
        assert [p.rsplit("/", 1)[1] for p in paths] == ["p.png"]

    def test_svg_written_beside_png(self, gen, tmp_path):
        svg = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
        paths, _ = _run(gen, tmp_path, [
            _part(svg, "image/svg+xml"), _part(_png_bytes()),
        ])
        names = sorted(p.rsplit("/", 1)[1] for p in paths)
        assert names == ["p.png", "p.svg"]
        assert (tmp_path / "p.svg").read_bytes() == svg

    def test_metadata_records_levers(self, gen, tmp_path):
        prompt = _Prompt({"image_size": "2K", "thinking_level": "low"})
        _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        info = Image.open(tmp_path / "p.png").info
        assert info["image_size"] == "2K"
        assert info["thinking_level"] == "low"
        assert info["thoughts_tokens"] == "280"
        assert info["mime_type"] == "image/png"

    def test_empty_response_raises(self, gen, tmp_path):
        gen.client = SimpleNamespace(models=_StubModels(SimpleNamespace(
            candidates=[SimpleNamespace(content=None, finish_reason="SAFETY")],
            usage_metadata=None,
            prompt_feedback=None,
        )))
        with pytest.raises(RuntimeError, match="SAFETY"):
            gen.generate_image(_Prompt(), str(tmp_path), 1)


class TestPricing:
    def test_nano_banana_3_1k(self):
        # 1,120 output tokens at $30/M ≈ $0.0336, the reported 1K price.
        cost = get_cost_usd("gemini-nano-banana-3",
                            input_tokens=0, output_tokens=1120)
        assert cost == pytest.approx(0.0336)

    def test_ga_alias_prices_like_preview(self):
        a = get_cost_usd("gemini-3-pro-image", input_tokens=10, output_tokens=10)
        b = get_cost_usd("gemini-3-pro-image-preview",
                         input_tokens=10, output_tokens=10)
        assert a == b


class TestTasks:
    def test_svg_layering_sent(self, gen, tmp_path):
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())],
                      _Prompt({"task": "svg_layering"}))
        assert cfg.image_config.task.value == "SVG_LAYERING"

    def test_upscale_needs_inputs(self, gen, tmp_path):
        with pytest.raises(ValueError, match="input_images"):
            _run(gen, tmp_path, [_part(_png_bytes())],
                 _Prompt({"task": "upscale"}))

    def test_upscale_drops_default_aspect(self, gen, tmp_path):
        ref = tmp_path / "ref.png"
        Image.new("RGB", (8, 8)).save(ref)
        prompt = _Prompt({"task": "Upscale", "image_size": "4K"})
        prompt.input_images = [str(ref)]
        paths, cfg = _run(gen, tmp_path, [
            _part(_png_bytes()), _part(_png_bytes()),
        ], prompt)
        assert cfg.image_config.task.value == "UPSCALE"
        assert cfg.image_config.aspect_ratio is None
        assert [p.rsplit("/", 1)[1] for p in paths] == ["p.png", "p-2.png"]
        contents = gen.client.models.calls[0]["contents"]
        assert not any(isinstance(c, str) for c in contents)

    def test_unknown_task(self, gen, tmp_path):
        with pytest.raises(ValueError):
            _run(gen, tmp_path, [_part(_png_bytes())],
                 _Prompt({"task": "inpaint"}))


class TestMask:
    def _refs(self, tmp_path, mask_size=(8, 8)):
        base = tmp_path / "base.png"
        mask = tmp_path / "mask.png"
        extra = tmp_path / "extra.png"
        Image.new("RGB", (8, 8)).save(base)
        Image.new("L", mask_size, 255).save(mask)
        Image.new("RGB", (4, 4)).save(extra)
        return str(base), str(mask), str(extra)

    def test_parts_are_tagged(self, gen, tmp_path):
        base, mask, extra = self._refs(tmp_path)
        prompt = _Prompt({"mask_image": mask})
        prompt.input_images = [base, extra]
        _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        contents = gen.client.models.calls[0]["contents"]
        kinds = [
            getattr(getattr(c, "image_metadata", None), "reference_type", None)
            for c in contents[:-1]
        ]
        assert [k.value if k else None for k in kinds] == [
            "BASE_IMAGE", "MASK", None,
        ]
        assert contents[-1] == "a red apple"
        info = Image.open(tmp_path / "p.png").info
        assert info["mask_image"] == mask

    def test_size_mismatch(self, gen, tmp_path):
        base, mask, _ = self._refs(tmp_path, mask_size=(4, 4))
        prompt = _Prompt({"mask_image": mask})
        prompt.input_images = [base]
        with pytest.raises(ValueError, match="must match"):
            _run(gen, tmp_path, [_part(_png_bytes())], prompt)

    def test_needs_base(self, gen, tmp_path):
        _, mask, _ = self._refs(tmp_path)
        with pytest.raises(ValueError, match="base image"):
            _run(gen, tmp_path, [_part(_png_bytes())],
                 _Prompt({"mask_image": mask}))


class TestEditAspect:
    def test_edit_drops_default_aspect(self, gen, tmp_path):
        ref = tmp_path / "ref.png"
        Image.new("RGB", (12, 8)).save(ref)
        prompt = _Prompt()
        prompt.input_images = [str(ref)]
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        assert cfg.image_config.aspect_ratio is None

    def test_edit_keeps_explicit_aspect(self, gen, tmp_path):
        ref = tmp_path / "ref.png"
        Image.new("RGB", (12, 8)).save(ref)
        prompt = _Prompt({"aspect_ratio": "16:9"})
        prompt.input_images = [str(ref)]
        _, cfg = _run(gen, tmp_path, [_part(_png_bytes())], prompt)
        assert cfg.image_config.aspect_ratio == "16:9"


class TestGroupPostprocess:
    def test_reproject_runs_once_on_all_layers(self, gen, tmp_path, monkeypatch):
        ref = tmp_path / "ref.png"
        Image.new("RGBA", (8, 8), (200, 150, 200, 255)).save(ref)
        prompt = _Prompt()
        prompt.input_images = [str(ref)]
        prompt.reproject_layers = "true"
        calls = []
        import postprocess.reproject as rp
        monkeypatch.setattr(
            rp.ReprojectLayersStage, "apply_group",
            lambda self, paths, reference, p, cfg: calls.append(
                ([x.name for x in paths], reference.size)),
        )
        _run(gen, tmp_path, [_part(_png_bytes("RGBA")), _part(_png_bytes("RGBA"))],
             prompt)
        assert calls == [(["p.png", "p-2.png"], (8, 8))]

    def test_off_by_default(self, gen, tmp_path, monkeypatch):
        calls = []
        import postprocess.reproject as rp
        monkeypatch.setattr(rp.ReprojectLayersStage, "apply_group",
                            lambda *a: calls.append(a))
        _run(gen, tmp_path, [_part(_png_bytes()), _part(_png_bytes())])
        assert calls == []
