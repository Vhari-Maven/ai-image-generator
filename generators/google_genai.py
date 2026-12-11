"""Google GenAI image generator.

Wraps the Gemini `generateContent` API for the Nano Banana family
(`gemini-nano-banana-3`, `gemini-nano-banana-2.1`,
`gemini-3.1-flash-image[-preview]`, `gemini-3-pro-image[-preview]`,
`gemini-2.5-flash-image`).
"""
from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .base_generator import BaseGenerator

try:
    from google import genai
    from google.genai import types
    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False

import sys
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from prompts.parser import ArtPrompt  # noqa: E402
from config import get_config  # noqa: E402


# `image_config.image_size` named sizes. Anything else must be custom
# pixels, `<width>x<height>`, which the API won't combine with an aspect
# ratio. Supported values depend on the model (8K and custom pixels are
# Nano Banana 3); the API rejects what a model can't do.
GENAI_IMAGE_SIZES = ("512", "1K", "2K", "4K", "8K")
GENAI_THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")

# Models that take `image_config.background` (native transparent PNG).
# Prefix-matched so dated snapshots count.
_NATIVE_TRANSPARENCY_MODELS = ("gemini-nano-banana-3",)

_EXTENSION_FOR_MIME = {"image/svg+xml": ".svg"}


def supports_native_transparency(model_name: str) -> bool:
    """True when the Gemini model honors `background=TRANSPARENT`."""
    return any(
        model_name == m or model_name.startswith(m + "-")
        for m in _NATIVE_TRANSPARENCY_MODELS
    )


def normalize_image_size(value: Optional[str]) -> Optional[str]:
    """Canonical form of an `image_size`: `2k` → `2K`, `1024X768` → `1024x768`.

    The API needs the uppercase K. Raises ValueError on anything that is
    neither a named size nor `<width>x<height>`.
    """
    if value is None:
        return None
    v = str(value).strip()
    if v.upper() in GENAI_IMAGE_SIZES:
        return v.upper()
    parts = v.lower().split("x")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        return f"{int(parts[0])}x{int(parts[1])}"
    raise ValueError(
        f"image_size '{value}' is not one of {', '.join(GENAI_IMAGE_SIZES)} "
        f"or <width>x<height>"
    )


def is_custom_pixel_size(image_size: Optional[str]) -> bool:
    return bool(image_size) and "x" in image_size


class GoogleGenAIGenerator(BaseGenerator):
    """Gemini image generator via `generateContent`."""

    service_name = "genai"
    generator_label = "Google GenAI"
    # Within the 50 RPM default quota, ~8 concurrent requests is safe.
    max_workers = 8

    def __init__(
        self,
        api_key: Optional[str] = None,
        config_path: Optional[str] = None,
    ):
        if not GOOGLE_AI_AVAILABLE:
            raise ImportError(
                "Google GenAI libraries not installed. Run: uv sync"
            )

        self.api_key = api_key or os.getenv("GOOGLE_AI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Google AI API key not provided. Set GOOGLE_AI_API_KEY "
                "environment variable or pass api_key parameter."
            )

        # v1beta: the stable v1 surface rejects image_config.background
        # and .task as unknown fields (checked 2026-12-11), and the SDK's
        # default moved to v1 in 3.x.
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        super().__init__(get_config(config_path))
        self.model_name = self.config.get(
            "genai.model", "gemini-3.1-flash-image-preview"
        )

    def generate_image(
        self,
        prompt: ArtPrompt,
        output_dir: str,
        num_images: int = 1,
        *,
        aspect_ratio: Optional[str] = None,
        image_size: Optional[str] = None,
        thinking_level: Optional[str] = None,
        **_unused,
    ) -> List[str]:
        """Generate `num_images` images. Gemini returns one per call, so loop."""
        print(f"Generating {num_images} image(s) for: {prompt.filename}")
        print(f"Prompt: {prompt.prompt[:100]}...")

        request_params = self._resolve_request_params(
            prompt, aspect_ratio, image_size, thinking_level
        )
        native_transparent = self._wants_native_transparency(prompt)
        if native_transparent:
            request_params["background"] = "TRANSPARENT"
            print(f"  Using native transparent background ({self.model_name})")
        for key in ("aspect_ratio", "image_size", "thinking_level"):
            if request_params.get(key):
                print(f"  Using {key.replace('_', ' ')}: {request_params[key]}")

        # Multi-image input: prepend reference images to `contents` ahead
        # of the prompt text. Gemini's generate_content accepts PIL Image
        # objects directly. When `input_images` is empty, contents is
        # text-only as before.
        reference_images = self._load_input_images(prompt)
        if reference_images:
            print(
                f"  Using {len(reference_images)} reference image(s) "
                f"in contents"
            )

        gen_config = self._build_generate_config(request_params)
        saved_paths: List[str] = []
        base_filename = Path(prompt.filename).stem

        for i in range(num_images):
            contents: List[Any] = list(reference_images) + [prompt.prompt]
            response, elapsed = self._timed_call(
                lambda: self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=gen_config,
                )
            )

            usage = self._extract_usage(response)
            stem = (
                f"{base_filename}_{i+1:03d}" if num_images > 1 else base_filename
            )
            saved_paths.extend(
                self._save_response_parts(
                    response,
                    prompt,
                    output_dir,
                    stem,
                    request_params=request_params,
                    usage=usage,
                    elapsed=elapsed,
                    run_postprocess=not native_transparent,
                )
            )

        return saved_paths

    def _resolve_request_params(
        self,
        prompt: ArtPrompt,
        aspect_ratio: Optional[str],
        image_size: Optional[str],
        thinking_level: Optional[str],
    ) -> Dict[str, Any]:
        """Resolve aspect ratio, image size and thinking level for one prompt.

        Each follows CLI flag > entry > header > config default. Custom
        pixel sizes can't be sent with an aspect ratio, so an explicit
        `WxH` size drops the aspect ratio (with a warning when one was
        set explicitly rather than by the config default).
        """
        explicit_aspect = self._resolve_param("aspect_ratio", aspect_ratio, prompt)
        final_size = normalize_image_size(
            self._resolve_param(
                "image_size",
                image_size,
                prompt,
                self.config.get("genai.defaults.image_size"),
            )
        )
        final_aspect = explicit_aspect or self.config.get(
            "genai.defaults.aspect_ratio", "1:1"
        )
        if is_custom_pixel_size(final_size):
            if explicit_aspect:
                print(
                    f"  ⚠ image_size {final_size} is custom pixels; "
                    f"ignoring aspect_ratio {explicit_aspect}"
                )
            final_aspect = None

        level = self._resolve_param(
            "thinking_level",
            thinking_level,
            prompt,
            self.config.get("genai.defaults.thinking_level"),
        )
        if level is not None:
            level = str(level).strip().lower()
            if level not in GENAI_THINKING_LEVELS:
                raise ValueError(
                    f"thinking_level '{level}' is not one of "
                    f"{', '.join(GENAI_THINKING_LEVELS)}"
                )

        return {
            "aspect_ratio": final_aspect,
            "image_size": final_size,
            "thinking_level": level,
        }

    def _build_generate_config(self, request_params: Dict[str, Any]):
        image_config: Dict[str, Any] = {}
        for key in ("aspect_ratio", "image_size", "background"):
            if request_params.get(key):
                image_config[key] = request_params[key]

        config_params: Dict[str, Any] = {
            "response_modalities": ["IMAGE"],
            "candidate_count": 1,
            "image_config": types.ImageConfig(**image_config),
        }
        if request_params.get("thinking_level"):
            config_params["thinking_config"] = types.ThinkingConfig(
                thinking_level=request_params["thinking_level"].upper()
            )
        safety_settings = self._build_safety_settings()
        if safety_settings:
            config_params["safety_settings"] = safety_settings
        return types.GenerateContentConfig(**config_params)

    def _save_response_parts(
        self,
        response: Any,
        prompt: ArtPrompt,
        output_dir: str,
        stem: str,
        *,
        request_params: Dict[str, Any],
        usage: Dict[str, Optional[int]],
        elapsed: float,
        run_postprocess: bool,
    ) -> List[str]:
        """Save every final output part of one response.

        Thought parts (interim images the model draws while thinking) are
        skipped. Raster parts are saved as PNG with metadata; non-raster
        parts (an SVG from layering) are written as-is beside them. A
        second raster part in the same response gets a `-2`, `-3`... suffix.
        """
        candidates = getattr(response, "candidates", None) or []
        if not candidates or candidates[0].content is None:
            reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            feedback = getattr(response, "prompt_feedback", None)
            raise RuntimeError(
                f"No image returned (finish_reason={reason}, "
                f"prompt_feedback={feedback})"
            )

        saved: List[str] = []
        raster_count = 0
        cost = self._cost_for(usage)
        cost_str = f"${cost:.4f}" if cost is not None else "$?"
        for part in candidates[0].content.parts or []:
            if getattr(part, "thought", False) or part.inline_data is None:
                continue
            mime = part.inline_data.mime_type or ""
            ext = _EXTENSION_FOR_MIME.get(mime)
            if ext:
                save_path = os.path.join(output_dir, f"{stem}{ext}")
                os.makedirs(output_dir, exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(part.inline_data.data)
                saved.append(save_path)
                print(f"  ✓ Saved: {save_path} ({mime})")
                continue

            raster_count += 1
            suffix = "" if raster_count == 1 else f"-{raster_count}"
            save_path = os.path.join(output_dir, f"{stem}{suffix}.png")
            image = Image.open(BytesIO(part.inline_data.data))
            self._save_image_with_metadata(
                image,
                save_path,
                prompt,
                response=response,
                request_params={**request_params, "mime_type": mime},
                usage=usage,
                elapsed_seconds=elapsed,
            )
            saved.append(save_path)
            print(f"  ✓ Saved: {save_path} ({elapsed}s, {cost_str})")
            if run_postprocess:
                self._run_postprocess(prompt, save_path)
        return saved

    def _wants_native_transparency(self, prompt: ArtPrompt) -> bool:
        """`remove_background: true` on a model that can return alpha.

        Mirrors the OpenAI path: only a plain truthy flag goes native; a
        rembg model name (`remove_background: birefnet-portrait`) is an
        explicit request for the local pipeline.
        """
        flag = getattr(prompt, "remove_background", None)
        if flag is None:
            return False
        if str(flag).strip().lower() not in ("true", "1", "yes", "on"):
            return False
        return supports_native_transparency(self.model_name)

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    def _service_metadata(self, *, request_params, usage=None, **_) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        for key in (
            "aspect_ratio", "image_size", "thinking_level", "background",
            "mime_type",
        ):
            if request_params.get(key):
                meta[key] = request_params[key]
        if usage and usage.get("thoughts_tokens"):
            meta["thoughts_tokens"] = usage["thoughts_tokens"]
        return meta

    def _extract_usage(self, response: Any) -> Dict[str, Optional[int]]:
        """Map Gemini's usage_metadata to the canonical triple.

        usage_metadata is None on safety-blocked / failed responses.
        """
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return {
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            }
        usage = {
            "input_tokens": getattr(meta, "prompt_token_count", None),
            "output_tokens": getattr(meta, "candidates_token_count", None),
            "total_tokens": getattr(meta, "total_token_count", None),
        }
        thoughts = getattr(meta, "thoughts_token_count", None)
        if thoughts:
            usage["thoughts_tokens"] = thoughts
        return usage

    # ------------------------------------------------------------------
    # Service-specific helpers
    # ------------------------------------------------------------------

    def _load_input_images(self, prompt: ArtPrompt) -> List[Image.Image]:
        """Open every `prompt.input_images` path as a PIL Image.

        Paths resolve as written: absolute used verbatim, relative resolved
        against CWD (the tool is documented to run from project root).
        Returned images are loaded into memory so the caller can close
        the underlying files immediately — Gemini's SDK serializes the
        bytes into the request itself.
        """
        paths = getattr(prompt, "input_images", None) or []
        loaded: List[Image.Image] = []
        for raw in paths:
            p = self.config.resolve_reference(raw)
            if not p.exists():
                raise FileNotFoundError(
                    f"input_images path not found: {p} "
                    f"(from prompt '{prompt.id}')"
                )
            with Image.open(p) as img:
                img.load()
                loaded.append(img.copy())
        return loaded

    def _build_safety_settings(self):
        """Build SafetySetting list from per-model config, if present."""
        model_config = (
            self.config.config.get("genai", {})
            .get("models", {})
            .get(self.model_name, {})
        )
        safety_config = model_config.get("safety_settings", {})
        if not safety_config:
            return []

        print(f"  Applying safety settings: {safety_config}")

        category_map = {
            "harassment": types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            "hate_speech": types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            "sexually_explicit": types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            "dangerous_content": types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        }
        threshold_map = {
            "BLOCK_NONE": types.HarmBlockThreshold.BLOCK_NONE,
            "BLOCK_ONLY_HIGH": types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
            "BLOCK_MEDIUM_AND_ABOVE": types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            "BLOCK_LOW_AND_ABOVE": types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        }

        settings = []
        for category_name, threshold_str in safety_config.items():
            if category_name in category_map and threshold_str in threshold_map:
                settings.append(
                    types.SafetySetting(
                        category=category_map[category_name],
                        threshold=threshold_map[threshold_str],
                    )
                )
        return settings

    @staticmethod
    def test_connection(api_key: Optional[str] = None) -> bool:
        """Probe the API with a cheap, non-generative call.

        Iterates a single page of `models.list()` to confirm the key is
        valid and the network path is open. No tokens billed.
        """
        try:
            generator = GoogleGenAIGenerator(api_key)
            iterator = iter(generator.client.models.list())
            next(iterator, None)
            print("✓ Google GenAI connection successful")
            return True
        except Exception as e:
            print(f"✗ Google GenAI connection failed: {e}")
            return False
