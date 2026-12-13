# CLAUDE.md — AI Art Generator

Guidance for Claude Code when working on this tool.

## What it is

A generic CLI for generating AI art collections from `.prompts` files,
wrapping OpenAI's gpt-image family (`gpt-image-2.5-flare` /
`gpt-image-2.5-sunburst`, plus `gpt-image-2`, `gpt-image-1.5`,
`gpt-image-1`) and Google's Gemini image models.
Project-agnostic: paths are configurable, terminology is neutral
(`--collection`, not `--story`/`--artifact`). This is the standalone
repo (`Vhari-Maven/ai-image-generator`); it grew up in-tree under
`tools/ai_art_generator/` in digital-haze → realms-reborn → quest, and
those copies are now downstream of this one.

## Supported Models (September 2026)

The default service is **OpenAI** (`generation.default_service`); Google
GenAI is selected per file with `service: genai` or via `--service`.

**Google GenAI** — all images generated through the Gemini API's
`generateContent` endpoint (Nano Banana family):

| Model ID | Nickname | Use case |
|---|---|---|
| `gemini-nano-banana-3` | Nano Banana 3 | Released 2026-12-08, paid tier only. 1K to 8K or custom pixels, native transparent PNG, thinking levels, upscale and SVG-layering tasks, masked edits |
| `gemini-3.1-flash-image-preview` | Nano Banana 2 | **GenAI default.** Fast + advanced reasoning, strong text rendering |
| `gemini-3-pro-image-preview` | Nano Banana Pro | Highest fidelity, best text rendering, slowest/most expensive |
| `gemini-2.5-flash-image` | Nano Banana | Cheapest, lowest latency, older generation |

GA aliases also exist on the API (`gemini-3.1-flash-image`,
`gemini-3-pro-image`, `gemini-nano-banana-2.1`,
`gemini-3.1-flash-lite-image`); `models.list()` shows what a key can reach.

Levers wired from `.prompts` (header or entry) and the CLI, needing
google-genai ≥ 3.8:

- `image_size:` / `--image-size`: `512`, `1K`, `2K`, `4K`, `8K` (the K
  is normalized to uppercase), or custom `WxH` pixels on Nano Banana 3.
  Nano Banana 3 itself rejects `512` (it takes `1K`/`2K`/`4K`/`8K`/`WxH`,
  aspect between 1:8 and 8:1). 1K at 3:4 came back 864×1152.
  Custom pixels can't be sent with an aspect ratio, so the aspect ratio
  is dropped then. Unset means the model's default (1K). OpenAI's
  `size:` is ignored on GenAI.
- `thinking_level:` / `--thinking-level`: `minimal` … `xhigh`. Nano
  Banana 3 accepts only `minimal`, `medium` and `high`; `low` and `xhigh`
  are a 400 (probed 2026-12-11). Thought
  tokens land in PNG metadata as `thoughts_tokens` and are priced at the
  model's text-output rate ($7.50/M on Nano Banana 3, from 2.1's launch
  coverage, unverified).
- `remove_background: true` on Nano Banana 3 sends
  `background=TRANSPARENT` and skips rembg, like the OpenAI path; a rembg
  model name still forces the local pipeline. Older Gemini models keep
  using rembg.
- Thought parts in the response are skipped; an `image/svg+xml` part is
  written as `<stem>.svg` beside the PNG.
- `task:` / `--task` (Nano Banana 3): `upscale` upscales each of the
  `input_images` to `image_size`, keeping its shape (the config's default
  aspect ratio isn't sent), and returns one image per input (`<stem>.png`,
  `<stem>-2.png`…). The prompt text is **not** sent with it: UPSCALE plus
  a text part is a bare 400. The `.prompts` entry still needs a body line.
  `svg_layering` returns an `.svg` (named `<g id=…>` layers, text as
  `<text>`, a Google Fonts `@import`) beside a PNG preview.
- Layer decomposition (Nano Banana 3) has no parameter: send the image
  in `input_images` and ask in the prompt for N registered, full-canvas
  layers (3 to 6), naming what goes on each, with layer 0 the background
  filled in. The response holds N images, saved `<stem>.png`,
  `<stem>-2.png`…: layer 0 opaque (JPEG), the rest transparent PNG.
  Leave `remove_background` off, or every layer comes back transparent,
  layer 0 too. Billed per layer (4 layers at 1K: 4,480 tokens, $0.14).
- With `input_images` and no explicit `aspect_ratio`, the config's
  default aspect ratio is not sent, so an edit keeps its input's shape.
- `mask_image:` / `--mask-image` (Nano Banana 3): a masked edit. The first
  of `input_images` goes as `BASE_IMAGE`, the mask (white = edit, same
  size as the base) as `MASK`, other inputs untagged. The base must be
  opaque: a transparent (RGBA) base is a 400 ("Transparent (RGBA) base
  images are not supported for masked editing"). For a cut-out
  character, flatten the render on a flat gray, edit with
  `remove_background` off, then put the original alpha back on the
  result (observed 2026-12-13; the edit came back the same size, so the
  alpha lined up as is).
- `person_generation` is not on the Gemini API (unknown field on
  v1beta), so it isn't wired. `output_mime_type` is Vertex-only, so opaque
  renders may arrive as JPEG; they are re-saved as PNG and the returned
  type is kept as `mime_type` in metadata.
- The client uses API version `v1beta`: SDK 3.x defaults to `v1`, which
  rejects `image_config.background` and `.task` as unknown fields.
- Nano Banana 3 pricing in `pricing.py` ($1.50 in / $30 image out per 1M,
  ~$0.034 per 1K image) is from launch coverage, not yet checked against
  Google's pricing page.

Notes:
- Supported aspect ratios (all): `1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9, 1:4, 4:1, 1:8, 8:1`
- Each call returns one image; the generator loops internally when `--images-per-prompt > 1`
- All outputs include invisible SynthID watermark
- Imagen models and the Vertex AI path were removed when Google deprecated them — do not reintroduce without discussion.

**OpenAI** — gpt-image family via the Images API (`images.generate` /
`images.edit`):

| Model ID | Released | Quality tiers | Native transparency | Use case |
|---|---|---|---|---|
| `gpt-image-2.5-sunburst` | 2026-09-08 | auto, low, medium, high, **xhigh, max** | yes | **Default (service and model).** Most polished output; tighter control across edits. Same token price as flare, ~1.5-2x slower |
| `gpt-image-2.5-flare` | 2026-09-08 | same as sunburst | yes | Same price and features, ~50% lower latency than gpt-image-2. Pick for fast iteration loops |
| `gpt-image-2` | 2026-04 | auto, low, medium, high | **no** | Prior default; keep for reproducing older renders |
| `gpt-image-1.5` | 2025-12 | auto, low, medium, high | yes | Legacy transparent path (pre-2.5) |
| `gpt-image-1` | 2025-04 | auto, low, medium, high | yes | Legacy |

Notes on 2.5:
- Both 2.5 models bill at gpt-image-2's per-token rates (text in $5 /
  image in $8 / image out $30 per 1M), **but the quality tier names were
  remapped**: 2.5 `high` has the same output-token budget as gpt-image-2
  `medium`, and 2.5 `max` matches gpt-image-2 `high`. `medium` and
  `xhigh` on 2.5 are new intermediate tiers. Reproducing an old render
  by quality *name* gives ~¼ the tokens; match by tier budget instead
  (see the table in Field notes). Passing `xhigh`/`max` to a non-2.5
  model is a hard error in `openai_image.py` (`quality_tiers_for`), not
  a downgrade.
- `background: "transparent"` is GA on both (PNG/WebP). `opaque` is a
  new explicit value; the generator still only sends `transparent`.
- Dated snapshots (`gpt-image-2.5-flare-2026-09-08`) are accepted
  anywhere the alias is; capability + pricing lookups prefix-match.
- The Responses API adds `action`, `partial_images` (streaming) and
  `moderation: "low"`; none are wired here yet.

**OpenAI transparent-background path** — every model except `gpt-image-2`:
- Wired up via the existing `remove_background:` flag in the `.prompts` file: when
  the model supports native transparency AND `remove_background: true`,
  the OpenAI generator passes `background="transparent"` + `output_format="png"`
  natively, then **skips** the local rembg postprocess (the PNG is already
  alpha-transparent, no `-cutout.png` is written).
- For `gpt-image-2`, `remove_background: true` still routes through the rembg
  postprocess as before (writes a `-cutout.png` next to the opaque source).
- Non-bool `remove_background:` values (e.g. `remove_background: birefnet-portrait`)
  are explicit rembg-model overrides and always go through the postprocess path,
  even on transparent-capable models. Use this when you want the chroma-key
  pipeline's edge handling over the API's alpha.

Sizes — far more flexible than commonly assumed:

- **Standard presets:** `1024x1024`, `1536x1024`, `1024x1536`, plus `auto`
- **Arbitrary dimensions accepted** within these constraints:
  - Both edges multiples of 16
  - Max single edge 3840px
  - Aspect ratio between 3:1 and 1:3
  - Total pixels between 655,360 and 8,294,400 (≈ 1024×640 to 3840×2160)
  - Anything above ~2560×1440 (3.68M pixels) is marked experimental — higher quality variance
- **Pricing scales with output pixels** — bigger images cost more. At observed
  rates, a 1536×1024 character render at high (or auto-resolves-to-high)
  quality is ~$0.17; a 1024×1024 still-life at auto is ~$0.05–0.10. Pick the
  smallest size that the image actually needs.

Both the `--size` CLI flag and the `.prompts` `size:` field accept any
free-form value the model supports — there is no preset whitelist.

Sources: <https://developers.openai.com/api/docs/models/gpt-image-2.5-flare>,
<https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst>,
<https://developers.openai.com/api/docs/guides/image-generation>,
<https://developers.openai.com/api/docs/pricing>

## Environment Setup

Runs in a `uv`-managed venv. From the tool directory:

```bash
uv sync                          # Install dependencies
uv sync --dev                    # Add dev tools
```

Dependency changes: `uv add <pkg>`, `uv remove <pkg>`, `uv add --dev <pkg>`.

## API Key Configuration

Resolution order in `config.get_api_key()`:

1. **Environment variable** — `GOOGLE_AI_API_KEY` / `OPENAI_API_KEY`
2. **`/run/secrets/`** — `google-api-key` / `openai-api-key` (devcontainer bind mount)
3. **gpg-encrypted file** — `~/.secrets-enc/google-api-key.gpg` /
   `openai-api-key.gpg`, decrypted in memory via `gpg --batch -d` (needs a
   reachable gpg-agent; nothing is written to disk). Directory overridable
   with `ART_SECRETS_ENC_DIR` or `api.secrets_enc_dir` in `config.yaml`.
4. **`config.yaml`** — `api.google_ai_key` / `api.openai_key`
5. **Claude Code cloud placeholder** — when `CLAUDE_CODE_REMOTE=true` and
   nothing above gave a key, a stand-in value. The cloud environment stores
   the real key as a credential that its proxy adds to requests for
   `api.openai.com` (`Authorization: Bearer`) or
   `generativelanguage.googleapis.com` (`x-goog-api-key`), so the container
   never holds it. A missing credential shows up as a 401/403 from the API.
   That proxy also drops any response that hasn't started within about 30
   seconds, with a 502 "upstream request failed" (sunburst at `high` on a
   long prompt runs longer). So in the cloud OpenAI requests stream with one
   partial image (`openai.partial_images`, ~100 extra output tokens), which
   starts the response early.

Devcontainers decrypt the same `~/.secrets-enc/` files into podman secrets
mounted at `/run/secrets/` (see the consuming project's
`.devcontainer/secrets.list`). On a host or distrobox with the gpg-agent
socket available, step 3 makes the tool work with no further wiring.

## Project layout (configurable)

The tool reads `paths.prompts_dir` and `paths.output_template` from
`config.yaml`, defaulting to this repo's layout: `prompts/` and
`art/{collection}/`. A `config.yaml` is only needed for
machine-specific overrides.

`ART_OUTPUT_TEMPLATE` overrides `paths.output_template` from the
environment, e.g. `/mnt/project-files/art/{collection}` in a Claude Code
cloud session, where the repo's `art/` is wiped with the container. Backups
in `drafts/` follow the renders. A relative `input_images` path that isn't
found under the project root, and starts with the config.yaml template's
base (`art/`), is then looked up under the override's base, so prompts that
reference earlier renders work unchanged.

For each `--collection <slug>`, prompts are read from any `.prompts`
file at any depth under:

```
<project_root>/<paths.prompts_dir>/<slug>/
```

Generated images land flat under:

```
<project_root>/<paths.output_template formatted>/<filename>
```

`<project_root>` defaults to the current working directory; override
with `--project-root`. There is no per-type subdirectory routing —
everything in a collection lands in one directory, named by `filename:`
in each `.prompts` entry.

All three source modes land in the same place for the same collection:
`--collection joyco`, `--prompts-file prompts/joyco/x.prompts` and
`--prompts-dir prompts/joyco` each write to
`<project_root>/art/joyco/`. The collection name for the file/dir modes
is the directory name. `--output-dir` and a `.prompts` header
`output_dir:` override the template and, if relative, also resolve
against the project root. Relative `--prompts-file` / `--prompts-dir`
paths are tried under the project root first, then the CWD. Every run
(including `--dry-run`) prints `Output directory: … [source]` so you can
see where images will land before spending money. If you run from this
repo without `--project-root`, the project root *is* this repo and
output goes to `./art/<collection>/` — pass `--project-root sandbox` for
scratch work.

### Git worktrees: `paths.output_root`

Relative output paths (the template, a header `output_dir`,
`--output-dir`) are anchored at the *output root*, set by
`paths.output_root` or env `ART_OUTPUT_ROOT`:

- `project` (default): the project root, as before.
- `main-checkout`: the main checkout of the project root's git repo
  (`git rev-parse --git-common-dir`, minus `.git`). From a linked worktree
  renders and their `drafts/` backups land in the main checkout and
  outlive the worktree. Outside git, or in a bare repo, it falls back to
  the project root and says so.
- any other value: that folder (relative → under the project root).

`input_images` relative paths are looked up under the project root first
(a worktree's own copy wins), then the output root, then the
`ART_OUTPUT_TEMPLATE` base as above. They resolve against `--project-root`
when given, not the CWD. `art-generator-remove-bg --collection` uses the
same output root. The `Output directory:` line names the setting.

## Invocation

The tool reads prompts from and writes art to a *project root*, which
defaults to the current directory. Two ways to run it:

```bash
# From a consuming project's root, pointing uv at this repo
cd /path/to/your/project
uv run --project /path/to/ai-image-generator art-generator --help

# From this repo, pointing the tool at a project root
cd /path/to/ai-image-generator
uv run art-generator --project-root /path/to/your/project --help
```

For testing the tool itself, `sandbox/` in this repo is a gitignored
project root (see `sandbox/README.md`):

```bash
uv run art-generator --project-root sandbox --collection <slug> --dry-run
```

The examples below use the short in-repo form.

## Usage Patterns

**Testing connection** (uses a cheap, non-generative `models.list()` probe):

```bash
uv run art-generator --test-connection
uv run art-generator --test-connection --service openai
```

**Single image:**
```bash
uv run art-generator \
  --collection my-set --image-id base

# Higher quality with Nano Banana Pro
uv run art-generator \
  --collection my-set --image-id base --model gemini-3-pro-image-preview

# OpenAI (default gpt-image-2.5-sunburst)
uv run art-generator \
  --collection my-set --image-id base --service openai --quality high

# OpenAI fast iteration
uv run art-generator \
  --collection my-set --image-id base --service openai \
  --model gpt-image-2.5-flare --quality medium
```

**Batch:**
```bash
# Whole collection
uv run art-generator --collection my-set

# Whole collection with a 16:9 aspect override (GenAI)
uv run art-generator \
  --collection my-set --aspect-ratio 16:9
```

**Specific file or directory:**
```bash
uv run art-generator \
  --prompts-file prompts/my-set/base.prompts

uv run art-generator \
  --prompts-dir prompts/my-set/
```

**With reference images (edit / multi-image):**

Pass one or more reference images alongside the prompt to drive an
*edit* / *multi-image* generation rather than a fresh text→image roll.
On OpenAI this routes through `images.edit`; on Gemini the images are
prepended to `contents=[...]` ahead of the prompt text.

Two ways to specify inputs:

1. **In the `.prompts` file** — add an `input_images:` key to the file
   header (file-level default) or to a per-entry block (overrides header).
   Comma-separated list, paths resolved as written (absolute used verbatim,
   relative resolved against CWD — i.e. project root).

   ```
   ---
   service: openai
   model: gpt-image-2
   quality: high
   input_images: web/public/img/joyco-magazine-ad/jx7-hero.png
   ---
   ```

2. **CLI override** — `--input-image PATH` (repeatable). Wins over any
   `input_images:` set in the file. Useful for one-off edits without
   editing the source `.prompts`:

   ```bash
   uv run art-generator \
     --prompts-file prompts/experiments/outfit-swap.prompts \
     --input-image web/public/img/joyco-magazine-ad/jx7-hero.png
   ```

Multiple inputs (multi-image compositing — see §2 of `docs/gpt-image-2.md`
for the "Image 1: ..., Image 2: ..." pattern) are supported by listing
multiple paths in the comma-separated value or by repeating `--input-image`.
Order is positionally significant.

When `input_images` is empty (default), behavior is unchanged: text→image
generation as before.

Transparent references are cleaned before upload (OpenAI): RGB under fully
transparent pixels is zeroed. Cut-out renders keep a faint coloured glow
there, invisible but read by the model, and references carrying it came
back with a dark half-transparent backdrop the native background removal
couldn't cut away (observed 2026-10-03, gpt-image-2.5-sunburst; the same
references cleaned came back clean). Opaque references are sent as-is.

## Reverse direction: image → .prompts

`prompts-from-image` reads an image's embedded PNG metadata (the same fields
this tool writes on save) and emits a `.prompts` file. Useful when you want
to tweak an existing image's prompt and re-run, or recover a `.prompts`
source that was discarded.

```sh
# print to stdout
uv run prompts-from-image <image.png>

# write to a file
uv run prompts-from-image <image.png> \
  -o prompts/<collection>/characters/<name>.prompts
```

Flags: `-o/--output` to write (errors if exists), `--force` to overwrite,
`--id <slug>` to override the filename-derived entry id.

Carries over verbatim: prompt body, description, model, size, quality,
style, and infers `service` from the `generator` field. Leaves `title`
and `tags` as TODO placeholders for the user to fill in. Errors if the
image has no `prompt` metadata field (i.e. wasn't generated by this tool
or had its metadata stripped). Prints a stderr warning if the embedded
service and model fields look mismatched (e.g. `generator: OpenAI` with
`model: gemini-…` — typically means the metadata was edited).

## Dependencies

Runtime: `google-genai`, `openai`, `Pillow`, `python-dotenv`, `PyYAML`, `tqdm`, `requests`.
Dev: `pytest`, `black`, `ruff`.

## File Structure

```
ai-image-generator/
├── .venv/                   # venv (gitignored)
├── sandbox/                 # gitignored project root for local testing
├── art_generator.py         # CLI entry point
├── prompts_from_image.py    # reverse-direction CLI (image → .prompts)
├── backup.py                # <output_dir>/drafts/ backups before overwrite
├── config.py                # Config loader (env → /run/secrets → gpg → yaml)
├── config.yaml              # Runtime config (gitignored)
├── config.yaml.example
├── pricing.py               # Per-model token rates → per-image cost lookup
├── list_models.py           # `list_models` — Google API model dump (debugging)
├── pyproject.toml
├── generators/
│   ├── base_generator.py    # Batch threading, save/metadata, post-process hook,
│   │                        # parameter resolution, cost lookup
│   ├── google_genai.py      # Gemini generateContent (Nano Banana 3 / 2 / Pro)
│   └── openai_image.py      # OpenAI gpt-image-2.5 / 2 / 1.5 / 1
├── postprocess/
│   ├── __init__.py          # Stage registry — register new stages here
│   ├── pipeline.py          # PostprocessStage protocol + run_pipeline driver
│   ├── stages.py            # Concrete stage wrappers (RemoveBackgroundStage)
│   ├── remove_bg.py         # rembg + chroma-key knockout/spill/dead-pixel/trim
│   ├── remove_bg_cli.py     # `art-generator-remove-bg` standalone CLI (single + batch)
│   ├── reproject.py         # group stage: decomposed layers → stack matches input
│   └── reproject_cli.py     # `art-generator-reproject-layers` standalone CLI
├── prompts/
│   └── parser.py            # `.prompts` file format spec + parser
└── tests/                   # pytest; `uv run pytest -q tests`
```

### Subclass contract for new generators

To add a third provider, subclass `BaseGenerator` and implement:

- `generate_image(prompt, output_dir, num_images, **call_kwargs) → List[str]` —
  do the API call(s), save with `_save_image_with_metadata`, run
  `_run_postprocess`.
- `_extract_usage(response) → {input_tokens, output_tokens, total_tokens}`
  (any value may be `None`).
- `_service_metadata(*, prompt, response, request_params, usage) → dict` —
  return the service-specific PNG metadata fields (e.g. size/quality/style).

Set the class attributes `service_name`, `generator_label`, and `max_workers`.
Everything else (batch threading, parameter resolution, save/backup,
cost lookup, output-dir resolution) is inherited.

## Post-processing

Post-processing runs as a **pipeline of stages**. After every successful
image save, generators call `BaseGenerator._run_postprocess(prompt, save_path)`,
which delegates to `postprocess.run_pipeline(image_path, prompt, config)`.
The pipeline walks every registered stage in declared order, asks each
`applies(prompt)` (reads a `.prompts` switch — per-entry value, else the
file header), and runs
`apply()` for the ones that opt in.

Stages today (registration order = execution order):

1. **`RemoveBackgroundStage`** — gated by `remove_background:`. Runs
   rembg + chroma-key cleanup, writes `<stem>-cutout.png`.
2. **`PixelArtKnockoutStage`** — gated by `pixel_art_knockout:` (value
   = chroma color spec, e.g. `"#FF00FF"` / `magenta` / `255,0,255`).
   Hard-alpha knockout tuned for pixel art, writes `<stem>-cutout.png`.
3. **`SliceStage`** — gated by `slice_grid:` (value = `<cols>x<rows>`
   plus optional space-separated flags: `bbox` / `grid` / `uniform` /
   `padding=N`). Slices the source — or its cutout if a knockout
   stage produced one — into per-cell PNGs at `<stem>-sprites/` next
   to the source, named `<stem>_{idx:02d}.png` in row-major order.
   Examples: `slice_grid: 4x2`, `slice_grid: 4x2 uniform`,
   `slice_grid: 4x2 grid padding=4`.

One **group stage** runs after those, once per response on all its
images (the layers of a decomposition), whether or not the background
was native:

4. **`ReprojectLayersStage`**: gated by `reproject_layers:`. Rebuilds
   the layers so they stack back into the first of `input_images`,
   writing `<stem>-reproj.png` beside each layer. See *Layer
   decomposition workflow* below. Group stages register with
   `register_group()` and implement `apply_group(paths, reference,
   prompt, config)`; the Gemini generator calls them
   (`_run_group_postprocess`).

Every stage switch (`remove_background:`, `pixel_art_knockout:`,
`slice_grid:`, `reproject_layers:`), like `service:` / `model:`, may be set in the file header
or in an entry block; **the entry value wins**, so a mixed file can set
`remove_background: true` in the header and `remove_background: false`
on the one opaque scene. Off values are `false`, `no`, `0`, `off`,
`none`, `null`.

Deeper docs for `RemoveBackgroundStage`, gated by `remove_background:`.
Truthy values (`true`, `yes`, …) run with config defaults; any other
string is treated as a rembg model-name override (e.g.
`birefnet-portrait`); off values or omission skip the stage. On success, writes a sibling
`<stem>-cutout.png` next to the source.

**Failures are non-fatal.** A stage's `apply()` raising prints a warning
and the pipeline moves on. The original image is always saved
successfully first.

**Configuration lives in YAML, not the CLI.** All tunables for
`postprocess.remove_background.*` (model, chroma-key color, tolerances,
dead-pixel threshold, trim) come from config.yaml. The `.prompts` header
field is a switch only — there are no CLI flags for the tuning knobs by
design, because the chroma-key and dead-pixel parameters are
interrelated and shouldn't drift between ad-hoc invocations and
pipeline runs.

### Adding a new stage

1. Implement the `PostprocessStage` protocol — `name: str`,
   `applies(prompt) -> bool`, `apply(image_path, prompt, config) -> None`.
   Live in `postprocess/stages.py` (or a separate module if it grows).
2. Add a matching `Optional[str]` field to `PromptsFileHeader` in
   `prompts/parser.py`. The convention is "field name = stage name = the
   `.prompts` header key the user types."
3. Register the stage in `postprocess/__init__.py`. **Order of
   registration = order of execution** — when a stage transforms the
   image (e.g. upscale before bg-removal vs. after), this ordering is
   load-bearing.

The auto-during-generation path picks up the new stage automatically.
Standalone CLIs are stage-specific (see `remove_bg_cli.py`) — wire one
up if the stage has its own knobs (model A/B, debug dumps, custom
output path) that don't fit the pipeline abstraction.

### Standalone CLI

`art-generator-remove-bg` runs the bg-removal stage independently of
generation. Same YAML config, same code path inside `remove_bg.py`.
Three input modes:

```bash
# Single image
art-generator-remove-bg <image.png>
art-generator-remove-bg <image.png> -o <output.png>
art-generator-remove-bg <image.png> --models isnet-anime,birefnet-massive

# Batch — every PNG in a directory (skips *-cutout*.png siblings)
art-generator-remove-bg <directory>

# Batch — every PNG in a collection's output directory
art-generator-remove-bg --collection <slug>
```

Batch defaults to overwriting existing `<stem>-cutout.png` files
(`backup: true` in config saves the prior cutout to a sibling `drafts/`
directory, the same place `output.create_backups` puts prior renders). Pass `--skip-existing`
to skip files that already have a cutout. Useful for tuning chroma-matte
parameters in `config.yaml` and re-processing a whole collection.

**Dependency group.** `rembg` and friends live in the `bg-removal`
dependency group (PEP 735), listed under `[tool.uv.default-groups]` so
a plain `uv sync` in this repo installs them automatically. They are NOT
included when this tool is consumed as a library from another project. If a user removes the group manually
and then triggers bg removal, they get a friendly `BgRemovalNotInstalled`
message with the install command.

## Layer decomposition workflow

Splitting a finished render into layers for a game rig (a dressable
character, expression layers, a scene's furniture) on Nano Banana 3.

1. **Prompt the split.** `input_images:` the render, `image_size:` its
   scale (`2K` for a full figure), `remove_background: true` for a
   cut-out character (off for an opaque scene). Ask for N registered,
   full-canvas layers (3 to 6), bottom first, and name everything that
   goes on each; anything unnamed is dropped. For a character's base,
   say what it wears and that it fits *inside* the outfit's coverage,
   and name the skin that must stay bare (a slit, the midriff).
   Facial features are too small at full-body scale: split a face from a
   face crop in its own request.
2. **Re-project.** Add `reproject_layers: true`, or run it afterwards:

   ```bash
   art-generator-reproject-layers <render.png> <layer.png>
   ```

   (one layer path picks up its `-2`, `-3`... siblings). The model's
   layers get the structure right but not every pixel: an outfit paints
   fabric the render never showed, hems land a few pixels off, a base
   redraws skin a little differently. The render is ground truth for
   what it shows, so the stage keeps from the model only *which layer
   is in front* at each pixel (the topmost layer whose removal makes the
   stack match the render worse) and *what is hidden* (a layer's own
   painting under the layers above), and copies every visible pixel from
   the render into the layer that owns it. The stacked `-reproj` layers
   rebuild the render to well under 1/255 on average.
3. **Check the seams.** They sit inside lower layers, where the render's
   pixels meet the model's hidden painting (a tattoo that doesn't carry
   across, a strap's ghost on a foot), and show only when an upper layer
   comes off. Fix one with a masked edit of that layer (`mask_image:`
   over the seam, the layer in `input_images`), ~$0.04 at 2K.

Tuning lives in `postprocess.reproject_layers` (`tolerance`,
`min_island`) in config.yaml, shared by the stage and the CLI.

## Troubleshooting

**"Module not found":** run `uv sync`, and always invoke via `uv run`.

**"API key not found":** verify the resolution chain — env var,
`/run/secrets/<provider>-api-key`, `~/.secrets-enc/<provider>-api-key.gpg`
(try `gpg --batch -q -d` on it by hand; a pinentry prompt means no agent),
or `config.yaml`.

**"Connection refused" / "Connection error":** if running inside a
firewalled devcontainer, its allowlist must include `api.openai.com`,
`generativelanguage.googleapis.com`, and (for rembg model downloads)
GitHub release hosts. See the consuming project's `.devcontainer/`.

**Import errors with Google SDK:** use `google-genai` (not `google-generativeai`);
import as `from google import genai`.

## Performance & Threading

- Google GenAI: up to 8 concurrent threads (within the 50 RPM default quota)
- OpenAI gpt-image-*: up to 5 concurrent threads (Tier 1: 5 images/minute, 100K TPM)
- Failures are isolated per prompt — one failure doesn't halt the batch

## Integration Notes

- `--dry-run` previews without generating
- PNG metadata (prompt, description, model, timestamp) is embedded in every saved image
- `test_connection` uses cheap `models.list()` probes — does NOT generate billable images

## Running from Claude Code

Real generation calls take real time. Observed on 2026-09-11 (single
image, edit path adds a few seconds): gpt-image-2.5-flare 15–25s at
medium/high; gpt-image-2.5-sunburst 20–50s, ~1.5–2× flare; gpt-image-2
30–40s. Batches run up to 5 wide on OpenAI and scale roughly linearly
beyond that. **Always run actual generation calls with
`run_in_background: true`** and continue the conversation while they finish;
Claude Code will be notified on completion. Foreground-blocking on a
multi-image batch wastes the user's session.

Exceptions — these stay foreground because they're fast and you need the
output to make the next decision:

- `--dry-run` previews
- `--test-connection` probes
- `--list-collections`

Rule of thumb: if the call hits the image API for real, background it.

### When to use `--dry-run`

`--dry-run` is for **verifying the tool itself** after a config change,
parser change, or override-resolution change — confirm prompts are loading,
service/size/quality resolve as expected, output paths are right.

It is NOT a workflow step during normal art-creation iteration. When the
user is iterating on a prompt's content, do not propose a dry-run before
each generation; just run the real generation in the background. Only
reach for dry-run when the tool's plumbing has changed and you want to
verify the new resolution behavior before spending money.

## Prompting Nano Banana 3

Learned on 2026-12-11 to 12-13 from about 25 renders of one fatesworn
character (Syn), compared with her approved sunburst concept. Treat these
as first findings; most variants were one roll each. Fuller notes:
<https://claude.ai/artifact/SNSnCYVQ2w1PbGWQsWUVQm>.

**Don't port sunburst prompts as they are.** The same prompt gives a
different register of art. Sunburst drifted toward its own taste
(semi-realistic, manhwa-like faces, ~9-head proportions, soft blended
shading, a muted warm palette) whatever the prompt said. NB3 does what
the words say: our "anime game character art … cel shading … large
expressive eyes" came out as classic anime and gacha art (big bright
eyes, ~7.7 heads, hard cel, saturated, glossy). On NB3, say the things
sunburst supplied for free.

**Start minimal and build up.** Google's own guidance for NB3 is "a
narrative scene, not keywords": one paragraph, subject + action +
setting + composition + style. A three-sentence prompt with a one-line
style anchor already gave the same rendering as the sunburst prompt's
Art Style / Framing / Lighting blocks. Add layers (palette, outfit,
props) one at a time; a prompt about a third the length of the sunburst
one matched it on design. Phrase things positively and keep negatives
for clean exclusions. Unsaid parts get a genre default: "a student at an
academy of magic" with no outfit given got a school uniform.

**The style sentence is the main lever, and the look has separate
dials.**
- Register: "semi-realistic anime illustration, like a Korean manhwa or
  a fantasy RPG character portrait" moved NB3 most of the way to
  sunburst's look. Rewording an anime-cel line with stronger cel terms
  changed nothing.
- Face: set by how the eyes are described. "Narrow almond-shaped eyes
  with a heavy upper lash line" gives a mature face; any "anime eyes"
  snaps back to classic anime.
- Rendering: "soft shading over cel-shaded forms", "muted, warm
  palette", "matte finish" move in small steps.
- Proportions: style words don't move them. A sentence of its own
  ("tall, elegant fashion-illustration proportions, about nine heads
  tall, with long legs") took Syn from 7.7 to ~8.1 heads.
- Expression: needs a sentence of its own ("proud and a little haughty:
  one eyebrow raised, a faint, knowing smirk, chin slightly lifted"); a
  short tag gave a pleasant smile.

**Details are literal.** "Bold and thick-lined" tattoos came out as
heavy tribal blocks and "fine" ones faint; "solid jet-black ink,
medium-weight lines that stand out crisply" plus a part-by-part coverage
list gave the intended weight. Hexes nudge more than dictate and render
near face value (sunburst had darkened our oxblood toward brown). Tie
each accent color to a part, or it lands somewhere arbitrary. Don't give
two pose instructions that pull against each other: "weight on one leg"
lost to a framing line asking for hips and feet square to the viewer.

**Style range.** Anime sub-styles (gacha splash, atsunuri, visual-novel
sprite, Art Nouveau, 90s cel, toon 3D) moved the face, line and finish
but stayed close to NB3's house look; 90s cel and Western painterly
moved most. Other media (high-poly 3D, classical oil, Western comic ink,
ink and watercolor) each read as their own medium with the design
intact; 3D and oil drifted back to realistic proportions. A "gacha"
style sentence also took liberties with the design (a thigh slit, a
skirt in motion).

**Resolution and thinking.** NB3 has no quality tier. 2K adds real
detail over 1K (finer hair, lashes, engraving), not just pixels, for
~$0.015 more. `thinking_level: high` used 3 to 4× the thought tokens
(4,667 to 6,510 vs ~1,500 to 2,000), took 2 to 2.4× as long (32 to 41 s
at 2K) and showed no gain in rendering; on one roll it followed the
outfit text more literally where default thinking let the style add a
slit. Thought tokens are billed: at the default level they add ~$0.013
to $0.03 a render. Leave thinking at the default for character art.

## Field notes (observed 2026-09-11, gpt-image-2.5 launch week)

Things learned from real runs that the API docs don't tell you.

**Cost is driven by quality × size, not by model.** Flare and sunburst
returned byte-identical token counts on every paired render (six pairs),
so they cost the same; sunburst is just slower and a little more
finished. `high` spent ~4× the output tokens of `medium` at the same
size (1024²: 439 → 1756 tokens, $0.013 → $0.053). Text-heavy work
(badges, lockups) needs `high`; scenes without small text are usually
fine at `medium`.

**2.5 quality names ≠ gpt-image-2 quality names.** Output tokens from
OpenAI's calculator (2026-09-12), verified against `usage` on real
renders. The token count is deterministic per (model, quality, size).

| Size | gpt-image-2 low / med / high | 2.5 low / med / high / xhigh / max |
|---|---|---|
| 1024×1024 | 196 / 1,756 / 7,024 | 196 / 439 / 1,756 / 3,122 / 7,024 |
| 1024×1536 | 158 / 1,372 / 5,488 | 158 / 343 / 1,372 / 2,459 / 5,488 |
| 2048×3072 | 365 / 3,184 / 12,736 | 365 / 796 / 3,184 / 5,705 / 12,736 |

So gpt-image-2 `medium` ≡ 2.5 `high` and gpt-image-2 `high` ≡ 2.5
`max`. An old `high` render at 2048×3072 (12,736 tokens, ~$0.39) is a
2.5 `max` render, not a 2.5 `high` one (3,184 tokens, ~$0.10). Note
also that portrait 1024×1536 costs *fewer* tokens than square 1024×1024
at every tier; the guide says non-square sizes "can sometimes produce
fewer output tokens". Don't estimate from pixel area.

**Sunburst takes color and lighting words literally.** Compared with
gpt-image-2 on the same prompt it obeys `LIGHTING:` and adjectives like
"pastel" or "pink-tinted key light" much more strongly, which flattened
and desaturated a character set that gpt-image-2 rendered punchy. What
fixed it: lead with the style constraint, pin key colors with hex values
(cloth *and* skin base/highlight/shadow), and keep lighting neutral
unless a tint is actually wanted. It also over-obeys anti-childlike
face language ("adult bone structure", "eyes at the midline") into a
visibly older character; state the target age directly ("designed to
look about 25, youthful anime face") instead. Strict "two-tone cel, no
gradients" removes skin sheen entirely; ask for three tones plus a
specular sheen if the reference had one.

**Transparency is a parameter, not a prompt.** `remove_background: true`
sends `background="transparent"`; the prompt should still say
"isolated subject, no ground shadow, no background" so nothing gets
baked into the opaque region. gpt-image-2 has no such parameter and,
asked for "no background", paints a fake grey/white checkerboard in an
RGB image — the local rembg pipeline handles that case. On 2.5 the
returned alpha tops out at ~254 (subject ≈1% translucent); harmless
for most uses. Never set the flag on a full scene: the API returns a
uniformly semi-transparent image. Per-entry `remove_background: false`
opts a scene out of a header-level `true`.

**Reference images work well through `images.edit`.** A UI screenshot
containing several vehicles yielded scenes with exactly the named
subjects, faithful colors/markings, and no interface or text leakage,
across painterly / cel / low-poly styles. Name the subjects by their
distinguishing features in the prompt and end with an explicit
"no interface, cards, icons, text, letters, numbers or logos" line. The
reference costs ~1,150 input tokens per call.

**Open briefs converge.** Given full creative freedom on an Air Force /
Space Force mark, flare and sunburst independently produced the same
concept (delta/jet + orbit ring + globe, navy/steel). For a spread of
directions, use `-n 3` or steer the brief; one roll per prompt won't
show variety.

**Don't write negative prompts for things the model hasn't seen.**
Listing motifs to avoid (from a reference the model never received)
both wastes tokens and can nudge the model toward them. State the
positive register instead; keep only constraints that are properties
of the result ("must not be mistakable for an official seal").

**Nano Banana 3 first runs (2026-12-11, fatesworn prompts).** One roll
each. The tokens look fixed per size: 1,120 output tokens at 1K and 1,680
at 2K (~$0.034 / ~$0.050), plus 400 to 4,000 thought tokens at the
default thinking level (later runs, see *Prompting Nano Banana 3*). 6 to 14 seconds each, well under the cloud
proxy's 30-second limit. A face-expression edit of a 1024×640 crop
(`image_size: 1024x640`, reference in `input_images`) kept every pixel
off the face and changed only the expression, as good as sunburst's
edits. A long, exacting character prompt kept the design but dropped
some hard constraints that sunburst honored, such as "no slits" on a skirt
and the neckline, and framed the figure smaller (that prompt was tuned
for sunburst; see *Prompting Nano Banana 3*). Opaque renders came back as
JPEG (`mime_type: image/jpeg`; transparent ones are PNG), but the noise
is slight: on the face edit's flat gray the render differed from the
reference by at most 4/255 (mean ~1), well under a layer-diff threshold.

**Nano Banana 3 tasks (2026-12-11).** A masked edit (close the eyes,
mask over the eyes of a 1024×640 face crop) changed almost nothing
outside the mask: 0.3% of outside pixels moved more than 12/255, all in
a thin band at the mask's edge. $0.037. Upscaling that crop to `2K` gave
2048×1280 in 12 s for $0.050, with no thinking tokens. SVG layering of a
flat crest took 48 s, which the cloud proxy let through (a response
already streaming isn't cut), and returned clean, named, hand-editable
SVG (48 paths, live text), but spent 9,642 output + 3,501 thought tokens.
The tool prices those as image output (~$0.29); if SVG bills at a
text-output rate, the real cost is lower. Keep SVG layering for flat
graphic work.

**Nano Banana 3 layer decomposition (2026-12-11).** The bench
background (1536×1024) split into 4 prompted layers (room, cabinets,
benches, small objects) in 28 s for $0.14, at 1248×832. Layer 0 had the
furniture removed and the floor and walls filled in convincingly; the
other layers were clean cutouts that stacked back into the picture. It
dropped things the prompt didn't name: the hanging lamps, the rug and the
window plants were in no layer. Name every element you want kept. The
first try sent the default 1:1 aspect ratio and came back square and
reframed, which is why edits now skip it.

**Decomposing a character (2026-12-11).** A full-body Varro render
(1664×2496, transparent) split into 5 layers (base, outfit, jewelry,
eyes and brows, mouth) in 65 s for $0.25. Base, outfit, jewelry and
mouth lined up with the input, but the eyes came back as a huge close-up
across the canvas, and the base lost the nose. Facial features are too
small at full-body scale. On a 1024×640 face crop (`image_size:
1024x640`, `remove_background: true`) a 3-layer split (face base with
the features painted out, eyes and brows, mouth) lined up exactly: the
stacked layers differ from the input by ~1/255 on average. 16 s, $0.10.
Decompose faces from a face crop, one job per request. Then a masked
edit of the same crop (eyes-and-brows box plus mouth box, cut from the
decomposed feature layers' bounding boxes, ~12% of the crop) made a
teasing expression that changed 0.16% of pixels outside the mask. The
masked region, feathered and laid on the blank base, gives an expression
layer that sits seamlessly in place. $0.037 per mood. Take the boxes
from alpha > 200 and drop specks: the feature layers carry faint stray
alpha across the canvas.

**Decomposing clothes (2026-12-11).** Varro's full-body render split
into 3 layers (base, outfit, jewelry) at 2K in 40 s for $0.15, stacking
back to within ~2/255 on average. Ask for underwear that fits *inside*
the outfit's coverage and name the skin that must stay bare (a slit, the
midriff): an earlier "underlayer to mid-thigh" showed through the skirt's
slit. The outfit layer still paints hidden fabric (the skirt's back panel
behind the slit leg). Re-projecting the layers onto the input
(`reproject_layers`, see the workflow above) fixed that for free: the
stack went from ~9/255 off on visible pixels to 0.00.

**Known gap:** `image_input_tokens` in PNG metadata is unset on the
edit path because the SDK's usage object didn't expose the
text/image split as expected, so reference-image tokens are priced at
the text rate (~$0.003/image undercount). See `_extract_usage` in
`generators/openai_image.py`.
