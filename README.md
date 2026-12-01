# Code as Pixels

**Closed-Loop Programmatic Pixel Control for Frozen Flow-Matching Text-to-Image (T2I) and Image Editing (TI2I) Models.**

A vision-language agent inspects intermediate denoising trajectories or source images, writes short sandboxed Python (`PIL` / `numpy` / `cv2` / NPR primitives) programs that edit pixels directly, and steers a **frozen** flow-matching model (`FLUX.1-dev`, `Qwen-Image`, `SD3.5-Medium`, or `FLUX.2-dev`) to render photorealistic or stylized results — with **zero model fine-tuning**.

> **Roadmap**
> - [x] Unified T2I & TI2I codebase and CLI (`code-as-pixels`)
> - [x] Interactive T2I Trajectory Tree Studio (`code-as-pixels studio`: Live AI Takeover + Human-in-the-Loop branching + Offline Explorer + Standalone HTML export)
> - [ ] Project blog & interactive showcase website *(coming soon)*

---

## How It Works

### 1. Text-to-Image (`t2i`) — Mid-Trajectory Rewind & Masked Re-Entry
1. Run one standard Euler ODE pass with a frozen flow-matching model, caching intermediate latent states $(x_k, v_k)$ and one-step denoised previews $\hat{x}_0 = x_k - \sigma_k v_k$ along a **filmstrip** (default steps `15, 25, 34, 42` + final step `50`).
2. A VLM controller inspects the filmstrip against the prompt (object presence, exact counts, attribute/color binding, spatial relations).
3. If a defect exists, the VLM selects an `edit_step` and `reentry_step`, authors a sandboxed `edit_image(img)` Python script that fixes the preview pixels directly, and chooses re-entry noise controls (`eps_mode`, `sde_steps`, `eta`, `sde_region`).
4. The edited preview is re-encoded and injected via **masked latent re-entry**, preserving untouched regions while re-denoising to completion (up to 2 closed-loop rewind rounds).

### 2. Instruction-Guided Image Editing (`ti2i`) — Closed-Loop 4-Knob Flow Rendering
1. **Round-0 Planner**: A VLM examines the source image and editing instruction, chooses a semantic region mode (`draft_mask`, `global`, `head_soft_mask`, `person_soft_mask`, or `bg_only_keep_person`), writes parallel contrastive prompts `(src_prompt, tar_prompt)`, configures a 4-knob single-channel flow renderer `(mode, start_step, lam, tar_cfg, beta)`, and optionally writes a 2D pixel-code draft (using `PIL`/`cv2` or pre-loaded deterministic NPR `style_filters as sf`).
2. **Frozen Flow Rendering**: Renders via `unified_lambda` (fixed-noise ODE interpolating between free synthesis and source-trajectory anchoring), `flowedit_fresh` (fresh-noise contrastive FlowEdit), or lossless `code_only`, followed by zero-seam compositing outside the edit region.
3. **Closed-Loop Review (up to 3 rounds)**: The VLM inspects `(source, code_draft, rendered_output)` and chooses `ACCEPT`, `TUNE_SAMPLER`, `REVISE_CODE_AND_RERUN`, or `CHAIN_CODE_ON_OUTPUT`.

---

## Installation

Requires Python 3.10+ and an NVIDIA GPU (PyTorch with CUDA).

```bash
git clone https://github.com/Hongyang-Du/code_as_pixels.git
cd code_as_pixels

# Option A: using uv (recommended)
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install -e .

# Option B: using pip
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Verify your environment, GPU VRAM, and auth status:

```bash
code-as-pixels check
```

---

## Model & VLM Setup

### 1. Frozen Flow-Matching Backbones

| Alias | HuggingFace Model ID | Tasks | Default Res / Steps | Min GPU VRAM | Access |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `flux` | [`black-forest-labs/FLUX.1-dev`](https://huggingface.co/black-forest-labs/FLUX.1-dev) | T2I, TI2I | 1024 px / 50 (T2I), 28 (TI2I) | ~32 GB (T5 auto-offloaded) | Gated (accept license + `HF_TOKEN`) |
| `qwen` | [`Qwen/Qwen-Image`](https://huggingface.co/Qwen/Qwen-Image) | T2I, TI2I | 1024 px / 50 (T2I), 40 (TI2I) | 48 GB (auto CPU/GPU swap) or 80 GB | Public |
| `sd35` | [`stabilityai/stable-diffusion-3.5-medium`](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | T2I | 512 px / 40 | ~16 GB | Gated (accept license + `HF_TOKEN`) |
| `flux2` | [`black-forest-labs/FLUX.2-dev`](https://huggingface.co/black-forest-labs/FLUX.2-dev) | T2I | 1024 px / 50 | 80 GB | Gated (accept license + `HF_TOKEN`) |

> **48 GB GPU support for `Qwen/Qwen-Image`:** `QwenImageBackbone` automatically detects GPUs with `< 65 GB` VRAM (e.g. RTX 6000 Ada / L40S) and swaps `text_encoder` (~15 GB) and `transformer` (~41 GB) at the component level (peak VRAM ~44 GB). Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when running on 48 GB GPUs.

Download weights once (optional — otherwise `diffusers` downloads on first run):

```bash
export HF_HOME=/path/to/hf_cache      # pick a disk with >= 100 GB free
export HF_TOKEN=hf_...                # required for gated BFL / Stability models

# Download specific backbones into HF cache
code-as-pixels download-models flux qwen

# Or materialize standalone local directories
code-as-pixels download-models flux qwen --local-dir ./models
```

To point `code-as-pixels` to local model directories (or offline snapshots), pass `--model-path /path/to/model` on the CLI or export:

```bash
export CAP_MODEL_FLUX=/path/to/models/flux
export CAP_MODEL_QWEN=/path/to/models/qwen
export CAP_MODEL_SD35=/path/to/models/sd35
export CAP_MODEL_FLUX2=/path/to/models/flux2
```

### 2. Vision-Language Agent Backend

Two structured-output VLM backends are supported:

- **OpenAI Responses API (`--vlm-backend openai`, default)**
  ```bash
  export OPENAI_API_KEY="sk-..."
  # Optional: override model or OpenAI-compatible endpoint
  export CAP_VLM_MODEL="gpt-6.2-sol"
  # export OPENAI_BASE_URL="https://..."
  ```
  Includes a thread-safe hard USD budget guard (`--budget 20.0`) that checks worst-case cost before every call.

- **Hardened Codex CLI (`--vlm-backend codex`)**
  Uses an authenticated local `codex` CLI (`~/.codex/auth.json`) with read-only sandboxing, all tools/web-search disabled, neutral temp image copies, and fail-closed JSON event auditing.

---

## CLI Usage

### Text-to-Image (`code-as-pixels t2i`)

**Single prompt:**
```bash
code-as-pixels t2i \
  --prompt "Three red apples to the left of a blue ceramic mug on a wooden table" \
  --backbone flux \
  --strategy filmstrip \
  --vlm-backend openai \
  --vlm-model gpt-6.2-sol \
  --out outputs/t2i_demo
```

Supported strategies (`--strategy`):
- `filmstrip` *(default)*: 2-round multi-snapshot rewind gallery over cached previews (`steps 15, 25, 34, 42` + final).
- `adaptive`: Single-pass online adaptive checkpoint controller with dynamic `reentry_step` and `next_stop_step`.
- `multi-proposal`: Proposes 3 diverse rewind repairs from the filmstrip, renders each branch, and selects the best output.

**Batch JSONL manifest (multi-GPU sharded + multi-threaded VLM overlap):**
```bash
# prompts.jsonl format: one JSON object per line, e.g. {"prompt": "a photo of four yellow buses"}
CUDA_VISIBLE_DEVICES=0 code-as-pixels t2i \
  --manifest prompts.jsonl \
  --backbone qwen \
  --strategy filmstrip \
  --samples 4 \
  --threads 4 \
  --shard 0 --nshards 4 \
  --out outputs/t2i_batch
```

---

### Interactive T2I Trajectory Tree Studio (`code-as-pixels studio`)

Explore how agent-authored pixel code steers diffusion trajectories in a clean, light editorial web interface — supporting both **Autonomous AI Takeover** (`Filmstrip Rewind` or 3-branch `Multi-Proposal Tree`) and **Human-in-the-Loop Steering** (click any intermediate noisy step, add a natural-language instruction, preview/edit the Python pixel code in `<2s`, and fork a new denoised branch):

```bash
# 1. Zero-GPU interactive demo / offline explorer (works on any laptop)
code-as-pixels studio --demo --port 7860

# 2. Offline replay of any saved T2I run (automatically adapts trace.json or tree.json)
code-as-pixels studio --dir outputs/t2i_demo --port 7860

# 3. Live GPU Interactive Studio (generate base trajectories, AI Takeover, & Human Forking)
code-as-pixels studio --live --backbone flux --dir outputs/studio_session --port 7860

# 4. Export any trajectory tree as a single self-contained offline HTML file
code-as-pixels export-tree --dir outputs/t2i_demo --out trajectory_demo.html
```

---

### Instruction-Guided Image Editing (`code-as-pixels ti2i`)

**Single image edit:**
```bash
code-as-pixels ti2i \
  --image examples/portrait.jpg \
  --instruction "Turn this into a warm hand-painted watercolor illustration while keeping the person's face recognizable" \
  --backbone qwen \
  --profile v2 \
  --max-rounds 3 \
  --vlm-backend openai \
  --vlm-model gpt-6.2-sol \
  --out outputs/ti2i_demo
```

**Multi-image composition edit:**
```bash
code-as-pixels ti2i \
  --image img1.png img2.png \
  --instruction "Place the ceramic vase from the left image onto the wooden desk in the right image" \
  --backbone qwen \
  --out outputs/ti2i_multi
```

Profiles (`--profile`):
- `v2` *(default)*: 5 pure-OpenCV semantic masking modes (`draft_mask`, `global` + optional face `preserve_box`, `head_soft_mask`, `person_soft_mask`, `bg_only_keep_person`), 10 pre-loaded NPR & TPS primitives (`style_filters as sf`), optional Cholesky reference-palette control (`--disable-style-ref-color` to toggle off), and positive-target prompt hygiene.
- `v1`: Classic 2-mode (`global` / `draft_mask`) closed-loop runner on `flux` or `qwen`.

**Batch benchmark evaluation:**
```bash
# 1. Prepare standardized benchmark JSONL manifests (GEdit-Bench v1, ImgEdit-Bench, RISEBench++, GEditBench v2)
code-as-pixels prepare-benchmarks \
  --data-root ./data \
  --benchmarks gedit_v1,imgedit_basic,risebench_pp,gedit_v2

# 2. Run sharded multi-GPU editing (resumable: skips completed cases automatically)
NGPUS=4
for ((g=0; g<NGPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    code-as-pixels ti2i \
      --manifest ./data/imgedit_bench/imgedit_basic.jsonl \
      --benchmark imgedit_basic \
      --backbone qwen \
      --profile v2 \
      --workers 3 \
      --shard $g --nshards $NGPUS \
      --out outputs/imgedit_qwen &
done
wait
```

---

## Output Layout

Every run writes self-contained artifacts designed both for quick inspection and for the upcoming offline trajectory visualizer:

```text
outputs/t2i_demo/
├── plain.png                  # Unedited baseline from identical seed
├── final.png                  # Final code-steered generation
├── contact_sheet.png          # Side-by-side trajectory strip
├── film_r1_step*.png          # Cached ODE trajectory previews
├── round1_edit_image.py       # Agent-authored pixel code
├── round1_draft.png           # Pixel-edited preview before re-entry
├── round1_mask.png            # Binary edit region mask
├── round1_decision.json       # Structured VLM diagnosis & controls
└── trace.json                 # Complete metadata, timings, NFE, and history

outputs/ti2i_demo/
├── source.png                 # Aspect-preserving ~1 MP source image
├── initial_draft.png          # Pre-loop draft
├── plan_response.json         # Round-0 visual plan & contrastive prompts
├── round{1..3}/
│   ├── edit_image.py          # Agent-authored pixel code for this round
│   ├── draft.png              # 2D code prior
│   ├── mask.png               # Semantic or pixel-diff region mask
│   ├── output.png             # Rendered round output
│   ├── config.json            # 4-knob renderer configuration
│   ├── metrics.json           # PSNR, edge correlation, outside-mask PSNR
│   └── review_response.json   # Closed-loop critic verdict & next action
├── final.png                  # Selected best output
├── contact_sheet.png          # Round-by-round visual summary
└── trace.json                 # Complete structured trace
```

---

## Python API

```python
from code_as_pixels.t2i import T2IConfig, run_t2i_single
from code_as_pixels.ti2i import TI2IConfig, run_ti2i_single

# Text-to-Image
run_t2i_single(
    prompt="A green teacup on top of a yellow hardcover book beside two red apples",
    out_dir="outputs/api_t2i",
    cfg=T2IConfig(backbone="flux", strategy="filmstrip", vlm_backend="openai", vlm_model="gpt-6.2-sol"),
)

# Image Editing (TI2I)
run_ti2i_single(
    image="input.png",
    instruction="Replace the coffee mug with a small potted cactus",
    out_dir="outputs/api_ti2i",
    cfg=TI2IConfig(backbone="qwen", profile="v2", max_rounds=3, vlm_backend="openai", vlm_model="gpt-6.2-sol"),
)
```

---

## Repository Structure

```text
code_as_pixels/
├── src/code_as_pixels/
│   ├── cli.py                 # Unified CLI entrypoint (`code-as-pixels`)
│   ├── backbones/             # White-box flow backbones (FLUX.1-dev, Qwen-Image, SD3.5, FLUX.2-dev)
│   ├── vlm/                   # Structured VLM client (OpenAI Responses API + hardened Codex CLI) & USD Budget
│   ├── sandbox/               # AST-validated subprocess runner, region masks, OpenCV semantic masks, NPR style_filters
│   ├── t2i/                   # T2I ODE/SDE engine, filmstrip/adaptive/multi-proposal strategies, trajectory tree
│   ├── ti2i/                  # TI2I 4-knob single-channel renderer, v1/v2 prompts & schemas, closed-loop runners
│   ├── studio/                # Interactive Trajectory Tree Studio web UI + zero-dependency HTTP/SSE server
│   └── utils/                 # Atomic I/O and contact-sheet visualizers
├── scripts/
│   ├── download_models.py     # HuggingFace model downloader helper
│   └── prepare_benchmarks.py  # TI2I benchmark JSONL manifest builder
├── tests/
│   └── test_core.py           # CPU-only unit test suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE). Pretrained diffusion backbones (`FLUX.1-dev`, `Qwen-Image`, `SD3.5-Medium`, `FLUX.2-dev`) and evaluation benchmarks remain subject to their respective licenses.
