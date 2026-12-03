# Code as Pixels: Language Model Programs for Better Image Diffusion

**Closed-Loop Programmatic Pixel Control for Frozen Flow-Matching Text-to-Image (T2I) and Image Editing (TI2I) Models.**

A vision-language agent inspects intermediate denoising trajectories or source images, writes short sandboxed Python (`PIL` / `numpy` / `cv2` / NPR primitives) programs that edit pixels directly, and steers a **frozen** flow-matching model (**`FLUX.1-dev`**, **`Qwen-Image`**, **`LongCat-Image`**, `SD3.5-Medium`, or `FLUX.2-dev`) to render photorealistic or stylized results — with **zero model fine-tuning**.

> **Highlights**
> - [x] Unified T2I & TI2I codebase and CLI (`code-as-pixels`) supporting **`flux`**, **`qwen`**, and **`longcat`** backbones
> - [x] Full **with-`flowedit_fresh`** 4-knob TI2I renderer (`flowedit_fresh` + `unified_lambda` + `code_only`) with per-backbone calibrated schedules & guardrails
> - [x] Blog-style **Interactive T2I & TI2I Trajectory Tree Studio** (`code-as-pixels studio`): switch T2I/TI2I & backbones live, upload images, generate AI branches, steer any step or branch with your own prompt & editable Python code, and export standalone offline HTML

---

## How It Works

### 1. Text-to-Image (`t2i`) — Mid-Trajectory Rewind & Masked Re-Entry
1. Run one standard Euler ODE pass with a frozen flow-matching model (`FLUX.1-dev`, `Qwen-Image`, `LongCat-Image`, `SD3.5-Medium`, or `FLUX.2-dev`), caching intermediate latent states $(x_k, v_k)$ and one-step denoised previews $\hat{x}_0 = x_k - \sigma_k v_k$ along a **filmstrip** (default steps `15, 25, 34, 42` + final step `50`).
2. A VLM controller inspects the filmstrip against the prompt (object presence, exact counts, attribute/color binding, spatial relations).
3. If a defect exists, the VLM selects an `edit_step` and `reentry_step`, authors a sandboxed `edit_image(img)` Python script that fixes the preview pixels directly, and chooses re-entry noise controls (`eps_mode`: `fresh` / `reuse`, `sde_steps`, `eta`, `sde_region`).
4. The edited preview is re-encoded and injected via **masked latent re-entry**, preserving untouched regions while re-denoising to completion (up to 2 closed-loop rewind rounds).

### 2. Instruction-Guided Image Editing (`ti2i`) — Closed-Loop 4-Knob Flow Rendering (with `flowedit_fresh`)
1. **Round-0 Planner**: A VLM examines the source image and editing instruction, chooses a semantic region mode (`draft_mask`, `global`, `head_soft_mask`, `person_soft_mask`, or `bg_only_keep_person`), writes parallel contrastive prompts `(src_prompt, tar_prompt)`, configures the 4-knob single-channel flow renderer `(mode, start_step, lam, tar_cfg, beta)`, and optionally authors a 2D pixel-code draft (`PIL`/`cv2` + pre-loaded deterministic NPR `style_filters as sf`).
2. **Frozen Flow Rendering (`flowedit_fresh` / `unified_lambda` / `code_only`)**:
   - **`flowedit_fresh`** *(fresh-noise contrastive FlowEdit)*: steps strictly by $v_{\text{tar}} - v_{\text{src}}$ with fresh per-step noise anchored on $(1-\beta_{\text{init}}) z_{\text{src}} + \beta_{\text{init}} z_{\text{draft}}$. Preserves fine texture, structure, and non-photographic pixel drafts without washing them back into photographs (calibrated `start_step <= 18` on `qwen`, `<= 23` on `longcat`).
   - **`unified_lambda`**: fixed-noise ODE interpolating between free regeneration ($\lambda = 0$) and source-trajectory anchoring ($\lambda = 1$) via $v_{\text{eff}} = v_{\text{tar}} - \lambda (v_{\text{src}} - v_{\text{lin}})$, with optional mid-step draft re-anchoring and localized face-preservation $\lambda$-boost.
   - **`code_only`**: exact lossless pixel output (0 NFE, 0 VAE blur) for crisp typography, charts, and deterministic graphic edits.
   - Followed by zero-seam compositing outside the edit mask.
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
| `longcat` | [`meituan-longcat/LongCat-Image`](https://huggingface.co/meituan-longcat/LongCat-Image) | T2I, TI2I | 1024 px / 50 (T2I), 40 (TI2I) | ~32 GB (auto swap <36 GB) | Public |
| `sd35` | [`stabilityai/stable-diffusion-3.5-medium`](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | T2I | 512 px / 40 | ~16 GB | Gated (accept license + `HF_TOKEN`) |
| `flux2` | [`black-forest-labs/FLUX.2-dev`](https://huggingface.co/black-forest-labs/FLUX.2-dev) | T2I | 1024 px / 50 | 80 GB | Gated (accept license + `HF_TOKEN`) |

> **Low-VRAM auto-swapping:** `QwenImageBackbone` (< 65 GB VRAM) and `LongCatImageBackbone` (< 36 GB VRAM) automatically swap `text_encoder` and `transformer` at the component level so they run cleanly on 32–48 GB GPUs. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 48 GB GPUs.

Download weights once (optional — otherwise `diffusers` downloads on first run):

```bash
export HF_HOME=/path/to/hf_cache      # pick a disk with >= 100 GB free
export HF_TOKEN=hf_...                # required for gated BFL / Stability models

# Download FLUX, Qwen-Image, and LongCat-Image into HF cache
code-as-pixels download-models flux qwen longcat

# Or materialize standalone local directories
code-as-pixels download-models flux qwen longcat --local-dir ./models
```

To point `code-as-pixels` to local model directories (or offline snapshots), pass `--model-path /path/to/model` on the CLI or export:

```bash
export CAP_MODEL_FLUX=/path/to/models/flux
export CAP_MODEL_QWEN=/path/to/models/qwen
export CAP_MODEL_LONGCAT=/path/to/models/longcat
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

## Interactive T2I & TI2I Trajectory Studio (`code-as-pixels studio`)

Built with the same editorial trajectory-tree visualizer as our project blog, **Trajectory Studio** lets you run **both Text-to-Image (T2I) and Image Editing (TI2I)**, watch AI branches grow in real time, and steer any intermediate step or branch with your own natural-language prompt and live-editable Python code:

- **Switch Tasks & Backbones Live**: toggle between **Text to image** and **Image editing**, and switch between **`FLUX.1-dev`**, **`Qwen-Image`**, and **`LongCat-Image`** directly in the web UI.
- **T2I Branching & Prompt Steering**: generate a base trajectory, click **`Let AI take over`** (`Rewind` / `Adaptive` / `Branch ×3`), or click any cached denoising step (`step 10..42`), type a custom prompt, preview/edit the Python pixel code in `<2s`, adjust `(reentry_step, fresh/reuse noise, SDE steps, eta)`, and **`Fork`** a new trajectory branch.
- **TI2I Branching & Prompt Steering**: upload any source image + editing instruction, run automatic 3-round closed-loop editing (**`Let AI take over`**), or click any node on the editing tree (`Source`, `AI Round 1/2/3`, or a prior `Human Branch`), enter a custom follow-up prompt, preview/edit the Python code + mask, tune **`mode` (`unified_lambda` / `flowedit_fresh` / `code_only`)**, **`region_mode`**, **`start_step`**, **`λ`**, **`CFG`**, **`β`**, and **`Fork`** a new editing branch.
- **Side-by-Side Curtain & Code Inspector**: drag the before/after curtain across `Result` / `Edit` / `Mask` / `Change` views, inspect/copy/re-run Python code, or export the entire tree to a single offline HTML file.

```bash
# 1. Zero-GPU interactive dual-task demo (includes both T2I and TI2I branching trees)
code-as-pixels studio --demo --port 7860

# 2. Offline explorer for any saved T2I/TI2I run or multi-case gallery folder
code-as-pixels studio --dir outputs/t2i_demo --port 7860

# 3. Live GPU Interactive Studio (T2I + TI2I, AI Takeover, & Human Prompt Steering)
code-as-pixels studio --live --backbone qwen --vlm-backend openai --dir outputs/studio_session --port 7860
# Also works with --backbone flux or --backbone longcat

# 4. Export any T2I or TI2I trajectory tree as a single self-contained offline HTML file
code-as-pixels export-tree --dir outputs/t2i_demo --out trajectory_demo.html
```

---

## CLI Usage

### Text-to-Image (`code-as-pixels t2i`)

**Single prompt (FLUX.1-dev, Qwen-Image, or LongCat-Image):**
```bash
code-as-pixels t2i \
  --prompt "Three red apples to the left of a blue ceramic mug on a wooden table" \
  --backbone qwen \
  --strategy filmstrip \
  --vlm-backend openai \
  --vlm-model gpt-6.2-sol \
  --out outputs/t2i_demo

# Or using frozen LongCat-Image:
code-as-pixels t2i \
  --prompt "A brass telescope beside two open notebooks on a wooden desk" \
  --backbone longcat \
  --strategy filmstrip \
  --out outputs/t2i_longcat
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
  --backbone longcat \
  --strategy filmstrip \
  --samples 4 \
  --threads 4 \
  --shard 0 --nshards 4 \
  --out outputs/t2i_batch
```

---

### Instruction-Guided Image Editing (`code-as-pixels ti2i`)

**Single image edit (`flux`, `qwen`, or `longcat` — all with `flowedit_fresh` + `unified_lambda` + `code_only`):**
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

# Or with frozen LongCat-Image (40-step mu=1.15 calibrated schedule):
code-as-pixels ti2i \
  --image examples/street.jpg \
  --instruction "Replace the stop sign with a wooden signpost reading NORTH" \
  --backbone longcat \
  --profile v2 \
  --max-rounds 3 \
  --out outputs/ti2i_longcat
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
- `v2` *(default)*: 5 pure-OpenCV semantic masking modes (`draft_mask`, `global` + optional face `preserve_box`, `head_soft_mask`, `person_soft_mask`, `bg_only_keep_person`), 10 pre-loaded NPR & TPS primitives (`style_filters as sf`), optional Cholesky reference-palette control (`--disable-style-ref-color` to toggle off), full `flowedit_fresh` + `unified_lambda` + `code_only` modes, and positive-target prompt hygiene.
- `v1`: Classic 2-mode (`global` / `draft_mask`) closed-loop runner on `flux`, `qwen`, or `longcat`.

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
      --manifest ./data/gedit_v2/gedit_v2.jsonl \
      --benchmark gedit_v2 \
      --backbone qwen \
      --profile v2 \
      --workers 3 \
      --shard $g --nshards $NGPUS \
      --out outputs/gedit_v2_qwen &
done
wait
```

---

## Benchmark Summary (with `flowedit_fresh`)

### Text-to-Image (8 Benchmarks)

| Model | GenEval | GenEval 2 | DPG | GenAI | CVTG-2K | OneIG-EN | WISE | BizGenEval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LongCat-Image | 87.00 | 29.92 | 86.80 | 81.34 | 86.58 | 51.35 | 61.30 | 0.7 |
| FLUX.1-dev (no edit) | 67.79 | 22.72 | 83.81 | 74.34 | 50.90 | 44.68 | 44.90 | 0.2 |
| **Code-as-Pixels (FLUX.1-dev)** | 80.87 | 68.05 | 84.56 | 82.30 | 78.82 | 54.91 | 74.50 | **43.7** |
| Qwen-Image (no edit) | 86.92 | 41.18 | **88.99** | 80.46 | 83.32 | 53.74 | 54.70 | 2.6 |
| **Code-as-Pixels (Qwen-Image)** | **88.79** | **77.98** | 88.86 | **85.51** | **86.77** | **56.35** | **74.90** | 34.9 |

### Instruction-Guided Image Editing (4 Benchmarks, Unified 13-Model GEditBench v2 Arena)

| Model | RISEBench++ Acc / Score% | GEdit-Bench v1 $Q_O$ | ImgEdit Macro / Micro | GEditBench v2 Elo / Win% |
| :--- | :---: | :---: | :---: | :---: |
| *Nano-Banana (closed, same judges)* | *23.50 / 64.58* | *6.447* | *3.979 / 4.006* | *1098.1 / 63.7%* |
| LongCat-Image-Edit (fine-tuned) | 9.30 / 48.08 | 7.091 | **3.980 / 4.042** | 1073.1 / 60.3% |
| Qwen-Image-Edit (fine-tuned) | 11.70 / 48.98 | **7.100** | 3.883 / 3.885 | 1069.2 / 59.7% |
| Code edit only (GPT-6.2 Sol, medium) | 31.60 / 70.58 | 6.056 | 3.243 / 3.217 | 1057.0 / 58.0% |
| **Code-as-Pixels (FLUX.1-dev)** | 34.70 / 74.76 | 6.611 | 3.769 / 3.780 | 1084.2 / 61.8% |
| **Code-as-Pixels (Qwen-Image)** | **36.70 / 76.87** | 6.885 | 3.800 / 3.822 | **1087.6 / 62.3%** |

---

## Python API

```python
from code_as_pixels.t2i import T2IConfig, run_t2i_single
from code_as_pixels.ti2i import TI2IConfig, run_ti2i_single

# Text-to-Image (supports backbone="flux" | "qwen" | "longcat" | "sd35" | "flux2")
run_t2i_single(
    prompt="A green teacup on top of a yellow hardcover book beside two red apples",
    out_dir="outputs/api_t2i",
    cfg=T2IConfig(backbone="longcat", strategy="filmstrip", vlm_backend="openai", vlm_model="gpt-6.2-sol"),
)

# Image Editing (supports backbone="flux" | "qwen" | "longcat", with flowedit_fresh + unified_lambda + code_only)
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
│   ├── backbones/             # Frozen white-box flow backbones (FLUX.1-dev, Qwen-Image, LongCat-Image, SD3.5, FLUX.2-dev)
│   ├── vlm/                   # Structured VLM client (OpenAI Responses API + hardened Codex CLI) & USD Budget
│   ├── sandbox/               # AST-validated subprocess runner, region masks, OpenCV semantic masks, NPR style_filters
│   ├── t2i/                   # T2I ODE/SDE engine, filmstrip/adaptive/multi-proposal strategies, T2I & TI2I trajectory tree
│   ├── ti2i/                  # TI2I 4-knob single-channel renderer (flowedit_fresh/unified_lambda/code_only), v1/v2 prompts
│   ├── studio/                # Blog-style Interactive T2I & TI2I Trajectory Studio UI + zero-dependency HTTP/SSE server
│   └── utils/                 # Atomic I/O and contact-sheet visualizers
├── scripts/
│   ├── download_models.py     # HuggingFace model downloader helper
│   ├── prepare_benchmarks.py  # TI2I benchmark JSONL manifest builder
│   └── build_gh_pages.py      # Static showcase / blog bundle generator
├── tests/
│   ├── test_core.py           # Core CPU unit tests (backbones, sandbox, masks, T2I/TI2I configs & prompts)
│   └── test_studio.py         # End-to-end T2I & TI2I Studio, branching, human prompt steering & HTTP API tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE). Pretrained diffusion backbones (`FLUX.1-dev`, `Qwen-Image`, `LongCat-Image`, `SD3.5-Medium`, `FLUX.2-dev`) and evaluation benchmarks remain subject to their respective licenses.
