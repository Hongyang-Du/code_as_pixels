<div align="center">

# Code as Pixels: Language Model Code for Better Image Diffusion

<p>
  <a href="https://hongyang-du.github.io/">Hongyang Du</a><sup>1,2*</sup>,
  <a href="https://yunfeixie233.github.io/">Yunfei Xie</a><sup>3*</sup>,
  <a href="https://zhaoshitian.github.io/">Shitian Zhao</a><sup>3</sup>,
  <a href="https://vitorguizilini.github.io/">Vitor Guizilini</a><sup>4</sup>,
  <a href="https://weichen582.github.io/">Chen Wei</a><sup>3†</sup>,
  <a href="https://jay-ye.github.io/">Junjie Ye</a><sup>1†</sup>,
  <a href="https://yuewang.xyz/">Yue Wang</a><sup>1†</sup>
</p>

<p>
  <sup>1</sup>USC Physical Superintelligence Lab &nbsp;&middot;&nbsp;
  <sup>2</sup>Brown University &nbsp;&middot;&nbsp;
  <sup>3</sup>Rice University &nbsp;&middot;&nbsp;
  <sup>4</sup>Toyota Research Institute<br/>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>†</sup>Equal advising</sub>
</p>

<p>
  <a href="https://hongyang-du.github.io/code_as_pixels/">
    <img src="https://img.shields.io/badge/Interactive%20Blog-Explore%2024%20Trajectories-0071e3?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Interactive Blog"/>
  </a>
  <img src="https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper Coming Soon"/>
  <a href="#model--vlm-setup">
    <img src="https://img.shields.io/badge/Backbones-FLUX%20%7C%20Qwen%20%7C%20LongCat-1d1d1f?style=for-the-badge" alt="Backbones"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-34c759?style=for-the-badge" alt="MIT License"/>
  </a>
</p>

<p>
  <strong>A coding agent writes Python that repaints pixels. A frozen flow model renders them — zero fine-tuning.</strong>
</p>

<a href="https://hongyang-du.github.io/code_as_pixels/">
  <img src="assets/teaser.gif" alt="Code as Pixels animated teaser: coding agent rewinds FLUX.1-dev trajectory and removes an extra 5th sheep via Python" width="880"/>
</a>

<p>
  <sub>
    Click the animation to explore 24 interactive T2I &amp; TI2I trajectories on the <a href="https://hongyang-du.github.io/code_as_pixels/"><strong>Project Blog</strong></a>.
  </sub>
</p>

</div>

---

## Highlights

- **Unified T2I & TI2I Framework (`code-as-pixels`)**: One closed-loop programmatic pixel-control engine over three frozen flow-matching backbones — **`FLUX.1-dev`**, **`Qwen-Image`**, and **`LongCat-Image`** — with zero weight updates.
- **Full `with flowedit_fresh` 4-Knob Flow Renderer**: Unifies fresh-noise contrastive **`flowedit_fresh`**, continuous **`unified_lambda`** (SDEdit $\leftrightarrow$ FlowEdit), and lossless **`code_only`** rendering with per-backbone calibrated schedules and OpenCV semantic masking.
- **Interactive Trajectory Tree Studio (`code-as-pixels studio`)**: Built with the same editorial visualizer as our [project blog](https://hongyang-du.github.io/code_as_pixels/) — switch T2I/TI2I & backbones live, upload images, watch AI branches grow, steer any step or branch with your own prompt & editable Python code, and export standalone offline HTML.

---

## How It Works

<p align="center">
  <img src="assets/hero_pipeline.png" alt="Code as Pixels pipeline for Text-to-Image rewind and Image Editing flow rendering" width="960"/>
</p>

| Task | Closed-Loop Mechanism | Key Controls |
| :--- | :--- | :--- |
| **Text-to-Image (`t2i`)** | Runs one Euler pass caching intermediate $(x_k, v_k)$ and previews $\hat{x}_0 = x_k - \sigma_k v_k$ along a filmstrip (`steps 15, 25, 34, 42` + final). When a defect appears (count, layout, color, wrong object), the VLM writes a sandboxed `edit_image(img)` Python script and **rewinds via masked latent re-entry** (up to 2 rounds). | `edit_step`, `reentry_step`, `eps_mode` (`fresh` / `reuse`), `sde_steps`, `eta` |
| **Image Editing (`ti2i`)** | Examines the source image + instruction, selects a semantic region mask (`draft_mask`, `global`, `head_soft_mask`, `person_soft_mask`, `bg_only_keep_person`), optionally authors a 2D Python pixel draft (`PIL`/`cv2` + deterministic NPR `style_filters`), renders via the frozen flow model, and iterates up to 3 review rounds (`ACCEPT`, `TUNE_SAMPLER`, `REVISE_CODE_AND_RERUN`, `CHAIN_CODE_ON_OUTPUT`). | `mode` (`flowedit_fresh` / `unified_lambda` / `code_only`), `start_step`, `lam`, `tar_cfg`, `beta` |

---

## What the Code Changes

<p align="center">
  <a href="https://hongyang-du.github.io/code_as_pixels/#caps">
    <img src="assets/capabilities.png" alt="Twelve real before/after Code-as-Pixels transformations across T2I and TI2I" width="960"/>
  </a>
</p>

<p align="center">
  <sub>
    Real trajectories from frozen <code>FLUX.1-dev</code> and <code>Qwen-Image</code> across counting, layout, attribute binding, object replacement, material/pose/style transfer, removal, insertion, and exact typography. Explore every Python script &amp; trajectory interactively on the <a href="https://hongyang-du.github.io/code_as_pixels/#examples"><strong>live blog</strong></a>.
  </sub>
</p>

---

## One Unified Sampler (with `flowedit_fresh`)

<p align="center">
  <img src="assets/one_sampler.png" alt="Unified single-channel flow sampler interpolating between SDEdit and FlowEdit via lambda" width="960"/>
</p>

Our TI2I renderer pairs the continuous $\lambda$-interpolated velocity field above with fresh-noise contrastive FlowEdit and lossless pixel pass-through:

| Renderer Mode | Velocity / Mechanism | Best For |
| :--- | :--- | :--- |
| **`flowedit_fresh`** | Fresh per-step contrastive FlowEdit ($v_{\text{tar}} - v_{\text{src}}$) anchored on $(1 - \beta_{\text{init}}) z_{\text{src}} + \beta_{\text{init}} z_{\text{draft}}$ (calibrated `start_step <= 18` on `qwen`, `<= 23` on `longcat`). | Preserving fine source texture, layout, and non-photographic pixel drafts (style transfer, watercolors, comics, local edits) without washing them back into photos. |
| **`unified_lambda`** | Fixed-noise ODE interpolating SDEdit ($\lambda = 0$) and FlowEdit ($\lambda = 1$) via $v = (1-\lambda) v_{\text{tar}} + \lambda (v_{\text{tar}} - v_{\text{src}} + v_{\text{lin}})$, with optional mid-step draft re-anchoring and face-preservation $\lambda$-boost. | Continuous trade-off between aggressive structural redraw (pose, background, object replacement) and tight source fidelity. |
| **`code_only`** | Exact lossless Python pixel output (0 NFE, 0 VAE blur) with zero-seam outside-mask compositing. | Crisp typography, UI/document text replacement, charts, and deterministic graphic edits. |

---

## Interactive Trajectory Studio (`code-as-pixels studio`)

Run the same editorial trajectory-tree visualizer locally — for **both T2I and TI2I**, with live GPU generation, automatic AI branching, and **human prompt steering** from any denoising step or editing round:

<p align="center">
  <img src="assets/studio_tree.png" alt="Interactive Trajectory Studio showing AI and human-steered branches, before/after curtain, and live Python pixel code" width="960"/>
</p>

- **Live Task & Backbone Switching**: toggle between **Text to image** and **Image editing**, and switch **`FLUX.1-dev`**, **`Qwen-Image`**, and **`LongCat-Image`** directly in the UI.
- **Branch & Steer with Prompts or Code**: click **`Let AI take over`** (`Rewind` / `Adaptive` / `Branch ×3` for T2I; 3-round closed loop for TI2I), or click any node on the tree, type your own prompt, preview/edit the Python pixel script live, tune sampler knobs (`flowedit_fresh` / `unified_lambda` / `code_only`, `reentry_step`, `λ`, `CFG`, `β`), and **`Fork`** a new branch.
- **Side-by-Side Curtain & Export**: scrub `Result` / `Edit` / `Mask` / `Change` views and export any trajectory tree to a single self-contained offline HTML file.

```bash
# 1. Zero-GPU interactive dual-task demo (includes both T2I and TI2I branching trees)
code-as-pixels studio --demo --port 7860

# 2. Offline explorer for any saved T2I/TI2I run or gallery folder
code-as-pixels studio --dir outputs/t2i_demo --port 7860

# 3. Live GPU Interactive Studio (T2I + TI2I, AI Takeover & Human Prompt Steering)
code-as-pixels studio --live --backbone qwen --vlm-backend openai --dir outputs/studio_session --port 7860
# Also works with --backbone flux or --backbone longcat

# 4. Export any trajectory tree as a standalone offline HTML page
code-as-pixels export-tree --dir outputs/t2i_demo --out trajectory_demo.html
```

---

## Benchmark Summary (with `flowedit_fresh`)

### Text-to-Image (8 Benchmarks)

| Model | GenEval | GenEval 2 | DPG | GenAI | CVTG-2K | OneIG-EN | WISE | BizGenEval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LongCat-Image | 87.00 | 29.92 | 86.80 | 81.34 | 86.58 | 51.35 | 61.30 | 0.7 |
| FLUX.1-dev *(base)* | 67.79 | 22.72 | 83.81 | 74.34 | 50.90 | 44.68 | 44.90 | 0.2 |
| **Code-as-Pixels (`FLUX.1-dev`)** | 80.87 | 68.05 | 84.56 | 82.30 | 78.82 | 54.91 | 74.50 | **43.7** |
| Qwen-Image *(base)* | 86.92 | 41.18 | **88.99** | 80.46 | 83.32 | 53.74 | 54.70 | 2.6 |
| **Code-as-Pixels (`Qwen-Image`)** | **88.79** | **77.98** | 88.86 | **85.51** | **86.77** | **56.35** | **74.90** | 34.9 |

> Zero-shot programmatic pixel control boosts **GenEval 2** by **+45.33** on frozen `FLUX.1-dev` and **+36.80** on frozen `Qwen-Image`, **WISE** by **+29.60 / +20.20**, and **BizGenEval** from `0.2 -> 43.7` / `2.6 -> 34.9`.

### Instruction-Guided Image Editing (4 Benchmarks, Unified 13-Model GEditBench v2 Arena)

| Model | RISEBench++ Acc / Score% | GEdit-Bench v1 $Q_O$ | ImgEdit Macro / Micro | GEditBench v2 Elo / Win% |
| :--- | :---: | :---: | :---: | :---: |
| *Nano-Banana (closed, same judges)* | *23.50 / 64.58* | *6.447* | *3.979 / 4.006* | *1098.1 / 63.7%* |
| LongCat-Image-Edit *(fine-tuned)* | 9.30 / 48.08 | 7.091 | **3.980 / 4.042** | 1073.1 / 60.3% |
| Qwen-Image-Edit *(fine-tuned)* | 11.70 / 48.98 | **7.100** | 3.883 / 3.885 | 1069.2 / 59.7% |
| Code edit only *(GPT-6.2 Sol, medium)* | 31.60 / 70.58 | 6.056 | 3.243 / 3.217 | 1057.0 / 58.0% |
| **Code-as-Pixels (`FLUX.1-dev`)** | 34.70 / 74.76 | 6.611 | 3.769 / 3.780 | 1084.2 / 61.8% |
| **Code-as-Pixels (`Qwen-Image`)** | **36.70 / 76.87** | 6.885 | 3.800 / 3.822 | **1087.6 / 62.3%** |

> With zero editing fine-tuning, **Code-as-Pixels (`Qwen-Image`)** beats fine-tuned `Qwen-Image-Edit` and `LongCat-Image-Edit` by **+18.4 / +14.5 Elo** on GEditBench v2 and **+25.0% / +27.4% accuracy** on RISEBench++.

---

## Installation

Requires Python 3.10+ and an NVIDIA GPU (PyTorch with CUDA).

```bash
git clone https://github.com/Hongyang-Du/code_as_pixels.git
cd code_as_pixels

# Option A: uv (recommended)
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install -e .

# Option B: pip
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Verify GPU VRAM, diffusers, and VLM auth status
code-as-pixels check
```

---

## Model & VLM Setup

### 1. Frozen Flow-Matching Backbones

| Alias | HuggingFace Model ID | Tasks | Default Res / Steps | Min GPU VRAM | Access |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `flux` | [`black-forest-labs/FLUX.1-dev`](https://huggingface.co/black-forest-labs/FLUX.1-dev) | T2I, TI2I | 1024 px / 50 (T2I), 28 (TI2I) | ~32 GB *(T5 auto-offloaded)* | Gated (`HF_TOKEN`) |
| `qwen` | [`Qwen/Qwen-Image`](https://huggingface.co/Qwen/Qwen-Image) | T2I, TI2I | 1024 px / 50 (T2I), 40 (TI2I) | 48 GB *(auto swap)* or 80 GB | Public |
| `longcat` | [`meituan-longcat/LongCat-Image`](https://huggingface.co/meituan-longcat/LongCat-Image) | T2I, TI2I | 1024 px / 50 (T2I), 40 (TI2I) | ~32 GB *(auto swap <36 GB)* | Public |

> **Low-VRAM auto-swapping:** `QwenImageBackbone` (< 65 GB VRAM) and `LongCatImageBackbone` (< 36 GB VRAM) automatically swap `text_encoder` and `transformer` at the component level so they run cleanly on 32–48 GB GPUs. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 48 GB GPUs.

<details>
<summary><strong>Pre-downloading weights &amp; offline local paths</strong></summary>

```bash
export HF_HOME=/path/to/hf_cache      # pick a disk with >= 100 GB free
export HF_TOKEN=hf_...                # required for gated FLUX.1-dev

# Download FLUX, Qwen-Image, and LongCat-Image into HF cache
code-as-pixels download-models flux qwen longcat

# Or materialize standalone local directories
code-as-pixels download-models flux qwen longcat --local-dir ./models

# Point code-as-pixels to local directories (or pass --model-path)
export CAP_MODEL_FLUX=/path/to/models/flux
export CAP_MODEL_QWEN=/path/to/models/qwen
export CAP_MODEL_LONGCAT=/path/to/models/longcat
```

</details>

### 2. Vision-Language Agent Backend

- **OpenAI Responses API (`--vlm-backend openai`, default)** — includes a thread-safe hard USD budget guard (`--budget 20.0`):
  ```bash
  export OPENAI_API_KEY="sk-..."
  export CAP_VLM_MODEL="gpt-6.2-sol"        # optional model override
  # export OPENAI_BASE_URL="https://..."    # optional OpenAI-compatible endpoint
  ```
- **Hardened Codex CLI (`--vlm-backend codex`)** — uses an authenticated local `codex` CLI (`~/.codex/auth.json`) with read-only sandboxing, all tools/web-search disabled, neutral temp image copies, and fail-closed JSON event auditing.

---

## CLI & Python API

### Text-to-Image (`code-as-pixels t2i`)

```bash
code-as-pixels t2i \
  --prompt "Three red apples to the left of a blue ceramic mug on a wooden table" \
  --backbone qwen \
  --strategy filmstrip \
  --vlm-backend openai \
  --out outputs/t2i_demo
# Switch backbone with --backbone flux or --backbone longcat
# Strategies: filmstrip (default), adaptive, multi-proposal
```

### Instruction-Guided Image Editing (`code-as-pixels ti2i`)

```bash
code-as-pixels ti2i \
  --image examples/portrait.jpg \
  --instruction "Turn this into a warm hand-painted watercolor illustration while keeping the person's face recognizable" \
  --backbone qwen \
  --profile v2 \
  --max-rounds 3 \
  --vlm-backend openai \
  --out outputs/ti2i_demo
# Switch backbone with --backbone flux or --backbone longcat
# Multi-image composition: --image img1.png img2.png
```

### Python API

```python
from code_as_pixels.t2i import T2IConfig, run_t2i_single
from code_as_pixels.ti2i import TI2IConfig, run_ti2i_single

# Text-to-Image (backbone="flux" | "qwen" | "longcat")
run_t2i_single(
    prompt="A green teacup on top of a yellow hardcover book beside two red apples",
    out_dir="outputs/api_t2i",
    cfg=T2IConfig(backbone="longcat", strategy="filmstrip", vlm_backend="openai"),
)

# Image Editing (backbone="flux" | "qwen" | "longcat", with flowedit_fresh + unified_lambda + code_only)
run_ti2i_single(
    image="input.png",
    instruction="Replace the coffee mug with a small potted cactus",
    out_dir="outputs/api_ti2i",
    cfg=TI2IConfig(backbone="qwen", profile="v2", max_rounds=3, vlm_backend="openai"),
)
```

<details>
<summary><strong>Batch &amp; Multi-GPU Benchmark Evaluation (T2I &amp; TI2I)</strong></summary>

**Sharded T2I JSONL manifest:**
```bash
# prompts.jsonl: one JSON object per line, e.g. {"prompt": "a photo of four yellow buses"}
CUDA_VISIBLE_DEVICES=0 code-as-pixels t2i \
  --manifest prompts.jsonl \
  --backbone longcat \
  --strategy filmstrip \
  --samples 4 --threads 4 \
  --shard 0 --nshards 4 \
  --out outputs/t2i_batch
```

**Resumable multi-GPU TI2I benchmark suite (GEdit-Bench v1, ImgEdit-Bench, RISEBench++, GEditBench v2):**
```bash
code-as-pixels prepare-benchmarks \
  --data-root ./data \
  --benchmarks gedit_v1,imgedit_basic,risebench_pp,gedit_v2

NGPUS=4
for ((g=0; g<NGPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    code-as-pixels ti2i \
      --manifest ./data/gedit_v2/gedit_v2.jsonl \
      --benchmark gedit_v2 \
      --backbone qwen --profile v2 --workers 3 \
      --shard $g --nshards $NGPUS \
      --out outputs/gedit_v2_qwen &
done
wait
```

</details>

---

## Repository Structure

```text
code_as_pixels/
├── assets/                    # README teaser animation and editorial figures from the project blog
├── src/code_as_pixels/
│   ├── cli.py                 # Unified CLI entrypoint (`code-as-pixels`)
│   ├── backbones/             # Frozen white-box flow backbones (FLUX.1-dev, Qwen-Image, LongCat-Image)
│   ├── vlm/                   # Structured VLM client (OpenAI Responses API + hardened Codex CLI) & USD Budget
│   ├── sandbox/               # AST-validated subprocess runner, region masks, OpenCV semantic masks, NPR style_filters
│   ├── t2i/                   # T2I ODE/SDE engine, filmstrip/adaptive/multi-proposal strategies, T2I & TI2I trajectory tree
│   ├── ti2i/                  # TI2I 4-knob single-channel renderer (flowedit_fresh/unified_lambda/code_only), v1/v2 prompts
│   ├── studio/                # Blog-style Interactive T2I & TI2I Trajectory Studio UI + zero-dependency HTTP/SSE server
│   └── utils/                 # Atomic I/O and contact-sheet visualizers
├── scripts/                   # Model downloader, TI2I benchmark manifest builder, static GH-Pages bundler
└── tests/                     # Core CPU unit tests + end-to-end T2I & TI2I Studio API tests
```

## License

Released under the [MIT License](LICENSE). Pretrained diffusion backbones (`FLUX.1-dev`, `Qwen-Image`, `LongCat-Image`) and evaluation benchmarks remain subject to their respective licenses.
