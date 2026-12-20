<div align="center">

# Code as Pixels: Language Model Programs for Better Image Diffusion

<p>
  <a href="https://hongyang-du.github.io/">Hongyang Du</a><sup>1,2*</sup>,
  <a href="https://yunfeixie233.github.io/">Yunfei Xie</a><sup>3*</sup>,
  <a href="https://jornywan.github.io/">Cheng Wan</a><sup>4</sup>,
  <a href="https://oliver-cong02.github.io/">Xiaoyan Cong</a><sup>4</sup>,
  Shihang Gui<sup>2</sup>,<br/>
  <a href="https://zhaoshitian.github.io/">Shitian Zhao</a><sup>3</sup>,
  <a href="https://vitorguizilini.github.io/">Vitor Guizilini</a><sup>5</sup>,
  <a href="https://weichen582.github.io/">Chen Wei</a><sup>3†</sup>,
  <a href="https://jay-ye.github.io/">Junjie Ye</a><sup>1†</sup>,
  <a href="https://yuewang.xyz/">Yue Wang</a><sup>1†</sup>
</p>

<p>
  <sup>1</sup>USC PSI Lab &nbsp;&middot;&nbsp;
  <sup>2</sup>Brown University &nbsp;&middot;&nbsp;
  <sup>3</sup>Rice University &nbsp;&middot;&nbsp;
  <sup>4</sup>Cornell University &nbsp;&middot;&nbsp;
  <sup>5</sup>Toyota Research Institute<br/>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>†</sup>Equal advising</sub>
</p>

<p>
  <a href="https://hongyang-du.github.io/code_as_pixels/">
    <img src="https://img.shields.io/badge/Project%20Blog-0071e3?logo=googlechrome&logoColor=white" alt="Project Blog"/>
  </a>
  <a href="https://huggingface.co/datasets/Hongyang-Du/code-as-pixels">
    <img src="https://img.shields.io/badge/HF%20Dataset-code--as--pixels-ffd21e?logo=huggingface&logoColor=black" alt="HF Dataset"/>
  </a>
  <a href="https://arxiv.org/abs/2612.17346">
    <img src="https://img.shields.io/badge/arXiv-2612.17346-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2612.17346"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License: MITNC-1.0"/>
  </a>
</p>

<p>
  <strong>A coding agent writes Python that repaints pixels. A frozen flow model renders them — zero fine-tuning.</strong>
</p>

<a href="https://hongyang-du.github.io/code_as_pixels/">
  <img src="assets/teaser_paper.png" alt="Code as Pixels overview across 14 generation, single-turn editing, and multi-session editing benchmarks including the 20-model GEditBench v2 arena" width="960"/>
</a>

<p>
  <sub>
    Explore interactive trajectories, live <code>λ</code> sampler controls, and full benchmark charts on the <a href="https://hongyang-du.github.io/code_as_pixels/"><strong>Project Blog</strong></a>.
  </sub>
</p>

</div>

---

## Overview

**Code as Pixels** (`code-as-pixels`) is a unified, zero-training closed-loop control framework for frozen flow-matching models (**`FLUX.1-dev`**, **`Qwen-Image`**, **`LongCat-Image`**, and **`MiniMax-H3-Image`**) across both **Text-to-Image (T2I)** and **Instruction-Guided Image Editing (TI2I)**:

- **Text-to-Image (`t2i`) — Mid-Trajectory Rewind & Masked Re-Entry**: Runs one standard Euler ODE pass caching intermediate latent states $(x_k, v_k)$ and previews $\hat{x}_0 = x_k - \sigma_k v_k$ along a filmstrip (`steps 15, 25, 34, 42` + final). When a defect appears (count, layout, color, wrong object), the VLM authors a sandboxed `edit_image(img)` Python script and rewinds via masked latent re-entry (up to 2 rounds).
- **Image Editing (`ti2i`) — Closed-Loop 4-Knob Flow Rendering (with `flowedit_fresh`)**: Inspects the source image + instruction, chooses an OpenCV semantic region mask (`draft_mask`, `global`, `head_soft_mask`, `person_soft_mask`, `bg_only_keep_person`), optionally authors a 2D pixel draft (`PIL`/`cv2` + deterministic NPR `style_filters`), and renders via one of three modes over up to 3 review rounds (`ACCEPT`, `TUNE_SAMPLER`, `REVISE_CODE_AND_RERUN`, `CHAIN_CODE_ON_OUTPUT`):
  - **`flowedit_fresh`**: Fresh-noise contrastive FlowEdit ($v_{\text{tar}} - v_{\text{src}}$) anchored on $(1 - \beta_{\text{init}}) z_{\text{src}} + \beta_{\text{init}} z_{\text{draft}}$ (calibrated `start_step <= 18` on `qwen`, `<= 23` on `longcat`) — preserves fine texture, structure, and non-photographic pixel drafts without washing them back into photos.
  - **`unified_lambda`**: Fixed-noise ODE interpolating SDEdit ($\lambda = 0$) and FlowEdit ($\lambda = 1$) via $v = (1-\lambda) v_{\text{tar}} + \lambda (v_{\text{tar}} - v_{\text{src}} + v_{\text{lin}})$, with optional mid-step draft re-anchoring and face-preservation $\lambda$-boost.
  - **`code_only`**: Exact lossless pixel output (0 NFE, 0 VAE blur) for crisp typography, charts, and deterministic graphic edits.

---

## Interactive Trajectory Studio (`code-as-pixels studio`)

Run our local interactive visualizer for **both T2I and TI2I**: switch tasks and backbones (`flux` / `qwen` / `longcat`) live, upload source images, watch AI branches grow, steer any step or branch with your own prompt & editable Python code, scrub the before/after curtain, and export standalone offline HTML.

Live Studio saves each completed tree, its images, and any cached latent checkpoints in the folder passed to `--dir`. Use **New session** to start a separate tree, or open **Saved sessions** to resume an earlier one. Starting another generation or loading another image creates a separate session automatically. Restart Studio with the same `--dir` to reopen your saved work.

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
| `h3` | [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | T2I, TI2I | 2048 px / 6 (PDD distilled) | 2×80 GB *(zero offload)* or 1×80 GB *(auto swap)* | Public *(diffusers main + transformers>=5)* |

> **Low-VRAM auto-swapping:** `QwenImageBackbone` (< 65 GB VRAM), `LongCatImageBackbone` (< 36 GB VRAM), and `MiniMaxH3ImageBackbone` (< 145 GB on 1 GPU; auto 2-GPU split when >= 2 GPUs are visible) automatically swap `text_encoder` and `transformer` at the component level. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 48 GB GPUs. For `--backbone h3`, install `diffusers` from git main and `transformers>=5.0.0`.

<details>
<summary><strong>Pre-downloading weights &amp; offline local paths</strong></summary>

```bash
export HF_HOME=/path/to/hf_cache      # pick a disk with >= 100 GB free
export HF_TOKEN=hf_...                # required for gated FLUX.1-dev

# Download FLUX, Qwen-Image, LongCat-Image, and MiniMax-H3-Image into HF cache
code-as-pixels download-models flux qwen longcat h3

# Or materialize standalone local directories
code-as-pixels download-models flux qwen longcat h3 --local-dir ./models

# Point code-as-pixels to local directories (or pass --model-path)
export CAP_MODEL_FLUX=/path/to/models/flux
export CAP_MODEL_QWEN=/path/to/models/qwen
export CAP_MODEL_LONGCAT=/path/to/models/longcat
export CAP_MODEL_H3=/path/to/models/h3
```

</details>

### 2. Vision-Language Agent Backend

- **OpenAI Responses API (`--vlm-backend openai`, default)** — includes a thread-safe hard USD budget guard (`--budget 20.0`):
  ```bash
  export OPENAI_API_KEY="sk-..."
  export CAP_VLM_MODEL="gpt-6.2-sol"        # optional model override
  # export OPENAI_BASE_URL="https://..."    # optional OpenAI-compatible endpoint
  ```
- **Anthropic Messages API (`--vlm-backend anthropic`)** — structured JSON schema output with adaptive thinking and USD budget guard (`--vlm-model claude-fable-5-2`):
  ```bash
  export ANTHROPIC_API_KEY="sk-ant-..."
  # export ANTHROPIC_BASE_URL="https://..." # optional Anthropic-compatible endpoint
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
  --best-of-k 1 \
  --vlm-backend openai \
  --out outputs/ti2i_demo
# Switch backbone with --backbone flux, --backbone longcat, or --backbone h3 (MiniMax-H3-Image, 6-step PDD)
# Optional multi-seed Best-of-K tournament per diffusion round: --best-of-k 3 (default: 1)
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

# Image Editing (backbone="flux" | "qwen" | "longcat" | "h3")
run_ti2i_single(
    image="input.png",
    instruction="Replace the coffee mug with a small potted cactus",
    out_dir="outputs/api_ti2i",
    cfg=TI2IConfig(backbone="qwen", profile="v2", max_rounds=3, best_of_k=1, vlm_backend="openai"),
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

## Benchmark Summary (14 Public Benchmarks)

All evaluations use **GPT-6.2 Sol (medium reasoning)** as the vision-language coding agent over frozen open-weight generators without editing fine-tuning.

### Text-to-Image Generation (7 Benchmarks)

| Model | GenEval | GenEval 2 | DPG | GenAI | CVTG-2K | OneIG | WISE | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *GPT-Image-2 (closed, ref.)* | **89.00** | **81.00** | 85.98 | **88.83** | **90.03** | 51.60 | <u>82.60</u> | **81.29** |
| *Nano-Banana-Pro (closed, ref.)* | 78.06 | 59.00 | 87.16 | <u>87.08</u> | 77.90 | **58.30** | **87.60** | 76.44 |
| *Nano-Banana (closed, ref.)* | 75.40 | 44.60 | --- | --- | 73.64 | 55.00 | --- | --- |
| FLUX.1-dev *(base)* | 67.79 | 22.72 | 83.81 | 74.34 | 50.90 | 44.68 | 44.90 | 55.59 |
| **Code as Pixels (`FLUX.1-dev`)** | 80.87 | 68.05 | 84.56 | 82.30 | 78.82 | 54.91 | 74.50 | 74.86 *(+19.27)* |
| MiniMax-H3-Image *(base)* | 71.58 | 28.19 | 84.91 | 77.28 | 80.88 | 56.23 | 46.00 | 63.58 |
| **Code as Pixels (`MiniMax-H3-Image`)** | 80.53 | 72.47 | 85.29 | 83.86 | 83.91 | <u>57.41</u> | 77.00 | 77.21 *(+13.63)* |
| LongCat-Image *(base)* | 75.74 | 31.40 | 86.82 | 81.11 | 85.87 | 51.33 | 60.00 | 67.47 |
| **Code as Pixels (`LongCat-Image`)** | 84.01 | 72.35 | 86.79 | 85.04 | <u>88.09</u> | 55.58 | 76.30 | 78.31 *(+10.84)* |
| Qwen-Image *(base)* | 86.92 | 41.18 | **88.99** | 80.46 | 83.32 | 53.74 | 54.70 | 69.90 |
| **Code as Pixels (`Qwen-Image`)** | <u>88.79</u> | <u>77.98</u> | <u>88.86</u> | 85.51 | 86.77 | 56.35 | 74.90 | <u>79.88</u> *(+9.98)* |

### Single-Turn Image Editing (4 Benchmarks, Unified 20-Model GEditBench v2 Arena)

| Model | GEditBench v2 Elo / Win% | RISEBench++ Acc / Score% | ImgEdit Macro / Micro | GEdit-Bench v1 $Q_O$ |
| :--- | :---: | :---: | :---: | :---: |
| *Nano-Banana-3 (closed, same judges)* | <u>1133.6 / 67.9%</u> | 40.60 / 77.67 | 4.007 / 4.016 | 6.853 |
| *Nano-Banana-2 (closed, same judges)* | 1089.8 / 62.1% | 29.80 / 70.64 | <u>4.040 / 4.105</u> | 6.962 |
| *GPT-Image-2 (closed, same judges)* | 1085.4 / 61.5% | 31.90 / 69.00 | **4.074 / 4.127** | 7.077 |
| *Nano-Banana (closed, same judges)* | 1044.1 / 55.9% | 23.50 / 64.58 | 3.979 / 4.006 | 6.447 |
| MiniMax-H3-Image *(fine-tuned)* | 1041.4 / 55.5% | 13.60 / 51.88 | 3.757 / 3.811 | 6.433 |
| LongCat-Image-Edit *(fine-tuned)* | 1017.9 / 52.2% | 9.30 / 48.08 | 3.980 / 4.042 | <u>7.091</u> |
| Qwen-Image-Edit *(fine-tuned)* | 1014.5 / 51.7% | 11.70 / 48.98 | 3.883 / 3.885 | **7.100** |
| Code edit only *(GPT-6.2 Sol, medium)* | 1014.7 / 51.7% | 31.60 / 70.58 | 3.243 / 3.217 | 6.056 |
| **Code as Pixels (`FLUX.1-dev`)** | 1030.4 / 53.9% | 34.70 / 74.76 | 3.769 / 3.780 | 6.611 |
| **Code as Pixels (`Qwen-Image`)** | 1032.8 / 54.3% | 36.70 / 76.87 | 3.800 / 3.822 | 6.885 |
| **Code as Pixels (`LongCat-Image`)** | 1048.0 / 56.4% | 36.60 / 75.78 | 3.942 / 4.015 | 6.892 |
| **Code as Pixels (`MiniMax-H3-Image`)** | 1109.6 / 64.8% | <u>42.00 / 79.46</u> | 3.972 / 4.007 | 7.006 |
| **Code as Pixels (`MiniMax-H3-Image`, TTS)** | **1134.1 / 67.9%** | **42.50 / 79.80** | 3.973 / 4.038 | 7.011 |

### Multi-Session Image Editing (3 Benchmarks, Zero Multi-Turn Training)

| Model | LME SR@5 | LME SR@10 | MSE SR@5 | EdiVal SR@3 | EdiVal Obj-DINO | EdiVal Bg-DINO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *GPT-Image-2 (closed)* | **100.0** | **99.0** | **97.0** | 37.06 | 84.76 | 94.64 |
| *Nano-Banana-3 (closed)* | 95.0 | 86.0 | 88.0 | **42.13** | 87.59 | 94.68 |
| *Nano-Banana-2 (closed)* | 99.0 | 92.0 | 89.0 | 38.61 | 85.25 | 91.97 |
| *Nano-Banana (closed)* | 66.0 | 51.0 | 89.0 | 35.35 | 84.38 | 94.58 |
| MiniMax-H3-Image *(recursive)* | 33.0 | 0.0 | 34.0 | 21.33 | 76.25 | 89.71 |
| LongCat-Image-Edit *(recursive)* | 32.0 | 1.0 | 22.0 | 28.67 | 75.55 | 88.85 |
| Qwen-Image-Edit-2511 *(recursive)* | 44.0 | 7.0 | 38.0 | 34.62 | 71.98 | 90.72 |
| MT-OPSD *(multi-turn FT)* | 92.0 | 55.0 | 75.0 | 31.29 | 73.34 | 89.94 |
| MT-Forcing *(multi-turn FT)* | **100.0** | 83.0 | 90.0 | 38.99 | 82.99 | 92.66 |
| **Code as Pixels (`FLUX.1-dev`)** | 96.0 | 90.0 | 79.0 | 40.03 | **90.64** | 95.93 |
| **Code as Pixels (`Qwen-Image`)** | 98.0 | <u>98.0</u> | 85.0 | 37.24 | 90.02 | <u>96.34</u> |
| **Code as Pixels (`LongCat-Image`)** | 99.0 | 92.0 | 88.0 | 37.94 | 89.99 | **96.56** |
| **Code as Pixels (`MiniMax-H3-Image`)** | **100.0** | 96.0 | <u>96.0</u> | <u>41.08</u> | <u>90.60</u> | 96.23 |

### Qualitative Comparisons

<p align="center">
  <img src="assets/qual_compare.png" alt="Qualitative comparisons across text-to-image generation, single-turn image editing, and 10-turn multi-session editing" width="960"/>
</p>

---

## Repository Structure

```text
code_as_pixels/
├── assets/                    # High-DPI pipeline & Studio visual accents for README
├── src/code_as_pixels/
│   ├── cli.py                 # Unified CLI entrypoint (`code-as-pixels`)
│   ├── backbones/             # Frozen white-box flow backbones (FLUX.1-dev, Qwen-Image, LongCat-Image, MiniMax-H3-Image)
│   ├── vlm/                   # Structured VLM client (OpenAI Responses, Anthropic Messages, hardened Codex CLI) & USD Budget
│   ├── sandbox/               # AST-validated subprocess runner, region masks, OpenCV semantic masks, NPR style_filters
│   ├── t2i/                   # T2I ODE/SDE engine, filmstrip/adaptive/multi-proposal strategies, T2I & TI2I trajectory tree
│   ├── ti2i/                  # TI2I 4-knob single-channel renderer (flowedit_fresh/unified_lambda/code_only), v1/v2 prompts
│   ├── studio/                # Interactive T2I & TI2I Trajectory Studio UI + zero-dependency HTTP/SSE server
│   └── utils/                 # Atomic I/O and contact-sheet visualizers
├── scripts/                   # Model downloader, TI2I benchmark manifest builder, static GH-Pages bundler
└── tests/                     # Core CPU unit tests + end-to-end T2I & TI2I Studio API tests
```

## Citation

```bibtex
@article{du2026codeaspixels,
  title={Code as Pixels: Language Model Programs for Better Image Diffusion},
  author={Du, Hongyang and Xie, Yunfei and Wan, Cheng and Cong, Xiaoyan and Gui, Shihang and Zhao, Shitian and Guizilini, Vitor and Wei, Chen and Ye, Junjie and Wang, Yue},
  journal={arXiv preprint arXiv:2612.17346},
  year={2026}
}
```

## License

Released under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE). Pretrained diffusion backbones (`FLUX.1-dev`, `Qwen-Image`, `LongCat-Image`, `MiniMax-H3-Image`) and evaluation benchmarks remain subject to their respective licenses.
