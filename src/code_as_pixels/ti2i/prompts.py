"""TI2I configuration, backbone profiles, structured JSON schemas, and prompt builders (v1 & v2)."""

from __future__ import annotations

import json
from dataclasses import dataclass

TI2I_BACKBONE_PROFILES: dict[str, dict] = {
    "flux": {
        "label": "frozen FLUX.1-dev",
        "steps": 28,
        "start_min": 2,
        "start_max": 25,
        "start_default": 8,
        "cfg_min": 2.0,
        "cfg_max": 10.0,
        "cfg_default": 7.0,
        "src_cfg": 1.5,
        "default_model_name": "code_as_pixels_flux",
    },
    "qwen": {
        "label": "frozen Qwen/Qwen-Image",
        "steps": 40,
        "start_min": 4,
        "start_max": 36,
        "start_default": 12,
        "cfg_min": 2.5,
        "cfg_max": 6.0,
        "cfg_default": 4.2,
        "src_cfg": 1.0,
        "default_model_name": "code_as_pixels_qwen",
    },
    "longcat": {
        "label": "frozen LongCat-Image",
        "steps": 40,
        "start_min": 8,
        "start_max": 36,
        "start_default": 16,
        "cfg_min": 2.5,
        "cfg_max": 6.5,
        "cfg_default": 4.5,
        "src_cfg": 1.0,
        "default_model_name": "code_as_pixels_longcat",
    },
}

REGION_MODES_V1 = ("global", "draft_mask")
REGION_MODES_V2 = ("draft_mask", "global", "head_soft_mask", "person_soft_mask", "bg_only_keep_person")

_BOX_SCHEMA = {"type": "array", "items": {"type": "number"}}

PLAN_SCHEMA_V1 = {
    "type": "object",
    "properties": {
        "plan_note": {"type": "string"},
        "region_mode": {"type": "string", "enum": list(REGION_MODES_V1)},
        "mode": {"type": "string", "enum": ["flowedit_fresh", "unified_lambda", "code_only"]},
        "start_step": {"type": "integer"},
        "lam": {"type": "number"},
        "tar_cfg": {"type": "number"},
        "beta": {"type": "number"},
        "src_prompt": {"type": "string"},
        "tar_prompt": {"type": "string"},
        "upgrade_initial_code": {"type": "boolean"},
        "code_plan": {"type": "string"},
        "new_code": {"type": "string"},
    },
    "required": [
        "plan_note",
        "region_mode",
        "mode",
        "start_step",
        "lam",
        "tar_cfg",
        "beta",
        "src_prompt",
        "tar_prompt",
        "upgrade_initial_code",
        "code_plan",
        "new_code",
    ],
    "additionalProperties": False,
}

PLAN_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "plan_note": {"type": "string"},
        "region_mode": {"type": "string", "enum": list(REGION_MODES_V2)},
        "mask_box": _BOX_SCHEMA,
        "preserve_box": _BOX_SCHEMA,
        "mode": {"type": "string", "enum": ["flowedit_fresh", "unified_lambda", "code_only"]},
        "start_step": {"type": "integer"},
        "lam": {"type": "number"},
        "tar_cfg": {"type": "number"},
        "beta": {"type": "number"},
        "src_prompt": {"type": "string"},
        "tar_prompt": {"type": "string"},
        "use_style_ref_color": {"type": "boolean"},
        "style_ref_prompt": {"type": "string"},
        "upgrade_initial_code": {"type": "boolean"},
        "code_plan": {"type": "string"},
        "new_code": {"type": "string"},
    },
    "required": [
        "plan_note",
        "region_mode",
        "mask_box",
        "preserve_box",
        "mode",
        "start_step",
        "lam",
        "tar_cfg",
        "beta",
        "src_prompt",
        "tar_prompt",
        "use_style_ref_color",
        "style_ref_prompt",
        "upgrade_initial_code",
        "code_plan",
        "new_code",
    ],
    "additionalProperties": False,
}

REVIEW_SCHEMA_V1 = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "verdict": {"type": "string", "enum": ["pass", "partial", "fail"]},
        "action": {
            "type": "string",
            "enum": ["ACCEPT", "TUNE_SAMPLER", "REVISE_CODE_AND_RERUN", "CHAIN_CODE_ON_OUTPUT"],
        },
        "reason": {"type": "string"},
        "region_mode": {"type": "string", "enum": list(REGION_MODES_V1)},
        "mode": {"type": "string", "enum": ["flowedit_fresh", "unified_lambda", "code_only"]},
        "start_step": {"type": "integer"},
        "lam": {"type": "number"},
        "tar_cfg": {"type": "number"},
        "beta": {"type": "number"},
        "tar_prompt": {"type": "string"},
        "code_plan": {"type": "string"},
        "new_code": {"type": "string"},
    },
    "required": [
        "diagnosis",
        "verdict",
        "action",
        "reason",
        "region_mode",
        "mode",
        "start_step",
        "lam",
        "tar_cfg",
        "beta",
        "tar_prompt",
        "code_plan",
        "new_code",
    ],
    "additionalProperties": False,
}

REVIEW_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "verdict": {"type": "string", "enum": ["pass", "partial", "fail"]},
        "action": {
            "type": "string",
            "enum": ["ACCEPT", "TUNE_SAMPLER", "REVISE_CODE_AND_RERUN", "CHAIN_CODE_ON_OUTPUT"],
        },
        "reason": {"type": "string"},
        "region_mode": {"type": "string", "enum": list(REGION_MODES_V2)},
        "mask_box": _BOX_SCHEMA,
        "preserve_box": _BOX_SCHEMA,
        "mode": {"type": "string", "enum": ["flowedit_fresh", "unified_lambda", "code_only"]},
        "start_step": {"type": "integer"},
        "lam": {"type": "number"},
        "tar_cfg": {"type": "number"},
        "beta": {"type": "number"},
        "tar_prompt": {"type": "string"},
        "code_plan": {"type": "string"},
        "new_code": {"type": "string"},
    },
    "required": [
        "diagnosis",
        "verdict",
        "action",
        "reason",
        "region_mode",
        "mask_box",
        "preserve_box",
        "mode",
        "start_step",
        "lam",
        "tar_cfg",
        "beta",
        "tar_prompt",
        "code_plan",
        "new_code",
    ],
    "additionalProperties": False,
}

FINAL_SELECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "best_round": {"type": "integer", "enum": [1, 2, 3]},
        "verdict": {"type": "string", "enum": ["pass", "partial", "fail"]},
    },
    "required": ["reason", "best_round", "verdict"],
    "additionalProperties": False,
}

CODE_FIX_SCHEMA = {
    "type": "object",
    "properties": {
        "note": {"type": "string"},
        "fixed_code": {"type": "string"},
    },
    "required": ["note", "fixed_code"],
    "additionalProperties": False,
}


@dataclass
class TI2IConfig:
    backbone: str = "qwen"  # flux | qwen | longcat
    profile: str = "v2"  # v2 (5 semantic masks + style_filters + Cholesky) | v1 (2-mode global/draft_mask)
    model_path: str | None = None
    steps: int = 0
    max_rounds: int = 3
    prompt_mode: str = "agent"  # agent | fixed_instruction
    enable_style_ref_color: bool = True
    vlm_backend: str = "openai"  # openai | codex
    vlm_model: str = "gpt-6.2-sol"
    vlm_reasoning: str = "medium"
    vlm_timeout: int = 240
    vlm_retries: int = 3
    budget_usd: float = 50.0
    device: str = "cuda"
    save_contact_sheet: bool = True


def _sanitize_box(raw) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return []
    try:
        vals = [round(float(max(0.0, min(1.0, v))), 4) for v in raw]
        x1, x2 = sorted((vals[0], vals[2]))
        y1, y2 = sorted((vals[1], vals[3]))
        if (x2 - x1) < 0.03 or (y2 - y1) < 0.03:
            return []
        return [x1, y1, x2, y2]
    except Exception:
        return []


def clamp_ti2i_config(cfg: dict, backbone: str = "qwen", profile: str = "v2") -> dict:
    prof = TI2I_BACKBONE_PROFILES[backbone]
    mode = cfg.get("mode", "flowedit_fresh" if backbone == "flux" else "unified_lambda")
    if mode not in ("flowedit_fresh", "unified_lambda", "code_only"):
        mode = "flowedit_fresh" if backbone == "flux" else "unified_lambda"
    start = int(max(prof["start_min"], min(prof["start_max"], int(cfg.get("start_step", prof["start_default"])))))
    lam_def = 1.0 if mode == "flowedit_fresh" else (0.5 if backbone == "flux" else 0.12)
    lam = float(max(0.0, min(1.0, float(cfg.get("lam", lam_def)))))
    tar_cfg = float(max(prof["cfg_min"], min(prof["cfg_max"], float(cfg.get("tar_cfg", prof["cfg_default"])))))
    beta = float(max(0.0, min(1.5, float(cfg.get("beta", 0.8)))))
    if backbone == "qwen":
        # Calibrated Qwen-Image guardrails (40-step schedule):
        # 1. flowedit_fresh at late start_step (>18, sigma<0.70) barely moves pixels under src_cfg=1.0 -> cap at 18.
        if mode == "flowedit_fresh":
            start = min(start, 18)
        # 2. unified_lambda with no code prior (beta<=0.05) needs sufficient initial noise & low source lock.
        elif mode == "unified_lambda" and beta <= 0.05:
            start = min(start, 16)
            lam = min(lam, 0.25)
    elif backbone == "longcat":
        # LongCat-Image uses stronger dynamic shift (mu=1.15 at 1024^2 vs Qwen's mu=0.6935), shifting the
        # sigma band ~4-5 steps later (step 16 ~= 0.826, step 21 ~= 0.741, step 23 ~= 0.700).
        if mode == "flowedit_fresh":
            start = min(start, 23)
        elif mode == "unified_lambda" and beta <= 0.05:
            start = min(start, 21)
            lam = min(lam, 0.25)
    valid_regions = REGION_MODES_V2 if profile == "v2" else REGION_MODES_V1
    rmode = cfg.get("region_mode", "draft_mask")
    if rmode not in valid_regions:
        rmode = "draft_mask"
    out = dict(
        region_mode=rmode,
        mode=mode,
        start_step=start,
        lam=round(lam, 3),
        tar_cfg=round(tar_cfg, 2),
        beta=round(beta, 3),
        tar_prompt=str(cfg.get("tar_prompt", "")).strip(),
    )
    if profile == "v2":
        out["mask_box"] = _sanitize_box(cfg.get("mask_box"))
        out["preserve_box"] = _sanitize_box(cfg.get("preserve_box"))
    else:
        out["mask_box"] = []
        out["preserve_box"] = []
    return out


# ---------------------------------------------------------------------------
# Knob & Prompt Guides
# ---------------------------------------------------------------------------

FLUX_V1_GUIDE = """
SINGLE-CHANNEL RENDERER SPECIFICATION (frozen FLUX.1-dev, 28-step flow schedule):
Modes:
1. `flowedit_fresh`: per-step fresh-noise contrastive FlowEdit (implicit lam=1.0) anchored on `(1 - beta_init)*zsrc + beta_init*zdraft`, stepping purely by `v_tar - v_src`. Preserves artistic or non-photographic code-draft texture while refining toward `tar_prompt` and strictly preserving structure.
2. `unified_lambda`: fixed-noise unified ODE where `lam` in [0.0, 1.0] interpolates between free regeneration (`lam=0.0`) and strict source trajectory anchoring (`lam=1.0`), and `beta` in [0.0, 1.5] weights the code draft prior inside the edit region.
3. `code_only`: exact pixel output with zero diffusion steps and no VAE blur.

Core knobs:
- `start_step` (2..25): earlier = higher initial noise and larger geometric/textural freedom; later = closer to the input.
- `lam` (0.0..1.0, used in `unified_lambda`): higher = stronger preservation of source geometry/texture; lower = freer transformation.
- `tar_cfg` (2.0..10.0): higher = stronger adherence to `tar_prompt`.
- `beta` (0.0..1.5): strength of the 2D code draft prior (`0.0` ignores the code draft; `>0` injects the code draft's spatial/color/structural prior).
- `region_mode`: `"global"` (full frame) or `"draft_mask"` (strictly locks pixels outside the code draft's changed region).

PROMPT ENCODING CONSTRAINT (FLUX CLIP-L 77-token limit & medium hygiene):
- Keep both `src_prompt` and `tar_prompt` concise (<= 55 words) and front-load medium, style, material, or target changes in the first 20 words.
- Strip source-medium jargon (photo/camera/selfie) from `tar_prompt` when converting into a non-photographic style.
- For removals/cleanup, name the unwanted attribute explicitly in `src_prompt` and describe only the desired clean state positively in `tar_prompt`.
"""

QWEN_V1_GUIDE = """
SINGLE-CHANNEL RENDERER SPECIFICATION (frozen Qwen/Qwen-Image 20B MMDiT, 40-step flow schedule, True CFG):
Modes:
1. `unified_lambda` (PRIMARY workhorse on Qwen-Image): fixed-noise ODE where `lam` in [0.0, 1.0] interpolates between free Qwen-Image synthesis (`lam=0.0`) and source anchoring (`lam=1.0`), and `beta` in [0.0, 1.5] weights the 2D code draft initialization.
2. `flowedit_fresh`: per-step fresh-noise contrastive FlowEdit stepping by `v_tar - v_src`. Best when strict pixel/pose/brushstroke preservation is needed.
3. `code_only`: exact pixel output with zero diffusion steps.

Core knobs (40-step schedule):
- `start_step` (4..36): earlier = higher noise and greater freedom; later = closer to input.
- `lam` (0.0..1.0): `0.0` = pure synthesis; `0.15..0.45` = balanced anchor + natural re-rendering; `0.6..1.0` = strict lock.
- `tar_cfg` (2.5..6.0, True CFG — never exceed 6.0): default `4.0`.
- `beta` (0.0..1.5): `0.0` ignores the draft; `0.7..1.0` injects strong layout/color/material prior from code.
- `region_mode`: `"global"` or `"draft_mask"`.

PROMPT ENGINEERING (Qwen2.5-VL-7B — rich detail, no 77-token truncation):
- Keep `src_prompt` and `tar_prompt` structurally parallel so contrastive velocity cancels shared content cleanly.
- Strip source-medium jargon from `tar_prompt` for non-photographic styles, and use positive-target wording for removals/cleanup.
"""

V2_GUIDE = """
SINGLE-CHANNEL RENDERER SPECIFICATION ({bb_label}, {steps}-step flow schedule):
Modes (`mode`):
1. `unified_lambda`: fixed-noise ODE where `lam` in [0.0, 1.0] interpolates between free synthesis (`lam=0.0`) and source anchoring (`lam=1.0`), and `beta` in [0.0, 1.5] weights the 2D code draft initialization (`(1-beta)*zsrc + beta*zdraft`).
2. `flowedit_fresh`: fresh-noise contrastive ODE stepping strictly by `v_tar - v_src` anchored on `(1-beta_init)*zsrc + beta_init*zdraft`.
   - Great for portrait/facial edits (`head_soft_mask` / `person_soft_mask`) with `beta=0.0` to preserve fine skin pores, eyeglasses, and clothing details, and for preserving crisp discrete graphic drafts (`xdog_manga_screentone`, `pixel_art_crisp`, `pointillist_dots`).
3. `code_only`: lossless exact pixel output (0 NFE, 0 VAE blur). Ideal for crisp text overlays, exact tint shifts, or standalone graphic filters.

PREBUILT `style_filters` (`import style_filters as sf` — ALREADY PRE-LOADED AS `sf`):
When performing an artistic style transfer (NOT for realistic portraits or local edits), use these tuned deterministic NPR primitives (optionally blended or post-adjusted with `cv2`/`np`):
- `sf.kuwahara_oil(img, radius=7, passes=2, impasto_relief=0.28, saturation=1.3, canvas_grain=0.04)`
- `sf.slic_impasto_painting(img, n_segments=1100, compactness=14.0, saturation=1.35, ridge_strength=0.22)`
- `sf.watercolor_wet_edge(img, sigma_s=55.0, sigma_r=0.42, edge_darkening=0.32, paper_bleach=0.14, paper_grain=0.05)`
- `sf.sumi_ink_wash(img, wash_levels=6, whitespace_quantile=0.76, brush_stroke_strength=0.8, paper_rgb=(247, 243, 233))`
- `sf.xdog_manga_screentone(img, sigma=0.85, k=1.6, p=21.0, eps=-0.012, phi=12.0, dot_period=6)`
- `sf.cel_anime_shade(img, n_tones=4, saturation=1.38, line_strength=0.72, warm_bloom=0.15)`
- `sf.pointillist_dots(img, dot_radius=5, chroma_jitter=0.14, saturation=1.45)`
- `sf.pixel_art_crisp(img, grid_long_side=112, n_colors=24, saturation=1.28, outline_strength=0.35)`
- `sf.clay_stop_motion(img, n_regions=550, bevel_strength=0.3, saturation=1.25, thumbprint_grain=0.035)`
- `sf.tps_warp(img, src_points, dst_points, anchor_border=True)`

SEMANTIC MASKING MODES (`region_mode` + normalized `[x1, y1, x2, y2]` boxes in `[0, 1]`, or `[]` when unused):
1. `"draft_mask"` (`mask_box=[]`, `preserve_box=[]`): locks pixels strictly outside the Python draft's changed pixels. Use for local spatial, object add/remove/replace, color, background, and text edits.
2. `"global"` (`mask_box=[]`, optional `preserve_box=[x1, y1, x2, y2]`): full-frame rendering for holistic style/tone/weather/lighting changes. Optional tight face `preserve_box` boosts `lam_face = max(lam, 0.36)` over the face.
3. `"head_soft_mask"` (`mask_box=[x1, y1, x2, y2]`): feathered elliptical mask around head+hair+neck for localized facial/expression/hairstyle edits.
4. `"person_soft_mask"` (`mask_box=[x1, y1, x2, y2]`): GrabCut body-contour soft mask around person/torso for body/clothing edits while locking background.
5. `"bg_only_keep_person"` (`mask_box=[x1, y1, x2, y2]`): keeps the foreground person real while restyling/replacing the background via GrabCut matte + Telea-inpainted background plate.

OPTIONAL REFERENCE PALETTE CONTROL (`use_style_ref_color` + `style_ref_prompt`):
- Set `use_style_ref_color = true` (with a rich standalone style scene description in `style_ref_prompt`) ONLY for painterly/color-driven global style transfers where Cholesky color matching sharpens color harmony; leave `false` otherwise.

PROMPT HYGIENE:
- Keep `src_prompt` and `tar_prompt` structurally parallel so `v_tar - v_src` cancels shared content cleanly.
- Medium hygiene: never leave photo/camera/selfie words in `tar_prompt` for non-photographic styles.
- Positive-target hygiene for removals/cleanup: name the unwanted attribute explicitly in `src_prompt` and describe ONLY the desired clean state positively in `tar_prompt` (never write `"without X"` or `"X removed"`).
"""


LONGCAT_V1_GUIDE = """
SINGLE-CHANNEL RENDERER SPECIFICATION (frozen LongCat-Image 6B MMDiT, 40-step dynamic-shift mu=1.15 schedule, True CFG):
Modes:
1. `unified_lambda` (PRIMARY workhorse on LongCat-Image): fixed-noise ODE where `lam` in [0.0, 1.0] interpolates between free LongCat synthesis (`lam=0.0`) and source anchoring (`lam=1.0`), and `beta` in [0.0, 1.5] weights the 2D code draft initialization.
2. `flowedit_fresh`: per-step fresh-noise contrastive FlowEdit stepping by `v_tar - v_src` (sigma-calibrated `start_step <= 23`). Best when strict pixel/pose/brushstroke preservation is needed.
3. `code_only`: exact pixel output with zero diffusion steps.

Core knobs (40-step mu=1.15 shifted schedule: step 16 ~= sigma 0.83, step 21 ~= 0.74, step 26 ~= 0.63):
- `start_step` (8..36): earlier = higher noise and greater freedom; default `16`.
- `lam` (0.0..1.0): `0.0` = pure synthesis; `0.10..0.35` = balanced anchor + natural re-rendering; `0.55..1.0` = strict lock.
- `tar_cfg` (2.5..6.5, True CFG with norm renorm): default `4.5`.
- `beta` (0.0..1.5): `0.0` ignores the draft; `0.7..1.0` injects strong layout/color/material prior from code.
- `region_mode`: `"global"` or `"draft_mask"`.

PROMPT ENGINEERING (Qwen2.5-VL-7B text encoder, no 77-token truncation):
- Keep `src_prompt` and `tar_prompt` structurally parallel so contrastive velocity cancels shared content cleanly.
- Strip source-medium jargon from `tar_prompt` for non-photographic styles, and use positive-target wording for removals/cleanup.
"""


def get_knob_guide(backbone: str, profile: str) -> str:
    prof = TI2I_BACKBONE_PROFILES[backbone]
    if profile == "v2":
        return V2_GUIDE.format(bb_label=prof["label"], steps=prof["steps"])
    if backbone == "longcat":
        return LONGCAT_V1_GUIDE
    return QWEN_V1_GUIDE if backbone == "qwen" else FLUX_V1_GUIDE


def build_plan_prompt(
    instruction: str,
    orig_size: tuple[int, int],
    init_code: str,
    init_mask_frac: float,
    backbone: str = "qwen",
    profile: str = "v2",
) -> str:
    w_orig, h_orig = orig_size
    bb_label = TI2I_BACKBONE_PROFILES[backbone]["label"]
    guide = get_knob_guide(backbone, profile)
    libs = (
        "PIL (Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps), numpy as np, cv2, math, colorsys, random, skimage, scipy, style_filters as sf (`sf` is pre-loaded)"
        if profile == "v2"
        else "PIL (Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps), numpy as np, cv2, math, colorsys, random"
    )
    return f"""You are the Round-0 visual planner, prompt engineer, and pixel-code engineer for a closed-loop image editing agent on {bb_label}.

ATTACHED IMAGES:
1. Image 1: ORIGINAL source image (size {w_orig}x{h_orig}).
2. Image 2: Initial Python CODE DRAFT (changed pixel fraction: {init_mask_frac:.3f}).

EDIT INSTRUCTION:
"{instruction}"

INITIAL `edit_image.py` (first 3500 chars):
```python
{init_code[:3500]}
```
{guide}

REASON FROM FIRST PRINCIPLES FOR ROUND 1 (`plan_note` FIRST):
1. Choose the appropriate `region_mode` (and normalized `[x1, y1, x2, y2]` boxes if applicable).
2. Choose `(mode, start_step, lam, tar_cfg, beta)` and parallel contrastive prompts `(src_prompt, tar_prompt)`.
3. Decide whether to author/upgrade the 2D code draft (`upgrade_initial_code`, `code_plan`, `new_code`):
   - Author clean pixel code when 2D geometry, masks, typography, color shifts, or `sf.*` NPR style priors provide strong spatial/tonal guidance (or standalone `code_only` quality).
   - Set `beta = 0.0`, `upgrade_initial_code = false`, `code_plan = ""`, `new_code = ""` when 2D overlays would hurt natural photorealistic synthesis (e.g., subtle portrait expression/lighting edits).

Code rules (when `upgrade_initial_code=true`): `def edit_image(img):` takes PIL RGB ({w_orig}, {h_orig}) and returns PIL RGB of exact same size; compute spatial coordinates proportionally from `w, h = img.size`; allowed imports ONLY: {libs}; fast (<10s), deterministic `np.random.default_rng(42)`.
"""


def build_review_prompt(
    instruction: str,
    src_prompt: str,
    round_idx: int,
    max_rounds: int,
    orig_size: tuple[int, int],
    mask_frac: float,
    cur_cfg: dict,
    cur_code: str,
    history: list[dict],
    backbone: str = "qwen",
    profile: str = "v2",
) -> str:
    w_orig, h_orig = orig_size
    bb_label = TI2I_BACKBONE_PROFILES[backbone]["label"]
    guide = get_knob_guide(backbone, profile)
    hist_str = "\n".join(
        f"- Round {h['round']}: action={h['action_taken']}, region={h['config']['region_mode']}, "
        f"mode={h['config']['mode']}, start={h['config']['start_step']}, lam={h['config']['lam']}, "
        f"cfg={h['config']['tar_cfg']}, beta={h['config']['beta']}"
        for h in history
    )
    extra_libs = ", skimage, scipy, style_filters as sf (`sf` is pre-loaded)" if profile == "v2" else ""
    return f"""You are a visual editing critic performing closed-loop refinement (Round {round_idx} of {max_rounds}) on {bb_label}.

ATTACHED IMAGES (in exact order):
1. Image 1: ORIGINAL source image (size {w_orig}x{h_orig}).
2. Image 2: Round {round_idx} CODE DRAFT / PRIOR.
3. Image 3: Round {round_idx} RENDERED OUTPUT.

EDIT INSTRUCTION:
"{instruction}"
- Current region_mode: "{cur_cfg['region_mode']}" (mask_frac={mask_frac:.3f})
- Fixed `src_prompt`: "{src_prompt}"

HISTORY:
{hist_str}

CURRENT ROUND {round_idx} CONFIG:
{json.dumps(cur_cfg, indent=2)}

CURRENT `edit_image.py` (first 3500 chars):
```python
{cur_code[:3500]}
```
{guide}

DIAGNOSIS & CAUSAL ACTION:
Judge Image 3 strictly against Image 1 and "{instruction}":
- `ACCEPT`: Image 3 cleanly fulfills the instruction with authentic visual craft AND preserves untouched identity/background/text details. Stop early (`code_plan=""`, `new_code=""`).
- `REVISE_CODE_AND_RERUN`: Image 2 draft is weak, noisy, or mis-masked — write `code_plan` and a stronger `def edit_image(img):` on Image 1 ({w_orig}x{h_orig}) + updated knobs.
- `TUNE_SAMPLER`: Draft/mask strategy is right (or `beta=0.0`), adjust knobs / `tar_prompt` / `region_mode` (`code_plan=""`, `new_code=""`).
- `CHAIN_CODE_ON_OUTPUT`: Main render succeeded but localized fine details need surgical polish — write `def edit_image(img):` on Round {round_idx} output (`ORIG_IMG` of Image 1 is pre-loaded) with `mode="code_only"` or gentle diffusion.

Code rules (when writing `new_code`): exact size ({w_orig}, {h_orig}) RGB PIL output; proportional coordinates via `w, h = img.size`; allowed imports: PIL, numpy as np, cv2, math, colorsys, random{extra_libs}; deterministic `<10s`.
"""


def build_final_select_prompt(instruction: str, region_mode: str, rounds_info: list[dict]) -> str:
    desc = "\n".join(f"- Image {i + 2} = Round {r['round']} candidate" for i, r in enumerate(rounds_info))
    return f"""Select the single best candidate for the edit instruction:
"{instruction}"
(Final region mode: "{region_mode}")

ATTACHED IMAGES (judge purely visually; do not assume later rounds are better):
- Image 1 = ORIGINAL source image
{desc}

RUBRIC:
1. Primary: convincingly, completely, and naturally fulfills "{instruction}". Never pick a near-unchanged failure just because PSNR is high.
2. Secondary: preserves untouched background, subject identity, text/logos, and natural texture.

Return a concise 1-2 sentence `reason`, `best_round` (1..{len(rounds_info)}), and `verdict` ("pass"|"partial"|"fail").
"""
