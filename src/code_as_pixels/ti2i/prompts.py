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
    "h3": {
        "label": "frozen MiniMaxAI/MiniMax-H3-Image (33B unified DiT + Qwen3-VL, 6-step distilled, CFG=1)",
        "steps": 6,
        "start_min": 0,
        "start_max": 5,
        "start_default": 0,
        "cfg_min": 1.0,
        "cfg_max": 1.0,
        "cfg_default": 1.0,
        "src_cfg": 1.0,
        "default_model_name": "code_as_pixels_h3",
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


def seed_select_schema(num_candidates: int) -> dict:
    """Return a structured JSON schema for selecting the winning candidate in a Best-of-K tournament."""
    k = max(2, int(num_candidates))
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "best_round": {"type": "integer", "enum": list(range(1, k + 1))},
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


def active_plan_schema(backbone: str = "qwen", profile: str = "v2") -> dict:
    """Return the Round-0 planning JSON schema tailored to `(backbone, profile)`."""
    base = PLAN_SCHEMA_V2 if profile == "v2" else PLAN_SCHEMA_V1
    if backbone == "h3":
        s = json.loads(json.dumps(base))
        s["properties"]["mode"]["enum"] = ["unified_lambda", "code_only"]
        return s
    return base


def active_review_schema(backbone: str = "qwen", profile: str = "v2") -> dict:
    """Return the closed-loop review JSON schema tailored to `(backbone, profile)`."""
    base = REVIEW_SCHEMA_V2 if profile == "v2" else REVIEW_SCHEMA_V1
    if backbone == "h3":
        s = json.loads(json.dumps(base))
        s["properties"]["mode"]["enum"] = ["unified_lambda", "code_only"]
        return s
    return base


@dataclass
class TI2IConfig:
    backbone: str = "qwen"  # flux | qwen | longcat | h3
    profile: str = "v2"  # v2 (5 semantic masks + style_filters + Cholesky) | v1 (2-mode global/draft_mask)
    model_path: str | None = None
    steps: int = 0
    max_rounds: int = 3
    best_of_k: int = 1  # Multi-seed Best-of-K visual tournament per diffusion round (1 = disabled)
    prompt_mode: str = "agent"  # agent | fixed_instruction
    enable_style_ref_color: bool = True
    vlm_backend: str = "openai"  # openai | anthropic | codex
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
    elif backbone == "h3":
        # MiniMax-H3-Image is a 6-step PDD guidance-distilled unified model (CFG=1.0, native <Picture 1> ref).
        # Contrastive v_src subtraction (lam > 0) and flowedit_fresh fight the distilled per-step PDD heads.
        if mode == "flowedit_fresh":
            mode = "unified_lambda"
        lam = 0.0
        tar_cfg = 1.0
        beta = min(1.0, beta)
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
        out["preserve_box"] = [] if backbone == "h3" else _sanitize_box(cfg.get("preserve_box"))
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


H3_GUIDE = """
UNIFIED REFERENCE-CONDITIONED RENDERER SPECIFICATION (frozen MiniMaxAI/MiniMax-H3-Image: 33.1B DiT + Qwen3-VL-32B, fixed 6-step distilled PDD schedule, CFG=1.0, native 4MP canvas):
Key architectural properties:
- Unlike pure T2I models, MiniMax-H3-Image NATIVELY accepts reference images (`<Picture 1>`, `<Picture 2>`) inside BOTH Qwen3-VL and the single-stream DiT.
- Fixed 6-step PDD sigma schedule: `step 0: σ=1.000 (full 6-step generation/edit)`, `step 1: σ=0.968`, `step 2: σ=0.888`, `step 3: σ=0.750`, `step 4: σ=0.533`, `step 5: σ=0.232`.
- Guidance-distilled (`tar_cfg = 1.0`, `lam = 0.0` are FIXED — NEVER waste a round tuning `tar_cfg` or `lam`!).

Modes & How `(start_step, beta, region_mode)` map to H3-Image:
1. **Native Context-IR H3 Edit** (`mode="unified_lambda"`, `start_step=0`, `beta=0.0`):
   - H3-Image receives `<Picture 1>` = ORIGINAL source image and runs all 6 PDD steps from `σ=1.0`.
   - Best for holistic relighting, style/material transfer, 3D pose/expression/viewpoint edits, portrait retouching, object removal/addition, and photorealistic synthesis where H3's native 33B edit prior shines.
   - Use `region_mode="global"` for holistic edits AND for background replacements with complex irregular foreground silhouettes (hair, gaps between arms/torso, soft lighting edges) so H3 blends lighting and boundaries seamlessly without hand-coded CV cutout slivers — then use `CHAIN_CODE_ON_OUTPUT` in Round 2 ONLY if a specific face/text/object drifted and needs lossless restoration from `ORIG_IMG`. Reserve `region_mode="draft_mask"` for clean localized edits (object add/remove/replace, text edits, localized color/material swaps) where the edited area has clear boundaries!
2. **Dual-Reference Code-Blueprint H3 Edit** (`mode="unified_lambda"`, `start_step=0`, `beta > 0.0`, e.g., `beta=1.0`):
   - H3-Image receives TWO reference images: `<Picture 1>` = ORIGINAL source image AND `<Picture 2>` = CODE DRAFT, running all 6 PDD steps!
   - Refer explicitly to `<Picture 1>` for preserved identity/lighting/scene and `<Picture 2>` as the exact visual layout/text/object placement guide in `tar_prompt`.
   - Best for spatial layout, counting, reasoning/diagram edits, exact object placement/size, and complex text placement where Python code establishes exact geometry and H3 renders 4MP photorealism!
3. **Masked Latent SDEdit on H3** (`mode="unified_lambda"`, `start_step in {2, 3, 4}`, `beta in [0.7, 1.0]`, `region_mode="draft_mask"` or `"global"`):
   - Starts from the noised code-draft latent at `step 2 (σ=0.888)`, `step 3 (σ=0.750)`, or `step 4 (σ=0.533)` while STILL conditioning on `<Picture 1>` (original source) for seamless lighting/palette harmony.
   - Best when a well-crafted code draft already has exact color/typography/texture/artwork that should be harmonized in-place rather than re-synthesized from scratch.
4. **`code_only`**:
   - Exact lossless pixel output (0 diffusion steps). Use ONLY for crisp flat graphics/text overlays, exact pixel color swaps, or `CHAIN_CODE_ON_OUTPUT` surgical polish restoring untouched regions from `ORIG_IMG`.

PROMPT ENGINEERING FOR MINIMAX-H3-IMAGE (Context-IR Style — CRITICAL FOR QUALITY!):
- MiniMax-H3-Image was trained with rich, explicit English **Context-IR** prompts (up to 4096 tokens, Qwen3-VL encoder) that explicitly reference `<Picture 1>` (and `<Picture 2>` whenever `start_step == 0` and `beta > 0.0`).
- Structure `tar_prompt` clearly:
  1. Explicitly name what is preserved from `<Picture 1>` (e.g., `"In <Picture 1>, the person's face, clothing, lighting, and background remain fully preserved..."`).
  2. Describe the exact target visual edit in vivid, concrete visual detail (exact wording/spelling/font for text, exact material/lighting/shadows, exact spatial position and interaction with surrounding objects).
  3. When `start_step == 0` and `beta > 0.0`, explicitly state how `<Picture 2>` guides the exact placement/layout/content while keeping the photorealism, lighting, and untouched regions of `<Picture 1>`.
  4. When changing medium/style (e.g., anime, oil painting, watercolor, 3D render), describe the entire target image in medium-native terms without leaving contradictory "photograph" wording.
- `src_prompt` is unused when `lam = 0.0` (keep a brief 1-sentence summary of `<Picture 1>`).
"""

H3_V2_EXTRA = """
V2 PROFILE EXTENSIONS (optional):
- Additional `region_mode` options: `"head_soft_mask"`, `"person_soft_mask"`, `"bg_only_keep_person"` with normalized `mask_box=[x1, y1, x2, y2]` (`preserve_box` and `use_style_ref_color` are ignored on H3; leave `preserve_box=[]`, `use_style_ref_color=false`, `style_ref_prompt=""`).
- Pre-loaded NPR helpers (`style_filters as sf`) are available inside `edit_image(img)` if needed for stylized code blueprints.
"""

H3_CRAFT_POLICY = """
EMPIRICALLY VERIFIED H3 v5 HARNESS RULES (FOLLOW STRICTLY):
1. **NEVER pair Dual-Reference (`start_step = 0, beta > 0.05`) with `region_mode = "global"`!** Global Dual-Reference leaks 2D draft artifacts across untouched regions. Whenever `start_step = 0` and `beta > 0.05`, ALWAYS use a localized mask (`region_mode = "draft_mask"` or semantic soft mask — ideal for multi-element or luminous localized edits where `<Picture 2>` sets exact layout and H3 synthesizes realistic lighting/shadows). For truly global edits (`region_mode = "global"`), set `beta = 0.0` (single `<Picture 1>` reference + exhaustive Context-IR prompt) — EXCEPT for Geometric Crop/Zoom SDEdit in Rule 2 below.
2. **Camera Motion / Zoom-In / Pan / Re-Framing via Geometric Code + Crisp `s = 3` SDEdit Super-Resolution:**
   - When the instruction requests zooming in, pushing closer, panning, or re-framing onto content already visible inside `<Picture 1>`: write clean Python geometric crop/zoom/pan code (`upgrade_initial_code = true`) executing a decisive, unmistakable framing change (e.g., 1.8x–2.5x crop or moving the subject decisively to the requested edge/third, NEVER a timid 10% shift), and run **Global Latent SDEdit (`start_step = 3`, `beta = 1.0`, `region_mode = "global"`)** so H3 super-resolves the exact geometric frame into razor-sharp, high-acuity 4MP photorealism (prefer `start_step = 3` over `4` on >1.8x crops so fine textures reconstruct crisply instead of looking soft).
   - When the instruction requests zooming out, dolly-back, camera orbit, panning to reveal wide new scenery, or 3D viewpoint changes outside the original frame, use **Native Context-IR H3 (`start_step = 0, beta = 0.0, region_mode = "global"`)** with a bold, unmistakable framing/viewpoint change.
3. **Typography, Translation, AR/UI Graphics & Exact Data Charts:**
   - **Data charts, bar/line/pie plots, tables, and numerical diagrams:** ALWAYS use exact Python code (`upgrade_initial_code = true`) for exact numbers, bars, legends, and clean typography (`code_only` for crisp flat digital charts, or masked `start_step = 3, beta = 0.95, region_mode = "draft_mask"` if embedded in a natural photo).
   - **In-image text translation, dense/multi-line/perspective typography, AND futuristic AR HUDs, holographic overlays, posters, magazines, or packaging:** do **NOT** draw crude opaque flat PIL rectangles or cramped `sdedit` text boxes. Start Round 1 with **Native Context-IR H3 (`start_step = 0, beta = 0.0, region_mode = "global"`)**, exhaustively transcribing EVERY visible source text string and its exact target translation/label verbatim (specifying sleek translucent glassmorphic HUD/editorial design or matching original font weight, color, perspective, curvature, lighting, and surface material). In Round 2, use `CHAIN_CODE_ON_OUTPUT` ONLY to restore any drifted non-text faces/objects/regions from `ORIG_IMG` losslessly.
   - **Single localized non-translation photo edits** (object add/remove/replace, localized sign edit, localized color/material swap): harmonize clean Python drafts with Masked Latent SDEdit (`start_step = 3` or `2`, `beta = 0.95`, `region_mode = "draft_mask"`) or Dual-Reference (`start_step = 0, beta = 1.0, region_mode = "draft_mask"` for luminous/3D additions) — NEVER leave raw 0-diffusion `code_only` on natural photos, and do NOT follow a `code_only` or SDEdit pass with sloppy `CHAIN_CODE_ON_OUTPUT` cutouts.
4. **FLAGSHIP OPTICAL SHARPNESS, RICH AESTHETIC CRAFT, ENVIRONMENTAL RELIGHTING & LINE-ART DEPTH:**
   - **High-Acuity Visual Quality:** NEVER produce soft, hazy, muddy, flat, sparse, or washed-out renders. Explicitly command razor-sharp optical micro-detail, crisp high-frequency surface textures (skin pores, fabric weave, hair strands, foliage, stone/metal grain), rich authentic color saturation and clean tonal contrast, natural directional lighting with realistic highlights/shadows/reflections, and dense cohesive environmental detail across foreground, midground, and background (preserve a muted/pastel palette only when `<Picture 1>` explicitly exhibits a soft pastel/desaturated artistic style to match).
   - **Reference Recontextualization (Object / Character / Style Reference & Open-Set):** Distinguish in-place editing from reference-based scene generation. When `<Picture 1>` supplies a reference character, object, or style for a brand-new scene, do NOT lock `<Picture 1>`'s original background or stiff layout: begin `tar_prompt` by exhaustively itemizing every distinctive visual trait of `<Picture 1>` (facial features, hair/fur, clothing colors/patterns/logos, object shape/materials, or exact brushwork/grain/palette/medium), and frame the referenced subject/object prominently and cleanly.
   - **Mandatory Full Environmental Relighting (Background Change / Object & Character Reference):** Explicitly command H3 to completely re-light the subject/object to match the new environment's ambient light, color temperature, soft bounce light, and realistic contact shadows — NEVER carry over mismatched harsh sunlight, forest shadow blotches, or studio glare from `<Picture 1>` onto the new scene.
   - **Line-Art / Sketch Colorization:** Transform black-and-white sketches/line drawings into fully realized, vibrantly colored, dimensionally shaded painterly or photorealistic artwork with soft directional lighting, volumetric shadows, atmospheric depth, and crisp surface textures — smoothly dissolving harsh raw black coloring-book ink outlines unless flat cartoon/comic cel-shading is explicitly requested.
5. **DECISIVE OPTICAL ENHANCEMENT, HIGH-PRESERVATION TONE GRADING & STRICT `CHAIN_CODE_ON_OUTPUT` BOUNDARY:**
   - For **deblurring, motion-blur removal, sharpening, or photo restoration**: NEVER write timid prompts. Command aggressive optical deblurring, crisp motion-freeze shutter clarity, fine natural micro-texture reconstruction, rich balanced dynamic range, and complete elimination of motion blur, defocus haze, and compression noise while strictly locking exact identity, pose, and composition. Carefully read and **transcribe verbatim EVERY visible or semi-blurry text string, sign, or logo in `<Picture 1>`** inside `tar_prompt` so diffusion restores razor-sharp exact spelling.
   - For **pure tone/color/lighting mood transfers** where scene geometry must stay unchanged, explicitly lock every subject's exact face, pose, clothing, and background geometry so Visual Consistency stays razor-tight.
   - **NEVER paste original pixels back (`CHAIN_CODE_ON_OUTPUT`)** on global enhancement/deblurring, camera motion/re-framing, or full-canvas style transfer/reference edits. Reserve `CHAIN_CODE_ON_OUTPUT` strictly for restoring clearly separable untouched faces/objects/regions after a localized, background, or text-translation edit.
"""

T2I_CRAFT_POLICY = """
EMPIRICALLY VERIFIED HARNESS RULES (FOLLOW STRICTLY):
1. **NEVER rely on pure 0-diffusion `code_only` for natural photographs, in-image text translation, signs on real surfaces, background replacement, lighting/weather/tone changes, or object compositing!** Flat PIL overlays look synthetic and hurt Visual Quality. Write a clean Python code draft and harmonize it with masked diffusion (`mode = "unified_lambda"`, `region_mode = "draft_mask"`, strong `beta = 0.85–1.0`, appropriate `start_step`) so the frozen backbone renders photorealistic lighting, grain, perspective, and edges while keeping outside pixels 100% lossless. Reserve `mode = "code_only"` strictly for crisp flat digital charts/diagrams or `CHAIN_CODE_ON_OUTPUT` surgical restoration of untouched regions from `ORIG_IMG`.
2. **NEVER paste original pixels back (`CHAIN_CODE_ON_OUTPUT`) on global enhancement/deblurring, camera motion/re-framing, or full-canvas style transfer/reference edits!** Pasting unenhanced or unmoved source pixels onto those global edits destroys quality and consistency. Reserve `CHAIN_CODE_ON_OUTPUT` strictly for restoring clearly separable untouched faces/text/objects after a localized or background edit.
3. **MAXIMIZE VISUAL CRAFT, TONAL RICHNESS & ENVIRONMENTAL DETAIL:**
   - For creative synthesis, style transfer/reference, line-art colorization, character/object placement, background replacement, and open-set scenes: NEVER write timid, pale, washed-out, flat, sparse, or minimalist prompts.
   - Explicitly specify in `tar_prompt`: rich authentic color saturation and tonal contrast, crisp focus and fine micro-texture, natural directional lighting with realistic highlights/shadows/reflections, and cohesive environmental detail across foreground, midground, and background.
   - For line-art colorization, render full, rich, vibrant color and crisp volumetric shading across the entire scene (including detailed background elements) unless pale watercolor is explicitly requested.
"""


def get_knob_guide(backbone: str, profile: str) -> str:
    prof = TI2I_BACKBONE_PROFILES[backbone]
    if backbone == "h3":
        return H3_GUIDE + (H3_V2_EXTRA if profile == "v2" else "") + H3_CRAFT_POLICY
    if profile == "v2":
        return V2_GUIDE.format(bb_label=prof["label"], steps=prof["steps"]) + T2I_CRAFT_POLICY
    if backbone == "longcat":
        return LONGCAT_V1_GUIDE + T2I_CRAFT_POLICY
    return (QWEN_V1_GUIDE if backbone == "qwen" else FLUX_V1_GUIDE) + T2I_CRAFT_POLICY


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
    if backbone == "h3":
        step2_rule = (
            "2. Choose `(mode, start_step, beta)` (`lam = 0.0` and `tar_cfg = 1.0` are FIXED on H3) and a rich Context-IR `tar_prompt` referencing `<Picture 1>` (and `<Picture 2>` when `start_step == 0` and `beta > 0`)."
        )
    else:
        step2_rule = "2. Choose `(mode, start_step, lam, tar_cfg, beta)` and parallel contrastive prompts `(src_prompt, tar_prompt)`."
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
{step2_rule}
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
    h3_diag = (
        "\nH3-SPECIFIC DIAGNOSIS:\n"
        "- `tar_cfg = 1.0` and `lam = 0.0` are FIXED on H3 — never waste a round changing `tar_cfg` or `lam`.\n"
        "- NEVER output `start_step = 0, beta > 0.05` with `region_mode = \"global\"`.\n"
        "- If H3 under-applied the edit or missed spatial layout -> rewrite `tar_prompt` with explicit `<Picture 1>` Context-IR detail, OR switch to Dual-Reference (`REVISE_CODE_AND_RERUN` with `start_step = 0, beta = 1.0, region_mode = \"draft_mask\"`) referencing `<Picture 2>`.\n"
        "- If H3 nailed a localized/background edit overall but drifted a clearly separable untouched face/text/object -> use `CHAIN_CODE_ON_OUTPUT` (`mode = \"code_only\"`) with `ORIG_IMG` to restore untouched pixels losslessly; NEVER use `CHAIN_CODE_ON_OUTPUT` on global enhancement/deblurring, camera motion/re-framing, or full-canvas style transfer/reference edits.\n"
        "- If Dual-Reference copied crude 2D artifacts from `<Picture 2>` -> either refine `new_code` or set `beta = 0.0, start_step = 0` so H3 conditions only on `<Picture 1>` + rich Context-IR `tar_prompt`.\n"
        if backbone == "h3"
        else ""
    )
    r1_bar = ""
    if round_idx == 1 and max_rounds > 1:
        if backbone == "h3":
            r1_bar = (
                "\nROUND-1 QUALITY BAR (ELEVATE IF, VISUAL QUALITY & CONSISTENCY TO FLAGSHIP LEVEL):\n"
                "- Remember final selection compares ALL rounds side-by-side and always keeps Round 1 if later rounds are not strictly better.\n"
                "- Instruction Completeness & Boldness: if ANY requested objects, translations, camera zoom/framing changes, motion-freeze sharpness, style cues, or details are missing, timid, or cramped, fix them decisively in Round 2 (e.g., use exact Python geometric crop/pan + Global SDEdit `start_step = 3, beta = 1.0, region_mode = \"global\"` for timid zoom-in/pan, or exhaustive `<Picture 1>` anatomy anchoring + bold composition for reference/open-set scenes).\n"
                "- Visual Quality & Natural Aesthetic Craft: if Image 3 looks artificially oversaturated/HDR-bloomed, pale/washed-out, flat/coloring-book-outlined, poorly re-lit (carrying mismatched source shadows), crudely overlaid with flat PIL boxes, softly blurred, or plasticky, run Round 2 (`TUNE_SAMPLER`) with crisp optical detail, natural filmic lighting, accurate `<Picture 1>` medium/palette harmony, and full environmental relighting.\n"
                "- Harmonize natural-photo `code_only`: if Round 1 used pure `code_only` on a natural photo (non-chart localized edit), run Round 2 with Masked Latent SDEdit (`start_step = 3` or `2`, `beta = 0.95`, `region_mode = \"draft_mask\"`) or Dual-Reference (`start_step = 0, beta = 1.0, region_mode = \"draft_mask\"` for luminous/3D elements).\n"
                "- Visual Consistency & `CHAIN_CODE_ON_OUTPUT` boundary: on localized, background, or text-translation edits where a separable untouched face/object/region drifted, restore it losslessly from `ORIG_IMG`; NEVER use `CHAIN_CODE_ON_OUTPUT` on global enhancement/deblurring, camera motion/re-framing, or full-canvas style transfer/reference edits, and NEVER output `start_step = 0, beta > 0.05` with `region_mode = \"global\"`.\n"
                "- `ACCEPT` at Round 1 ONLY if Image 3 is already flagship-tier across Instruction Following, Visual Quality & craft, AND Visual Consistency.\n"
            )
        else:
            r1_bar = (
                "\nROUND-1 QUALITY BAR (ELEVATE VISUAL QUALITY, RICHNESS & ADHERENCE):\n"
                "- Remember final selection compares ALL rounds side-by-side and always keeps Round 1 if later rounds are not strictly better.\n"
                "- Harmonize natural-photo `code_only`: if Round 1 used pure `code_only` on a natural photo (signs/text translation/background/lighting/compositing), run Round 2 with masked diffusion (`unified_lambda`, `region_mode = \"draft_mask\"`, `beta = 0.85–1.0`).\n"
                "- Visual Quality & Richness: if Image 3 looks pale, washed-out, flat, softly blurred, or sparsely composed, run Round 2 with a richer, higher-contrast, better-lit `tar_prompt` (and refined knobs or code prior).\n"
                "- NEVER use `CHAIN_CODE_ON_OUTPUT` on global enhancement/deblurring, camera motion/re-framing, or full-canvas style transfer/reference edits.\n"
                "- `ACCEPT` at Round 1 ONLY if Image 3 is already top-tier across Visual Consistency, Instruction Following, AND Visual Quality.\n"
            )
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
{guide}{h3_diag}{r1_bar}

DIAGNOSIS & CAUSAL ACTION:
Judge Image 3 strictly against Image 1 and "{instruction}":
- `ACCEPT`: Image 3 cleanly fulfills the instruction with authentic visual craft AND preserves untouched identity/background/text details. Stop early (`code_plan=""`, `new_code=""`).
- `REVISE_CODE_AND_RERUN`: Image 2 draft is weak, noisy, or mis-masked — write `code_plan` and a stronger `def edit_image(img):` on Image 1 ({w_orig}x{h_orig}) + updated knobs.
- `TUNE_SAMPLER`: Draft/mask strategy is right (or `beta=0.0`), adjust knobs / `tar_prompt` / `region_mode` (`code_plan=""`, `new_code=""`).
- `CHAIN_CODE_ON_OUTPUT`: Main render succeeded but localized fine details need surgical polish — write `def edit_image(img):` on Round {round_idx} output (`ORIG_IMG` of Image 1 is pre-loaded) with `mode="code_only"` or gentle diffusion.

Code rules (when writing `new_code`): exact size ({w_orig}, {h_orig}) RGB PIL output; proportional coordinates via `w, h = img.size`; allowed imports: PIL, numpy as np, cv2, math, colorsys, random{extra_libs}; deterministic `<10s`.
"""


def build_seed_select_prompt(instruction: str, num_candidates: int) -> str:
    """Build a visual tournament prompt to select the best render among K diffusion seeds."""
    desc = "\n".join(f"- Image {i + 2} = Candidate {i + 1}" for i in range(num_candidates))
    return f"""Select the single best rendered candidate for the image editing instruction:
"{instruction}"

ATTACHED IMAGES:
- Image 1 = ORIGINAL source image
{desc}

RUBRIC (balance all 3 equally):
1. Visual Quality & Richness: sharpest details, richest authentic color/lighting/contrast, zero artifacts or blur, most professional composition and craft.
2. Instruction Following: completely and accurately fulfills every part of "{instruction}" (exact text spelling, count, objects, style, motion).
3. Visual Consistency: preserves untouched identity, faces, clothing, layout, and background from Image 1.

Return a concise 1-2 sentence `reason`, `best_round` (1..{num_candidates} indexing the winning Candidate), and `verdict` ("pass"|"partial"|"fail").
"""


def build_final_select_prompt(instruction: str, region_mode: str, rounds_info: list[dict]) -> str:
    desc = "\n".join(f"- Image {i + 2} = Round {r['round']} candidate" for i, r in enumerate(rounds_info))
    return f"""Select the single best candidate for the edit instruction:
"{instruction}"
(Final region mode: "{region_mode}")

ATTACHED IMAGES (judge purely visually; do not assume later rounds are better):
- Image 1 = ORIGINAL source image
{desc}

RUBRIC (evaluate all 3 pillars rigorously):
1. **Instruction Following**: choose a candidate that completely, unmistakably, and accurately fulfills EVERY part of "{instruction}" (exact wording/translation, decisive camera framing, requested style/lighting/objects). Never prefer a barely-edited or timid candidate simply because it stays closer to Image 1.
2. **Visual Quality & Natural Aesthetic Craft**: strongly prefer authentic, natural, filmic/photographic or medium-faithful color harmony, realistic environmental relighting and contact shadows, razor-sharp optical focus, crisp typography and anatomy, and balanced uncramped composition — strictly penalize artificial oversaturated AI-HDR bloom, flat black coloring-book outlines, crude flat PIL overlays, blurry/washed-out renders, or visible cut/paste seams.
3. **Visual Consistency**: among candidates that genuinely fulfill the instruction with strong visual craft, prefer the one that best preserves untouched identity, clothing, background, pose/layout, and fine details from Image 1.

Return a concise 1-2 sentence `reason`, `best_round` (1..{len(rounds_info)}), and `verdict` ("pass"|"partial"|"fail").
"""
