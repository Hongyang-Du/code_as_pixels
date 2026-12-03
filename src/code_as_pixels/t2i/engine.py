"""Core T2I flow-matching sampler, masked latent re-entry, prompts, and pixel-code execution."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..backbones.flow import downsample_mask
from ..sandbox.region import change_mask, paste_edit_fullres
from ..sandbox.runner import run_pixel_code
from ..vlm.budget import Budget
from ..vlm.client import call_vlm

T2I_BACKBONE_DEFAULTS: dict[str, dict] = {
    "flux": dict(height=1024, width=1024, steps=50, guidance=3.5),
    "qwen": dict(height=1024, width=1024, steps=50, guidance=4.0),
    "longcat": dict(height=1024, width=1024, steps=50, guidance=4.5),
    "sd35": dict(height=512, width=512, steps=40, guidance=4.5),
    "flux2": dict(height=1024, width=1024, steps=50, guidance=4.0),
}

FRESH_SEED_BASE = 10_000_000
SDE_SEED_BASE = 20_000_000

CHECKS_PROMPT = """Check whether the image satisfies EVERY requirement in PROMPT:
1. All required objects are present (no missing or merged objects).
2. Exact object counts (count carefully so distinct objects match the requested numbers).
3. Correct colors, materials, and attributes for each object (do not bleed one object's color onto another).
4. Correct spatial relationships (left of, right of, above, below)."""

EDIT_RULES_PROMPT = """Guidelines when writing `def edit_image(img): ...`:
- Edit ONLY the region(s) that violate the prompt; leave every unaffected pixel identical (`img` is a PIL.Image RGB of stated WxH; return PIL.Image RGB of exact same WxH).
- Allowed imports: PIL (`Image`, `ImageDraw`, `ImageFilter`, `ImageEnhance`, `ImageOps`), `numpy as np`, `cv2`, `math`. No file I/O or network calls.
- Coordinates: origin top-left, x right, y down. Draw clean, roughly shaded shapes or recolors of realistic scale and position — the generator will refine texture and lighting during remaining steps. Avoid solid unshaded opaque rectangles/patches over textured backgrounds; blend or softly shade edges.
- Avoid touching background or other objects when fixing one object's color or adding a missing object; prefer localized masks or HSV color shifts confined to the target object.
- Re-entry controls & noise-budget rules (CRITICAL for photorealism):
  - Adding brand-new 3D objects from scratch with PIL shapes or doing major layout/count rewrites MUST re-enter at HIGH noise (`sigma >= 0.80`, e.g. `reentry_step <= 20` on a 50-step schedule) with `eps_mode="fresh"` and `sde_steps=3..4, eta=0.45..0.55`. Re-entering flat PIL drawings at lower noise (`sigma <= 0.72`) preserves flat 2D clipart/cartoon shapes instead of photorealizing them!
  - Mid-trajectory re-entry (`sigma` ~ `0.65..0.78`, e.g. steps `25..34`) is ideal for localized recoloring, pattern/texture edits, small shaded accessories, and clean object removal.
  - Late re-entry (`sigma <= 0.55`, e.g. steps `>= 36`) is ONLY for subtle color, material, or lighting tweaks — NEVER for drawing new objects or pasting resized cutouts.
  - `eps_mode`: `"fresh"` when adding, removing, or moving objects or doing bold structural/recolor fixes; `"reuse"` for subtle color or attribute adjustments where keeping existing lighting/structure helps.
  - `sde_steps` (`0..5`), `eta` (`0.0..0.8`), `sde_region` (`"mask"` vs `"global"`): e.g. `sde_steps=3, eta=0.5, sde_region="mask"` helps fresh-noise structural edits blend cleanly inside the edit mask; `sde_steps=0, eta=0.0` gives deterministic ODE continuation for delicate edits."""

REENTRY_HELP_TEXT = """- Re-entry step: the edited image is noised back to the noise level of the chosen re-entry step and the generator denoises from there to the final step. Re-entering at the edit step itself keeps the most of the current image; re-entering at an EARLIER step (more steps remaining, higher sigma >= 0.80) gives the generator enough noise budget to convert rough pixel drafts into photorealistic 3D objects, lighting, and shadows."""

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
class T2IConfig:
    backbone: str = "flux"
    strategy: str = "filmstrip"  # filmstrip | adaptive | multi-proposal
    model_path: str | None = None
    height: int = 0
    width: int = 0
    steps: int = 0
    guidance: float = 0.0
    seed: int = 42
    samples: int = 1
    view_size: int = 512
    max_edits: int = 2
    vlm_backend: str = "openai"  # openai | codex
    vlm_model: str = "gpt-6.2-sol"
    vlm_reasoning: str = "medium"
    vlm_timeout: int = 240
    vlm_retries: int = 3
    code_retries: int = 1
    budget_usd: float = 20.0
    device: str = "cuda"
    save_contact_sheet: bool = True

    def resolved_geometry(self) -> tuple[int, int, int, float]:
        d = T2I_BACKBONE_DEFAULTS[self.backbone]
        h = self.height or d["height"]
        w = self.width or d["width"]
        steps = self.steps or d["steps"]
        guidance = self.guidance if self.guidance > 0 else d["guidance"]
        return h, w, steps, guidance


def scaled_steps(T: int, ref_steps: list[int], ref_T: int = 50) -> list[int]:
    """Scale canonical 50-step anchor indices proportionally when using another total step count T."""
    if T == ref_T:
        return list(ref_steps)
    out = sorted({max(1, min(T - 1, int(round(s * T / ref_T)))) for s in ref_steps})
    return out


def film_steps_for(T: int) -> list[int]:
    return scaled_steps(T, [15, 25, 34, 42])


def reentry_anchors_for(T: int) -> list[int]:
    return scaled_steps(T, [10, 15, 20, 26, 31, 38])


def next_anchors_for(T: int) -> list[int]:
    return scaled_steps(T, [15, 20, 26, 31, 38, 43])


def anchor_table(sig: list[float], T: int) -> str:
    steps = sorted(set(scaled_steps(T, [10, 15, 18, 20, 25, 26, 31, 34, 38, 42, 43])))
    rows = [f"  step {k:2d}/{T}: sigma={sig[k]:.4f}, steps remaining={T - k}" for k in steps]
    return "Denoising schedule anchors (step, sigma, steps remaining):\n" + "\n".join(rows)


class NFECounter:
    def __init__(self):
        self.nfe = 0


def to_view(rgb: np.ndarray, view_size: int = 512) -> np.ndarray:
    H, W = rgb.shape[:2]
    if not view_size or W <= view_size:
        return rgb
    return np.array(Image.fromarray(rgb).resize((view_size, round(H * view_size / W)), Image.Resampling.LANCZOS))


def decode_preview(bb, x_k: torch.Tensor, v_k: torch.Tensor, sigma: float, view_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Decode one-step clean estimate x0_hat = x_t - sigma * v to full-res and resized VLM view."""
    full = bb.decode(x_k - sigma * v_k)
    return full, to_view(full, view_size=view_size)


@torch.no_grad()
def euler_sample(
    bb,
    vel_fn,
    x: torch.Tensor,
    sig: list[float],
    T: int,
    from_step: int,
    first_v: torch.Tensor | None = None,
    stop_at: int | None = None,
    sde: tuple | None = None,
    capture: list[int] | tuple[int, ...] = (),
):
    """Euler ODE with optional localized/global SDE continuation and intermediate snapshot capture.

    Returns `(x_out, v_at_stop_or_None, {step: (x_k, v_k)})`.
    """
    sde_steps, eta, sde_mask, gen = sde if sde else (0, 0.0, None, None)
    caps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    cap_set = set(capture)
    for i in range(from_step, T):
        s, sn = sig[i], sig[i + 1]
        v = first_v if (i == from_step and first_v is not None) else vel_fn(x, s)
        if i in cap_set:
            caps[i] = (x.clone(), v.clone())
        if stop_at is not None and i == stop_at:
            return x, v, caps
        if i - from_step < sde_steps and sn > 0:
            x0, e = x - s * v, x + (1.0 - s) * v
            z = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device)
            e2 = (1.0 - eta**2) ** 0.5 * e + eta * z
            if sde_mask is not None:
                e2 = sde_mask * e2 + (1.0 - sde_mask) * e
            x = (1.0 - sn) * x0 + sn * e2
            if bb.kind == "flux2":
                x = x.to(torch.bfloat16).float()
        else:
            x = bb.euler_step(x, v, s, sn)
    return x, None, caps


def clamp_common_controls(dec: dict) -> dict:
    eps = dec.get("eps_mode", "fresh")
    eps = eps if eps in ("fresh", "reuse") else "fresh"
    sde_steps = max(0, min(5, int(dec.get("sde_steps", 0) or 0)))
    eta = max(0.0, min(0.8, float(dec.get("eta", 0.0) or 0.0)))
    if sde_steps == 0:
        eta = 0.0
    reg = dec.get("sde_region", "mask")
    reg = reg if reg in ("mask", "global") else "mask"
    return dict(
        eps_mode=eps,
        sde_steps=sde_steps,
        eta=round(eta, 3),
        sde_region=reg,
        code_plan=str(dec.get("code_plan", "")).strip(),
        code=str(dec.get("code", "")),
    )


def make_sde_tuple(dec: dict, m_lat: torch.Tensor, seed: int):
    if dec["sde_steps"] > 0 and dec["eta"] > 0.0:
        return (
            dec["sde_steps"],
            dec["eta"],
            m_lat if dec["sde_region"] == "mask" else None,
            torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF),
        )
    return None


def apply_masked_reentry(
    bb,
    sig: list[float],
    x_k: torch.Tensor,
    v_k: torch.Tensor,
    k_edit: int,
    k_reentry: int,
    preview_full: np.ndarray,
    view_rgb: np.ndarray,
    ed_view: np.ndarray,
    eps_mode: str,
    fresh_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Encode a pixel-edited preview and perform masked latent re-entry at `k_reentry <= k_edit`.

    Preserves untouched latents outside `m_lat` identically when `k_reentry == k_edit`, or re-noises
    the untouched clean estimate `(x0_hat, eps_hat)` cleanly when rolling back to `k_reentry < k_edit`.
    """
    Wf = preview_full.shape[1]
    ed_full, mpx = paste_edit_fullres(preview_full, view_rgb, ed_view, round(16 * Wf / 1024))
    x0_edit = bb.encode(ed_full)
    m_lat = downsample_mask(mpx > 0, x0_edit.shape[-2:], 0).to(bb.device)
    g = torch.Generator("cpu").manual_seed(int(fresh_seed) & 0xFFFFFFFF)
    fresh = torch.randn(x_k.shape, generator=g, dtype=torch.float32).to(bb.device)
    s_e = sig[k_edit]
    if k_reentry == k_edit:
        eps_in = fresh if eps_mode == "fresh" else x_k + (1.0 - s_e) * v_k
        x_in = (1.0 - s_e) * x0_edit + s_e * eps_in
        x = torch.where(m_lat > 0, x_in, x_k)
    else:
        s_re = sig[k_reentry]
        x0_hat = x_k - s_e * v_k
        eps_hat = x_k + (1.0 - s_e) * v_k
        x_out = (1.0 - s_re) * x0_hat + s_re * eps_hat
        eps_in = fresh if eps_mode == "fresh" else eps_hat
        x_in = (1.0 - s_re) * x0_edit + s_re * eps_in
        x = torch.where(m_lat > 0, x_in, x_out)
    return x, m_lat, mpx, ed_full


def query_vlm(
    cfg: T2IConfig,
    prompt: str,
    images: list[Path],
    schema: dict,
    tel: dict,
    budget: Budget | None = None,
    stream_log_path: Path | None = None,
) -> dict:
    t0 = time.time()
    try:
        return call_vlm(
            prompt,
            images,
            schema,
            backend=cfg.vlm_backend,
            timeout=cfg.vlm_timeout,
            model=cfg.vlm_model,
            reasoning=cfg.vlm_reasoning,
            retries=cfg.vlm_retries,
            budget=budget,
            stream_log_path=stream_log_path,
            schema_name="t2i_controller",
        )
    finally:
        tel["vlm_calls"] += 1
        tel["vlm_sec"] = round(tel["vlm_sec"] + time.time() - t0, 2)


def run_t2i_code(
    cfg: T2IConfig,
    code: str,
    view_rgb: np.ndarray,
    view_path: Path,
    prompt_text: str,
    tel: dict,
    budget: Budget | None = None,
    stream_log_path: Path | None = None,
) -> tuple[np.ndarray | None, str, str]:
    """Run VLM-authored `edit_image(img)` inside the AST sandbox with automatic error/no-op retry."""
    err_last = ""
    for attempt in range(1 + max(0, int(cfg.code_retries))):
        out, err = run_pixel_code(code, view_rgb, allow_extended=False, timeout=30)
        noop = out is not None and not change_mask(out, view_rgb, 0).any()
        if out is not None and not noop:
            return out, code, ""
        err_last = err[-600:] if out is None else "code changed zero pixels"
        if attempt < int(cfg.code_retries):
            fix_prompt = (
                f"Your previous `edit_image(img)` code failed or changed no pixels for PROMPT={prompt_text!r}: {err_last}\n\n"
                f"Sandbox rules:\n"
                f"- `img` is a PIL.Image RGB of size {view_rgb.shape[1]}x{view_rgb.shape[0]}; return a PIL.Image RGB of the exact same size.\n"
                f"- Allowed imports only: PIL (Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps), numpy as np, cv2, math. No file I/O or network calls.\n"
                f"- Coordinates: origin top-left, x right, y down. Edit only what is needed to satisfy the prompt while leaving unaffected pixels untouched, and ensure pixels actually change.\n\n"
                f"Previous code:\n```python\n{code}\n```\nReturn corrected `fixed_code` defining `edit_image(img)`."
            )
            res = query_vlm(
                cfg,
                fix_prompt,
                [view_path],
                CODE_FIX_SCHEMA,
                tel,
                budget=budget,
                stream_log_path=stream_log_path,
            )
            code = str(res.get("fixed_code", ""))
    return None, code, err_last
