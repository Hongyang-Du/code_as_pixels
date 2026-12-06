"""Unified 4-knob single-channel TI2I flow renderer, semantic region resolution, compositing, and metrics."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..backbones.flow import FlowBackbone, encode_text_lowvram, vel_cfg
from ..sandbox import semantic_masks as smc
from ..sandbox.region import adaptive_edit_region, downsample_mask_adaptive


def compute_edit_metrics(
    src_img: Image.Image,
    out_img: Image.Image,
    mask_arr: np.ndarray,
    is_local: bool,
) -> dict[str, float]:
    """Compute PSNR, Sobel edge correlation, and (when localized) outside-mask PSNR."""
    a = np.array(src_img, dtype=np.float32)
    b = np.array(out_img, dtype=np.float32)
    diff2 = (a - b) ** 2
    full_mse = float(diff2.mean())
    full_psnr = 99.0 if full_mse < 1e-6 else float(10.0 * math.log10((255.0**2) / full_mse))

    ga = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gax, gay = cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3)
    gbx, gby = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    ma = np.hypot(gax, gay).ravel()
    mb = np.hypot(gbx, gby).ravel()
    denom = float(np.linalg.norm(ma) * np.linalg.norm(mb)) + 1e-8
    edge_corr = float(np.dot(ma, mb) / denom)

    metrics: dict[str, float] = dict(full_psnr=round(full_psnr, 2), edge_corr=round(edge_corr, 4))
    if is_local:
        out_m = mask_arr < 0.05
        if out_m.any():
            omse = float(diff2[out_m].mean())
            opsnr = 99.0 if omse < 1e-6 else float(10.0 * math.log10((255.0**2) / omse))
            metrics["outside_mask_psnr"] = round(opsnr, 2)
    return metrics


def resolve_region_state(
    source_orig: Image.Image,
    draft_native: Image.Image,
    cfg: dict,
    H: int,
    W: int,
    device,
    spatial_ratio: int = 8,
) -> dict:
    """Resolve pixel soft mask, latent mask, spatial face-lambda map, and background plate."""
    rmode = cfg.get("region_mode", "draft_mask")
    lat_hw = (H // spatial_ratio, W // spatial_ratio)
    mask_box = cfg.get("mask_box") or []
    preserve_box = cfg.get("preserve_box") or []

    face_lam_lat = None
    if preserve_box:
        p_px = smc.soft_ellipse_mask((W, H), preserve_box, feather_frac=0.28)
        face_lam_lat = F.adaptive_avg_pool2d(torch.from_numpy(p_px)[None, None], lat_hw).to(device)

    if rmode == "global":
        soft_px = np.ones((H, W), dtype=np.float32)
        m_lat = torch.ones((1, 1, *lat_hw), dtype=torch.float32, device=device)
        return dict(
            is_local=False,
            soft_px=soft_px,
            m_lat=m_lat,
            face_lam_lat=face_lam_lat,
            src_for_render=source_orig.resize((W, H), Image.Resampling.LANCZOS),
            fg_alpha=None,
        )

    if rmode == "head_soft_mask":
        box = mask_box or [0.22, 0.08, 0.78, 0.72]
        soft_orig = smc.soft_ellipse_mask(source_orig.size, box, feather_frac=0.24)
        soft_px = cv2.resize(soft_orig, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        m_lat = F.adaptive_max_pool2d(torch.from_numpy((soft_px > 0.08).astype(np.float32))[None, None], lat_hw).to(device)
        return dict(
            is_local=True,
            soft_px=soft_px,
            m_lat=m_lat,
            face_lam_lat=face_lam_lat,
            src_for_render=source_orig.resize((W, H), Image.Resampling.LANCZOS),
            fg_alpha=None,
        )

    if rmode == "person_soft_mask":
        box = mask_box or [0.15, 0.06, 0.85, 0.96]
        min_side = min(source_orig.size)
        soft_orig = smc.grabcut_soft_mask(
            source_orig,
            box,
            dilate_px=max(16, min_side // 24),
            feather_px=max(24, min_side // 16),
            iters=5,
        )
        soft_px = cv2.resize(soft_orig, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        m_lat = F.adaptive_max_pool2d(torch.from_numpy((soft_px > 0.08).astype(np.float32))[None, None], lat_hw).to(device)
        return dict(
            is_local=True,
            soft_px=soft_px,
            m_lat=m_lat,
            face_lam_lat=face_lam_lat,
            src_for_render=source_orig.resize((W, H), Image.Resampling.LANCZOS),
            fg_alpha=None,
        )

    if rmode == "bg_only_keep_person":
        box = mask_box or [0.20, 0.08, 0.80, 0.96]
        bg_mask_orig, clean_plate_orig, fg_alpha_orig = smc.build_bg_only_mask_and_plate(source_orig, box, iters=5)
        soft_px = cv2.resize(bg_mask_orig, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        fg_alpha_px = cv2.resize(fg_alpha_orig, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        m_lat = F.adaptive_avg_pool2d(torch.from_numpy(soft_px)[None, None], lat_hw).to(device)
        m_lat = (m_lat >= 0.45).float()
        return dict(
            is_local=True,
            soft_px=soft_px,
            m_lat=m_lat,
            face_lam_lat=None,
            src_for_render=clean_plate_orig.resize((W, H), Image.Resampling.LANCZOS),
            fg_alpha=fg_alpha_px,
        )

    # Default: `draft_mask` (binary pixel-diff mask around code changes)
    mask_u8 = adaptive_edit_region(source_orig, draft_native, H, W)
    if mask_u8.sum() == 0:
        mask_u8 = np.ones((H, W), dtype=np.uint8)
    m_lat = downsample_mask_adaptive(mask_u8, lat_hw).to(device)
    return dict(
        is_local=True,
        soft_px=mask_u8.astype(np.float32),
        m_lat=m_lat,
        face_lam_lat=None,
        src_for_render=source_orig.resize((W, H), Image.Resampling.LANCZOS),
        fg_alpha=None,
    )


def composite_output(
    src_r: Image.Image,
    decoded_r: Image.Image,
    region_mode: str,
    soft_alpha_px: np.ndarray,
    fg_alpha_bg_mode: np.ndarray | None = None,
) -> Image.Image:
    """Zero-seam compositing matching each region mode while keeping untouched regions lossless."""
    s = np.asarray(src_r, dtype=np.float32)
    d = np.asarray(decoded_r.resize(src_r.size, Image.Resampling.LANCZOS), dtype=np.float32)
    H, W = s.shape[:2]

    if region_mode == "global":
        return Image.fromarray(np.clip(np.rint(d), 0, 255).astype(np.uint8), "RGB")

    if region_mode == "bg_only_keep_person" and fg_alpha_bg_mode is not None:
        fg = cv2.resize(fg_alpha_bg_mode.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        out = fg * s + (1.0 - fg) * d
        return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")

    if region_mode in ("head_soft_mask", "person_soft_mask"):
        a = cv2.resize(soft_alpha_px.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        out = a * d + (1.0 - a) * s
        return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")

    # Binary `draft_mask`: smooth inner-rim feathering
    mask_u8 = (soft_alpha_px > 0.5).astype(np.uint8)
    if mask_u8.min() > 0 or mask_u8.max() == 0:
        return decoded_r
    feather = 3.0 if float(mask_u8.mean()) > 0.50 else 6.0
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    t = np.clip(dist / feather, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., None]
    out = alpha * d + (1.0 - alpha) * s
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")


@torch.no_grad()
def generate_style_reference(
    bb: FlowBackbone,
    style_ref_prompt: str,
    H: int,
    W: int,
    seed: int,
    steps: int = 36,
    cfg: float = 4.0,
) -> Image.Image:
    """Synthesize a pure-noise style palette exemplar with the frozen backbone for Cholesky color matching."""
    bb.set_size(H, W)
    cond = encode_text_lowvram(bb, style_ref_prompt)
    sig = bb.sigmas(steps)
    x = bb.init_noise(seed)
    for i in range(len(sig) - 1):
        s = sig[i]
        v = vel_cfg(bb, x, s, cond, cfg)
        x = bb.euler_step(x, v, s, sig[i + 1])
    return Image.fromarray(bb.decode(x))


@torch.no_grad()
def render_unified_4knob(
    bb: FlowBackbone,
    zsrc: torch.Tensor,
    zdraft: torch.Tensor,
    m: torch.Tensor,
    cond_src: dict | None,
    cond_tar: dict,
    sig: list[float],
    seed: int,
    cfg: dict,
    is_local: bool,
    face_lam_lat: torch.Tensor | None = None,
    z_outside: torch.Tensor | None = None,
    src_cfg: float = 1.5,
) -> tuple[torch.Tensor, int]:
    """Single-channel frozen flow renderer controlled by `(mode, start_step, lam, tar_cfg, beta)`.

    Modes:
      - `code_only`: zero diffusion steps (exact pixel output).
      - `flowedit_fresh`: fresh per-step noise contrastive FlowEdit anchored on `(1 - beta_init)*zsrc + beta_init*zdraft`.
      - `unified_lambda`: fixed-noise ODE interpolating between free synthesis (`lam=0`) and source trajectory anchoring (`lam=1`),
        with code-draft initialization `beta_init = min(1, beta)`, optional mid-step convex re-anchoring, and optional
        face-preservation lambda boost over `face_lam_lat`.
    """
    z_out = zsrc if z_outside is None else z_outside
    mode = cfg["mode"]
    if mode == "code_only":
        return (m * zdraft + (1.0 - m) * z_out if is_local else zdraft.clone()), 0

    T = len(sig) - 1
    start = min(max(0, int(cfg["start_step"])), T - 1)
    tar_cfg = float(cfg["tar_cfg"])
    beta = float(cfg["beta"])
    inj = -1 if T <= 8 else min(start + max(4, T // 7), T - 4)
    nfe = 0

    if mode == "flowedit_fresh":
        beta_init = min(1.0, beta)
        z_anchor = (
            m * ((1.0 - beta_init) * zsrc + beta_init * zdraft) + (1.0 - m) * z_out
            if is_local
            else (1.0 - beta_init) * zsrc + beta_init * zdraft
        )
        z_fe = z_anchor.clone()
        for i in range(start, T):
            s = sig[i]
            dt = sig[i + 1] - s
            eps_i = bb.init_noise((seed + 1009 * (i + 1)) & 0xFFFFFFFF)
            x_ref_t = (1.0 - s) * z_anchor + s * eps_i
            x_tar_t = z_fe + x_ref_t - z_anchor
            v_src = vel_cfg(bb, x_ref_t, s, cond_src, src_cfg)
            v_tar = vel_cfg(bb, x_tar_t, s, cond_tar, tar_cfg)
            nfe += 2
            z_fe = z_fe + dt * (v_tar - v_src)
            if is_local:
                z_fe = m * z_fe + (1.0 - m) * z_out
        return z_fe, nfe

    # `unified_lambda`
    eps = bb.init_noise(seed)
    lam = float(cfg["lam"])
    beta_init = min(1.0, beta)
    mid_boost = 0.0 if inj < 0 else (max(0.0, beta - 0.5) * 0.5 if (not is_local or lam >= 0.35) else 0.0)
    z_init = (
        m * ((1.0 - beta_init) * zsrc + beta_init * zdraft) + (1.0 - m) * z_out
        if is_local
        else (1.0 - beta_init) * zsrc + beta_init * zdraft
    )
    x = (1.0 - sig[start]) * z_init + sig[start] * eps
    v_lin = eps - zsrc

    if face_lam_lat is not None:
        face_target = max(lam, 0.36)
        base_lam = lam + (face_target - lam) * face_lam_lat
    else:
        base_lam = lam
    lam_map = m * base_lam + (1.0 - m) * 1.0 if is_local else base_lam
    need_src_vel = (cond_src is not None) and ((lam > 0.0) or (face_lam_lat is not None))

    for i in range(start, T):
        s = sig[i]
        dt = sig[i + 1] - s
        if inj >= 0 and i == inj and mid_boost > 0 and s >= 0.25:
            pull = min(0.45, mid_boost) * min(1.0, (s - 0.20) / 0.25)
            x_draft_s = (1.0 - s) * zdraft + s * eps
            x = x + pull * m * (x_draft_s - x)
        v_tar = vel_cfg(bb, x, s, cond_tar, tar_cfg)
        nfe += 1
        if need_src_vel:
            x_src_i = (1.0 - s) * zsrc + s * eps
            v_src = vel_cfg(bb, x_src_i, s, cond_src, src_cfg)
            nfe += 1
            v_eff = v_tar - lam_map * (v_src - v_lin)
        else:
            v_eff = v_tar
        x = x + dt * v_eff
        if is_local:
            sn = sig[i + 1]
            x = m * x + (1.0 - m) * ((1.0 - sn) * z_out + sn * eps)
    return x, nfe
