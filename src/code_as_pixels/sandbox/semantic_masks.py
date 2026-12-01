"""Pure-OpenCV/NumPy semantic masking and closed-form Cholesky color transfer.

Zero extra neural detectors or segmenters: takes normalized `[x1, y1, x2, y2]` bounding boxes
supplied zero-shot by the VLM visual planner and refines them on CPU via GrabCut, feathered
ellipses, Telea inpainting, and closed-form 3x3 Cholesky color transfer.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def box_to_rect(box: list[float] | tuple[float, ...] | None, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Validate and convert normalized `[x1, y1, x2, y2]` in [0, 1] -> `(x, y, bw, bh)` pixels."""
    if not box or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if any(np.isnan(v) or np.isinf(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    px1 = max(0, min(w - 1, int(round(x1 * w))))
    py1 = max(0, min(h - 1, int(round(y1 * h))))
    px2 = max(0, min(w, int(round(x2 * w))))
    py2 = max(0, min(h, int(round(y2 * h))))
    bw, bh = px2 - px1, py2 - py1
    if bw < 12 or bh < 12:
        return None
    return (px1, py1, bw, bh)


def soft_ellipse_mask(
    size_wh: tuple[int, int],
    box: list[float] | tuple[float, ...] | None,
    feather_frac: float = 0.22,
) -> np.ndarray:
    """Return a smooth float32 `[0, 1]` feathered elliptical mask inside `(W, H)` for normalized `box`."""
    w, h = size_wh
    rect = box_to_rect(box, w, h)
    if rect is None:
        return np.zeros((h, w), dtype=np.float32)
    x, y, bw, bh = rect
    cx, cy = x + 0.5 * bw, y + 0.5 * bh
    rx, ry = max(4.0, 0.52 * bw), max(4.0, 0.52 * bh)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    norm_r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    inner = max(0.0, 1.0 - float(feather_frac))
    outer = 1.0 + float(feather_frac)
    t = np.clip((outer - norm_r) / max(1e-4, outer - inner), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _largest_component(bin_u8: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    if num <= 1:
        return bin_u8
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8)


def _grabcut_raw_mask(
    img_pil: Image.Image,
    box: list[float] | tuple[float, ...] | None,
    iters: int = 5,
) -> np.ndarray | None:
    """Run downscaled `cv2.grabCut(..., GC_INIT_WITH_RECT)` (max side 512px) and upscale binary mask."""
    w, h = img_pil.size
    if box_to_rect(box, w, h) is None:
        return None
    scale = min(1.0, 512.0 / float(max(w, h)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    rect_s = box_to_rect(box, sw, sh)
    if rect_s is None:
        return None
    rx, ry, rw, rh = rect_s
    rx = max(1, min(sw - 14, rx))
    ry = max(1, min(sh - 14, ry))
    rw = min(rw, sw - 1 - rx)
    rh = min(rh, sh - 1 - ry)
    if rw < 10 or rh < 10:
        return None

    bgr = cv2.cvtColor(np.asarray(img_pil.resize((sw, sh), Image.Resampling.BILINEAR).convert("RGB")), cv2.COLOR_RGB2BGR)
    gc_mask = np.zeros((sh, sw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, (rx, ry, rw, rh), bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg_small = _largest_component(fg_small)
    frac = float(fg_small.mean())
    if frac < 0.005 or frac > 0.98:
        return None
    fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return (fg_full > 0.5).astype(np.uint8)


def grabcut_soft_mask(
    img_pil: Image.Image,
    box: list[float] | tuple[float, ...] | None,
    dilate_px: int = 12,
    feather_px: int = 20,
    iters: int = 5,
) -> np.ndarray:
    """Smooth `[0, 1]` float32 foreground soft mask via GrabCut + largest-component cleanup."""
    w, h = img_pil.size
    fg = _grabcut_raw_mask(img_pil, box, iters=iters)
    if fg is None:
        return soft_ellipse_mask((w, h), box, feather_frac=0.22)
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    sig = max(2.0, float(feather_px) * 0.45)
    soft = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), sig)
    mx = max(0.5, float(soft.max()))
    return np.clip(soft / mx, 0.0, 1.0).astype(np.float32)


def build_bg_only_mask_and_plate(
    img_pil: Image.Image,
    subject_box: list[float] | tuple[float, ...] | None,
    iters: int = 5,
) -> tuple[np.ndarray, Image.Image, np.ndarray]:
    """Build halo-free background editing mask & Telea-inpainted clean background plate.

    Returns `(bg_mask_01, clean_bg_plate_pil, fg_alpha)`.
    """
    w, h = img_pil.size
    fg = _grabcut_raw_mask(img_pil, subject_box, iters=iters)
    if fg is None:
        fg_alpha = soft_ellipse_mask((w, h), subject_box, feather_frac=0.08)
        fg_bin = (fg_alpha > 0.35).astype(np.uint8)
    else:
        fg_alpha = np.clip(cv2.GaussianBlur(fg.astype(np.float32), (7, 7), 1.6), 0.0, 1.0).astype(np.float32)
        fg_bin = fg

    inpaint_mask = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    bgr = cv2.cvtColor(np.asarray(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    scale = min(1.0, 768.0 / float(max(w, h)))
    if scale < 0.99:
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        bgr_s = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        msk_s = (cv2.resize(inpaint_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        inp_s = cv2.inpaint(bgr_s, msk_s, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        inp_full = cv2.resize(inp_s, (w, h), interpolation=cv2.INTER_LINEAR)
        m_blend = cv2.GaussianBlur((inpaint_mask > 0).astype(np.float32), (15, 15), 4.0)[..., None]
        plate_bgr = np.clip(np.rint(m_blend * inp_full + (1.0 - m_blend) * bgr), 0, 255).astype(np.uint8)
    else:
        plate_bgr = cv2.inpaint(bgr, (inpaint_mask > 0).astype(np.uint8) * 255, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    clean_bg_plate = Image.fromarray(cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB), "RGB")
    bg_mask_01 = np.clip(1.0 - fg_alpha, 0.0, 1.0).astype(np.float32)
    return bg_mask_01, clean_bg_plate, fg_alpha


def cholesky_color_transfer(content_pil: Image.Image, style_pil: Image.Image, strength: float = 0.65) -> Image.Image:
    """Closed-form 3x3 covariance Cholesky color alignment in float32 RGB (<50 ms, zero neural models)."""
    c = np.asarray(content_pil.convert("RGB"), dtype=np.float32) / 255.0
    s = np.asarray(style_pil.convert("RGB"), dtype=np.float32) / 255.0
    cf, sf = c.reshape(-1, 3), s.reshape(-1, 3)

    mu_c, mu_s = cf.mean(axis=0, keepdims=True), sf.mean(axis=0, keepdims=True)
    c0, s0 = cf - mu_c, sf - mu_s

    eps = np.eye(3, dtype=np.float32) * 1e-4
    cov_c = (c0.T @ c0) / max(1, cf.shape[0]) + eps
    cov_s = (s0.T @ s0) / max(1, sf.shape[0]) + eps

    lc, ls = np.linalg.cholesky(cov_c), np.linalg.cholesky(cov_s)
    xform = ls @ np.linalg.inv(lc)
    matched = (c0 @ xform.T) + mu_s
    alpha = float(max(0.0, min(1.0, strength)))
    blended = (1.0 - alpha) * cf + alpha * matched
    out = np.clip(np.rint(blended.reshape(c.shape) * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")
