"""Edit-region mask computation, resolution rounding, and full-res draft pasting."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..backbones.flow import downsample_mask

DEFAULT_AREA = 1024 * 1024


def gen_size(w: int, h: int, mult: int = 16, area: int = DEFAULT_AREA) -> tuple[int, int]:
    """Compute aspect-preserving `(H, W)` generation resolution (~1 MP, multiples of `mult`)."""
    r = w / h
    W = math.sqrt(area * r)
    H = W / r
    return int(round(H / mult) * mult), int(round(W / mult) * mult)


def resize_rgb(img: Image.Image, H: int, W: int) -> Image.Image:
    return img.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)


def change_mask(a: np.ndarray, b: np.ndarray, dilate_px: int = 0, thresh: float = 2.0) -> np.ndarray:
    """Binary uint8 {0, 1} mask of pixels where channel-mean abs diff exceeds `thresh`, optionally dilated."""
    d = (np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1) > thresh).astype(np.uint8)
    if dilate_px > 0 and d.any():
        k = 2 * int(dilate_px) + 1
        d = cv2.dilate(d, np.ones((k, k), np.uint8))
    return d


def edit_region(
    source: Image.Image,
    draft: Image.Image,
    H: int,
    W: int,
    thr: float = 2.0,
    dilate_px: int = 16,
) -> np.ndarray:
    """uint8 {0, 1} mask [H, W] of pixels changed by pixel code, dilated by `dilate_px` at generation resolution."""
    s = np.asarray(resize_rgb(source, H, W), np.float32)
    d = np.asarray(resize_rgb(draft, H, W), np.float32)
    return change_mask(d, s, dilate_px=dilate_px, thresh=thr)


def adaptive_edit_region(source: Image.Image, draft: Image.Image, H: int, W: int) -> np.ndarray:
    """Adaptive change mask: 16px buffer for foreground edits (<=50% area), 3px seam buffer for background edits (>50%)."""
    raw = edit_region(source, draft, H, W, thr=2.0, dilate_px=0)
    dilate = 3 if float(raw.mean()) > 0.50 else 16
    if dilate == 0:
        return raw
    k = 2 * dilate + 1
    return cv2.dilate(raw, np.ones((k, k), np.uint8))


def downsample_mask_adaptive(mask_px: np.ndarray, hw: tuple[int, int]) -> torch.Tensor:
    """Max-pool for localized foreground masks (<=50%) and majority avg-pool for background masks (>50%)."""
    if float(mask_px.mean()) > 0.50:
        m = torch.from_numpy(mask_px.astype(np.float32))[None, None]
        m = F.adaptive_avg_pool2d(m, hw)
        return (m >= 0.5).float()
    return downsample_mask(mask_px, hw, 0)


def paste_edit_fullres(
    preview_full: np.ndarray,
    view_rgb: np.ndarray,
    ed_view: np.ndarray,
    dilate_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a 512px-view code edit back onto the full-resolution preview and compute its dilated pixel mask."""
    Hf, Wf = preview_full.shape[:2]
    if ed_view.shape[:2] != (Hf, Wf):
        m_small = change_mask(ed_view, view_rgb, 0)
        up = np.array(Image.fromarray(ed_view).resize((Wf, Hf), Image.Resampling.LANCZOS))
        m_up = np.array(Image.fromarray(m_small * 255).resize((Wf, Hf), Image.Resampling.NEAREST)) > 0
        ed_full = np.where(m_up[..., None], up, preview_full)
    else:
        m_up = None
        ed_full = ed_view
    m = change_mask(ed_full, preview_full, dilate_px)
    if not m.any() and m_up is not None and m_up.any():
        if dilate_px > 0:
            k = 2 * dilate_px + 1
            m = cv2.dilate(m_up.astype(np.uint8), np.ones((k, k), np.uint8))
        else:
            m = m_up.astype(np.uint8)
    return ed_full, m
