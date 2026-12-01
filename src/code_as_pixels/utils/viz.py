"""Contact-sheet and visual inspection utilities for T2I and TI2I trajectories."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io import tmp_path


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def outline_mask(img: np.ndarray, mask: np.ndarray | None, color=(0, 255, 0), px: int = 3, gap: int = 10) -> np.ndarray:
    """Draw a contour outline `gap` pixels outside `mask` so thin edits remain clearly visible."""
    if mask is None or mask.sum() == 0:
        return img
    m = cv2.dilate((mask > 0).astype(np.uint8), np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) >= 40] or cs
    out = img.copy()
    cv2.drawContours(out, cs, -1, color, px)
    return out


def change_heatmap(a: np.ndarray, b: np.ndarray, gain: float = 3.0) -> np.ndarray:
    """Compute an INFERNO difference heatmap between two RGB uint8 arrays."""
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1)
    d = np.clip(d * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def build_contact_sheet(
    panels: list[tuple[str, np.ndarray | Image.Image]],
    title: str,
    out_path: str | Path,
    cell: int = 384,
) -> None:
    """Render a horizontal labelled strip of trajectory/round panels for quick visual inspection."""
    if not panels:
        return
    pad = 12
    header_h = 34
    banner_h = 44
    n = len(panels)
    total_w = n * cell + (n + 1) * pad
    total_h = banner_h + header_h + cell + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(16, bold=True)
    f_lbl = _font(14, bold=False)
    draw.text((pad, 10), title[:180], font=f_title, fill=(20, 20, 20))
    for idx, (label, img_obj) in enumerate(panels):
        x0 = pad + idx * (cell + pad)
        draw.text((x0, banner_h + 6), label[:48], font=f_lbl, fill=(30, 30, 30))
        im = img_obj.convert("RGB") if isinstance(img_obj, Image.Image) else Image.fromarray(img_obj).convert("RGB")
        if im.size != (cell, cell):
            im = im.resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, banner_h + header_h))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_path(p)
    canvas.save(t, format="PNG")
    os.replace(t, p)
