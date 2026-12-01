"""Atomic file I/O and image loading helpers."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def tmp_path(path: str | Path) -> str:
    return f"{path}.tmp{os.getpid()}"


def save_png_atomic(rgb: np.ndarray | Image.Image, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_path(p)
    im = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
    im.save(t, format="PNG")
    os.replace(t, p)


def write_json_atomic(obj, path: str | Path, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_path(p)
    with open(t, "w") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")
    os.replace(t, p)


def copy_atomic(src: str | Path, dst: str | Path) -> None:
    d = Path(dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_path(d)
    shutil.copyfile(src, t)
    os.replace(t, d)


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def compose_multi_image(paths: list[str | Path], max_side: int = 1536) -> Image.Image:
    """Load one or horizontally stitch multiple source images (with caps for very large inputs)."""
    imgs = [load_rgb(p) for p in paths]
    if len(imgs) == 1:
        im = imgs[0]
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize(
                (max(16, int(round(im.width * s))), max(16, int(round(im.height * s)))),
                Image.Resampling.LANCZOS,
            )
        return im
    target_h = min(max(im.height for im in imgs), 768)
    resized = [
        im.resize(
            (max(16, int(round(im.width * (target_h / max(1, im.height))))), target_h),
            Image.Resampling.LANCZOS,
        )
        for im in imgs
    ]
    pad = 8
    canvas = Image.new(
        "RGB",
        (sum(im.width for im in resized) + pad * (len(resized) - 1), target_h),
        (255, 255, 255),
    )
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width + pad
    if max(canvas.size) > max_side:
        s = max_side / max(canvas.size)
        canvas = canvas.resize(
            (max(16, int(round(canvas.width * s))), max(16, int(round(canvas.height * s)))),
            Image.Resampling.LANCZOS,
        )
    return canvas
