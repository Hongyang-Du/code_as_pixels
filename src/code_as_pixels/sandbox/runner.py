"""AST-validated, isolated subprocess sandbox for executing VLM-authored `edit_image(img)` code."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

BASE_SAFE_MODULES: set[str] = {
    "PIL",
    "numpy",
    "cv2",
    "math",
    "colorsys",
    "collections",
    "itertools",
    "functools",
    "random",
    "statistics",
    "fractions",
}

EXTENDED_SAFE_MODULES: set[str] = BASE_SAFE_MODULES | {
    "scipy",
    "skimage",
    "style_filters",
}

BANNED_CALLS: set[str] = {"open", "eval", "exec", "compile", "__import__", "breakpoint", "input"}
BANNED_ATTRS: set[str] = {
    "__subclasses__",
    "__builtins__",
    "__globals__",
    "__import__",
    "__loader__",
    "__spec__",
}

_SANDBOX_DIR = Path(__file__).resolve().parent

_RUNNER_SCRIPT = r'''
import colorsys, math, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import cv2

src, dst, code_path, orig_path, style_dir = sys.argv[1:6]
ns = {
    "Image": Image,
    "ImageDraw": ImageDraw,
    "ImageFilter": ImageFilter,
    "ImageEnhance": ImageEnhance,
    "ImageOps": ImageOps,
    "np": np,
    "numpy": np,
    "cv2": cv2,
    "math": math,
    "colorsys": colorsys,
    "random": random,
}
if style_dir:
    if style_dir not in sys.path:
        sys.path.insert(0, style_dir)
    import style_filters as sf
    ns["sf"] = sf
    ns["style_filters"] = sf
if orig_path:
    ns["ORIG_IMG"] = Image.open(orig_path).convert("RGB")

with open(code_path) as fh:
    code_src = fh.read()
exec(code_src, ns)
img = Image.open(src).convert("RGB")
out = ns["edit_image"](img)
if not isinstance(out, Image.Image):
    out = Image.fromarray(np.clip(np.asarray(out), 0, 255).astype("uint8"))
out = out.convert("RGB")
assert out.size == img.size, f"Expected size {img.size}, got {out.size}"
out.save(dst)
'''


def check_code_safety(code: str, allow_extended: bool = False) -> str:
    """Validate Python source via AST. Returns empty string if safe, or a short rejection reason."""
    allowed = EXTENDED_SAFE_MODULES if allow_extended else BASE_SAFE_MODULES
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in allowed:
                    return f"banned import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return "banned relative import"
            top = node.module.split(".")[0]
            if top not in allowed:
                return f"banned import: {node.module}"
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if name in BANNED_CALLS:
                return f"banned call: {name}"
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            return f"banned attribute: {node.attr}"
        elif isinstance(node, ast.Name) and node.id in BANNED_ATTRS:
            return f"banned name: {node.id}"
    return ""


def run_pixel_code(
    code: str,
    image: np.ndarray | Image.Image,
    orig_image: np.ndarray | Image.Image | None = None,
    allow_extended: bool = False,
    timeout: int = 30,
) -> tuple[np.ndarray | None, str]:
    """Execute `edit_image(img)` in an isolated Python `-I` subprocess.

    Returns `(edited_rgb_uint8_array, error_string)`. On failure, returns `(None, error_message)`.
    """
    err = check_code_safety(code, allow_extended=allow_extended)
    if err:
        return None, err

    pil_in = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
    pil_orig = None
    if orig_image is not None:
        pil_orig = orig_image.convert("RGB") if isinstance(orig_image, Image.Image) else Image.fromarray(orig_image).convert("RGB")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        src = str(tdp / "in.png")
        dst = str(tdp / "out.png")
        cf = str(tdp / "code.py")
        rf = str(tdp / "runner.py")
        orig = str(tdp / "orig.png") if pil_orig is not None else ""
        style_dir = str(_SANDBOX_DIR) if allow_extended else ""

        pil_in.save(src)
        if pil_orig is not None:
            pil_orig.save(orig)
        Path(cf).write_text(code)
        Path(rf).write_text(_RUNNER_SCRIPT)

        env = {
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", rf, src, dst, cf, orig, style_dir],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return None, f"timeout after {timeout}s"

        if proc.returncode != 0 or not os.path.exists(dst):
            return None, (proc.stderr or proc.stdout)[-1500:]
        return np.array(Image.open(dst).convert("RGB")), ""
