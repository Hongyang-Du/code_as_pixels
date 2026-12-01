"""Deterministic Non-Photorealistic Rendering (NPR) & Thin-Plate Spline filter library (`style_filters`).

Pre-loaded as `sf` inside the extended TI2I pixel-code sandbox:
  - `kuwahara_oil`: Sector-variance Kuwahara filter + impasto brush relief + canvas weave.
  - `slic_impasto_painting`: Multi-scale SLIC superpixel brush-dab painting.
  - `watercolor_wet_edge`: Edge-preserving wash + wet-edge pigment pooling + paper grain.
  - `sumi_ink_wash`: East Asian sumi-e ink wash on rice paper with dry-brush contours.
  - `xdog_manga_screentone`: XDoG crisp ink contours + 45-degree halftone screentones.
  - `cel_anime_shade`: Bilateral cel-shaded color bands + chromatic outlines + warm bloom.
  - `pointillist_dots`: Neo-Impressionist multi-scale optical-mixing circular pigment dabs.
  - `pixel_art_crisp`: Aspect-preserving pixel grid + median-cut palette + crisp nearest upscale.
  - `clay_stop_motion`: Matte plasticine bevel shading + subtle thumbprint grain.
  - `tps_warp`: Smooth Thin-Plate Spline anatomical image warp.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from skimage import color, exposure, filters, segmentation


def _to_float01(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_pil(arr01: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(arr01 * 255.0), 0, 255).astype(np.uint8), "RGB")


def kuwahara_oil(
    img: Image.Image | np.ndarray,
    radius: int = 7,
    passes: int = 2,
    impasto_relief: float = 0.28,
    saturation: float = 1.30,
    canvas_grain: float = 0.04,
) -> Image.Image:
    """Multi-pass 4-quadrant Kuwahara painterly filter + directional brush-ridge lighting + canvas grain."""
    cur = _to_float01(img)
    r = max(2, int(radius))
    for _ in range(max(1, int(passes))):
        lum = 0.299 * cur[..., 0] + 0.587 * cur[..., 1] + 0.114 * cur[..., 2]
        pad_c = np.pad(cur, ((r, r), (r, r), (0, 0)), mode="reflect")
        pad_l = np.pad(lum, ((r, r), (r, r)), mode="reflect")
        H, W = lum.shape
        k = r + 1
        means, vars_ = [], []
        for dy, dx in ((0, 0), (0, r), (r, 0), (r, r)):
            sub_c = pad_c[dy : dy + H + r, dx : dx + W + r]
            sub_l = pad_l[dy : dy + H + r, dx : dx + W + r]
            m_c = cv2.boxFilter(sub_c, ddepth=-1, ksize=(k, k), anchor=(0, 0), normalize=True)[:H, :W]
            m_l = cv2.boxFilter(sub_l, ddepth=-1, ksize=(k, k), anchor=(0, 0), normalize=True)[:H, :W]
            m_l2 = cv2.boxFilter(sub_l * sub_l, ddepth=-1, ksize=(k, k), anchor=(0, 0), normalize=True)[:H, :W]
            means.append(m_c)
            vars_.append(np.maximum(0.0, m_l2 - m_l * m_l))
        stack_m = np.stack(means, axis=0)
        stack_v = np.stack(vars_, axis=0)
        w = np.exp(-stack_v / (np.mean(stack_v, axis=0, keepdims=True) * 0.25 + 1e-5))
        w = w / (np.sum(w, axis=0, keepdims=True) + 1e-8)
        cur = np.sum(stack_m * w[..., None], axis=0)

    pil = _to_pil(cur)
    if abs(saturation - 1.0) > 1e-3:
        pil = ImageEnhance.Color(pil).enhance(float(saturation))
    cur = _to_float01(pil)

    if impasto_relief > 0:
        lum_p = 0.299 * cur[..., 0] + 0.587 * cur[..., 1] + 0.114 * cur[..., 2]
        gx = cv2.Sobel(lum_p, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum_p, cv2.CV_32F, 0, 1, ksize=3)
        ridge = np.tanh((gx * 0.7 + gy * 0.7) * 3.5) * float(impasto_relief) * 0.22
        cur = np.clip(cur + ridge[..., None], 0.0, 1.0)

    if canvas_grain > 0:
        H, W = cur.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        weave = (np.sin(xx * (2.0 * math.pi / 5.0)) + np.sin(yy * (2.0 * math.pi / 5.0))) * 0.5
        cur = np.clip(cur + weave[..., None] * float(canvas_grain) * 0.35, 0.0, 1.0)
    return _to_pil(cur)


def slic_impasto_painting(
    img: Image.Image | np.ndarray,
    n_segments: int = 1100,
    compactness: float = 14.0,
    saturation: float = 1.35,
    ridge_strength: float = 0.22,
) -> Image.Image:
    """Superpixel brush-dab painting using SLIC region color abstraction + soft stroke boundaries."""
    base = kuwahara_oil(img, radius=5, passes=1, impasto_relief=0.0, saturation=saturation, canvas_grain=0.0)
    arr = _to_float01(base)
    labels = segmentation.slic(arr, n_segments=int(n_segments), compactness=float(compactness), start_label=0)
    painted = color.label2rgb(labels, arr, kind="avg", bg_label=-1)
    labels_fine = segmentation.slic(arr, n_segments=int(n_segments * 2.4), compactness=float(compactness * 0.8), start_label=0)
    painted_fine = color.label2rgb(labels_fine, arr, kind="avg", bg_label=-1)
    comp = 0.55 * painted + 0.45 * painted_fine
    comp = cv2.bilateralFilter(comp.astype(np.float32), d=5, sigmaColor=0.08, sigmaSpace=5)
    if ridge_strength > 0:
        bnd = segmentation.find_boundaries(labels_fine, mode="thick").astype(np.float32)
        bnd_soft = cv2.GaussianBlur(bnd, (3, 3), 0.8)
        lum = 0.299 * comp[..., 0] + 0.587 * comp[..., 1] + 0.114 * comp[..., 2]
        gx = cv2.Sobel(lum, cv2.CV_32F, 1, 1, ksize=3)
        comp = np.clip(comp + (gx * 0.12 - bnd_soft * 0.04)[..., None] * float(ridge_strength) * 3.0, 0.0, 1.0)
    return _to_pil(comp)


def watercolor_wet_edge(
    img: Image.Image | np.ndarray,
    sigma_s: float = 55.0,
    sigma_r: float = 0.42,
    edge_darkening: float = 0.32,
    paper_bleach: float = 0.14,
    paper_grain: float = 0.05,
) -> Image.Image:
    """Translucent watercolor wash with wet-edge pigment pooling, bleached highlights, and cotton paper grain."""
    arr_u8 = np.asarray(_to_pil(_to_float01(img)))
    styl = cv2.edgePreservingFilter(arr_u8, flags=cv2.RECURS_FILTER, sigma_s=float(sigma_s), sigma_r=float(sigma_r))
    styl = cv2.stylization(styl, sigma_s=float(sigma_s), sigma_r=float(min(0.65, sigma_r + 0.1)))
    cur = styl.astype(np.float32) / 255.0

    paper_rgb = np.array([0.985, 0.972, 0.942], dtype=np.float32)
    lum = 0.299 * cur[..., 0] + 0.587 * cur[..., 1] + 0.114 * cur[..., 2]
    hi_mask = np.clip((lum - 0.55) / 0.45, 0.0, 1.0) ** 1.4
    cur = cur * (1.0 - float(paper_bleach) - 0.30 * hi_mask[..., None]) + paper_rgb * (
        float(paper_bleach) + 0.30 * hi_mask[..., None]
    )

    if edge_darkening > 0:
        grad = filters.sobel(lum)
        grad_s = cv2.GaussianBlur(grad.astype(np.float32), (5, 5), 1.2)
        pool = np.clip(grad_s * 3.2, 0.0, 1.0) * float(edge_darkening) * 0.45
        cur = np.clip(cur * (1.0 - pool[..., None]), 0.0, 1.0)

    if paper_grain > 0:
        rng = np.random.default_rng(42)
        H, W = cur.shape[:2]
        n1 = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (5, 5), 1.1)
        n2 = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (13, 13), 3.0)
        tex = (0.6 * n1 + 0.4 * n2) * float(paper_grain)
        cur = np.clip(cur + tex[..., None], 0.0, 1.0)
    return _to_pil(cur)


def sumi_ink_wash(
    img: Image.Image | np.ndarray,
    wash_levels: int = 6,
    whitespace_quantile: float = 0.76,
    brush_stroke_strength: float = 0.80,
    paper_rgb: tuple[int, int, int] = (247, 243, 233),
) -> Image.Image:
    """Traditional East Asian sumi-e ink wash: rice-paper negative space + multi-tone ink washes + dry-brush lines."""
    arr = _to_float01(img)
    u8 = (arr * 255).astype(np.uint8)
    smooth = cv2.edgePreservingFilter(u8, flags=cv2.RECURS_FILTER, sigma_s=50, sigma_r=0.38)
    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    q_hi = float(np.quantile(gray, whitespace_quantile))
    q_lo = float(np.quantile(gray, 0.04))
    norm_g = np.clip((gray - q_lo) / max(0.15, q_hi - q_lo), 0.0, 1.0)

    lv = max(3, int(wash_levels))
    quant = np.round(norm_g * lv) / lv
    wash = 0.65 * cv2.GaussianBlur(quant.astype(np.float32), (9, 9), 2.2) + 0.35 * norm_g

    g1 = cv2.GaussianBlur(gray, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.4)
    dog = g1 - 0.98 * g2
    ink_lines = 1.0 - np.clip(1.0 + np.tanh(18.0 * (dog + 0.008)), 0.0, 1.0)

    rng = np.random.default_rng(42)
    H, W = gray.shape
    bristle = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (7, 3), 1.2)
    dry = np.clip(1.0 + bristle * 0.35, 0.4, 1.3)
    ink = np.clip(wash * (1.0 - float(brush_stroke_strength) * ink_lines * dry), 0.0, 1.0)

    paper = np.array(paper_rgb, dtype=np.float32) / 255.0
    ink_dark = np.array([0.07, 0.075, 0.085], dtype=np.float32)
    out = ink[..., None] * paper[None, None, :] + (1.0 - ink[..., None]) * ink_dark[None, None, :]
    fiber = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (5, 5), 1.0) * 0.018
    return _to_pil(np.clip(out + fiber[..., None], 0.0, 1.0))


def xdog_manga_screentone(
    img: Image.Image | np.ndarray,
    sigma: float = 0.85,
    k: float = 1.6,
    p: float = 21.0,
    eps: float = -0.012,
    phi: float = 12.0,
    dot_period: int = 6,
) -> Image.Image:
    """Black-and-white manga ink drawing: crisp XDoG ink lines, solid black fills, and 45-deg halftone screentone."""
    arr = _to_float01(img)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    gray_eq = exposure.equalize_adapthist(gray, clip_limit=0.02).astype(np.float32)

    g1 = cv2.GaussianBlur(gray_eq, (0, 0), float(sigma))
    g2 = cv2.GaussianBlur(gray_eq, (0, 0), float(sigma * k))
    u = (1.0 + p) * g1 - p * g2
    lines = np.where(u >= eps, 1.0, 1.0 + np.tanh(phi * (u - eps)))

    smooth_g = cv2.bilateralFilter(gray_eq, d=9, sigmaColor=0.12, sigmaSpace=9)
    H, W = gray.shape
    yy, xx = np.mgrid[0:H, 0:W]
    ang = math.pi / 4.0
    xr = xx * math.cos(ang) - yy * math.sin(ang)
    yr = xx * math.sin(ang) + yy * math.cos(ang)
    per = max(4, int(dot_period))
    screen = 0.5 + 0.25 * (np.cos(2.0 * math.pi * xr / per) + np.cos(2.0 * math.pi * yr / per))

    tone = np.ones_like(smooth_g)
    mid = (smooth_g >= 0.20) & (smooth_g <= 0.78)
    darkness = np.clip((0.78 - smooth_g) / 0.58, 0.0, 1.0)
    tone[mid] = (screen[mid] > darkness[mid] * 0.82).astype(np.float32)
    tone[smooth_g < 0.20] = 0.0

    manga = cv2.GaussianBlur(np.minimum(lines, tone).astype(np.float32), (3, 3), 0.45)
    return _to_pil(np.repeat(manga[..., None], 3, axis=2))


def cel_anime_shade(
    img: Image.Image | np.ndarray,
    n_tones: int = 4,
    saturation: float = 1.38,
    line_strength: float = 0.72,
    warm_bloom: float = 0.15,
) -> Image.Image:
    """Hand-painted anime cel shading: flat color bands, dark warm outlines, and highlight glow."""
    arr = _to_float01(img)
    u8 = (arr * 255).astype(np.uint8)
    for _ in range(3):
        u8 = cv2.bilateralFilter(u8, d=9, sigmaColor=28, sigmaSpace=9)
    pil = ImageEnhance.Color(Image.fromarray(u8)).enhance(float(saturation))
    smooth = _to_float01(pil)

    lab = color.rgb2lab(smooth)
    L = lab[..., 0] / 100.0
    nt = max(3, int(n_tones))
    L_q = np.round(L * nt) / nt
    lab[..., 0] = (0.68 * L_q + 0.32 * L) * 100.0
    cel = np.clip(color.lab2rgb(lab), 0.0, 1.0).astype(np.float32)

    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(gray, (0, 0), 0.9)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.1)
    dog = g1 - 0.985 * g2
    edge = np.clip(-dog * 16.0 - 0.10, 0.0, 1.0) * float(line_strength)
    cel = cel * (1.0 - edge[..., None]) + (cel * 0.25) * edge[..., None]

    if warm_bloom > 0:
        hi = np.clip((L - 0.68) / 0.32, 0.0, 1.0)[..., None] * cel
        glow = cv2.GaussianBlur(hi.astype(np.float32), (0, 0), 9.0)
        cel = np.clip(cel + glow * float(warm_bloom), 0.0, 1.0)
    return _to_pil(cel)


def pointillist_dots(
    img: Image.Image | np.ndarray,
    dot_radius: int = 5,
    chroma_jitter: float = 0.14,
    saturation: float = 1.45,
) -> Image.Image:
    """Neo-Impressionist Pointillism: warm underpainting + dense optical-mixing circular pigment dots."""
    pil = ImageEnhance.Color(_to_pil(_to_float01(img))).enhance(float(saturation))
    arr = _to_float01(pil)
    H, W = arr.shape[:2]
    canvas = cv2.GaussianBlur(arr, (25, 25), 8.0) * 0.35 + np.array([0.96, 0.93, 0.86], dtype=np.float32) * 0.65
    canvas_u8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)

    rng = np.random.default_rng(42)
    radii = sorted({max(2, int(dot_radius * 1.6)), max(2, int(dot_radius)), max(1, int(dot_radius * 0.6))}, reverse=True)
    for r in radii:
        step = max(2, int(r * 1.25))
        ys = np.arange(r, H - r, step)
        xs = np.arange(r, W - r, step)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        pts = np.stack([gy.ravel(), gx.ravel()], axis=1)
        rng.shuffle(pts)
        for y0, x0 in pts:
            dy = int(rng.integers(-step // 2, step // 2 + 1))
            dx = int(rng.integers(-step // 2, step // 2 + 1))
            yc = int(np.clip(y0 + dy, 0, H - 1))
            xc = int(np.clip(x0 + dx, 0, W - 1))
            c = arr[yc, xc].copy()
            shift = rng.uniform(-chroma_jitter, chroma_jitter, size=3).astype(np.float32)
            c_u8 = tuple(int(v) for v in np.clip((c + shift) * 255.0, 0, 255))
            cv2.circle(canvas_u8, (xc, yc), int(r), c_u8, thickness=-1, lineType=cv2.LINE_AA)
    return Image.fromarray(canvas_u8, "RGB")


def pixel_art_crisp(
    img: Image.Image | np.ndarray,
    grid_long_side: int = 112,
    n_colors: int = 24,
    saturation: float = 1.28,
    outline_strength: float = 0.35,
) -> Image.Image:
    """Retro pixel art: pre-filtered downsampling, quantized sprite palette, crisp nearest-neighbor upscale."""
    pil = ImageEnhance.Color(_to_pil(_to_float01(img))).enhance(float(saturation))
    pil = ImageEnhance.Contrast(pil).enhance(1.12)
    w, h = pil.size
    scale = float(grid_long_side) / float(max(w, h))
    pw, ph = max(16, int(round(w * scale))), max(16, int(round(h * scale)))

    u8 = cv2.bilateralFilter(np.asarray(pil), d=7, sigmaColor=35, sigmaSpace=7)
    small = Image.fromarray(u8).resize((pw, ph), Image.Resampling.BILINEAR)

    if outline_strength > 0:
        sm_arr = _to_float01(small)
        lum = 0.299 * sm_arr[..., 0] + 0.587 * sm_arr[..., 1] + 0.114 * sm_arr[..., 2]
        grad = np.clip(filters.sobel(lum) * 2.5 - 0.15, 0.0, 1.0) * float(outline_strength)
        sm_arr = np.clip(sm_arr * (1.0 - grad[..., None]), 0.0, 1.0)
        small = _to_pil(sm_arr)

    quant = small.quantize(colors=max(8, int(n_colors)), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert(
        "RGB"
    )
    return quant.resize((w, h), Image.Resampling.NEAREST)


def clay_stop_motion(
    img: Image.Image | np.ndarray,
    n_regions: int = 550,
    bevel_strength: float = 0.30,
    saturation: float = 1.25,
    thumbprint_grain: float = 0.035,
) -> Image.Image:
    """Stop-motion plasticine clay aesthetic: rounded volumetric bevels, matte diffuse shading, subtle thumbprint grain."""
    arr = _to_float01(img)
    u8 = (arr * 255).astype(np.uint8)
    for _ in range(3):
        u8 = cv2.bilateralFilter(u8, d=11, sigmaColor=32, sigmaSpace=11)
    pil = ImageEnhance.Color(Image.fromarray(u8)).enhance(float(saturation))
    cur = _to_float01(pil)

    cur = 0.06 + 0.88 * (cur**0.95)
    labels = segmentation.slic(cur, n_segments=int(n_regions), compactness=18.0, start_label=0)
    bnd = segmentation.find_boundaries(labels, mode="thick").astype(np.float32)
    dist = ndimage.distance_transform_edt(1.0 - bnd).astype(np.float32)
    dome = np.tanh(dist / 6.0)
    gy, gx = np.gradient(dome)
    light = np.clip((-0.65 * gx - 0.65 * gy) * float(bevel_strength) * 0.65, -0.14, 0.14)
    cur = np.clip(cur + light[..., None], 0.0, 1.0)

    if thumbprint_grain > 0:
        H, W = cur.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        whorl = np.sin((xx * 0.22) + 2.5 * np.sin(yy * 0.06)) * float(thumbprint_grain) * 0.4
        cur = np.clip(cur + whorl[..., None], 0.0, 1.0)
    return _to_pil(cur)


def tps_warp(
    img: Image.Image | np.ndarray,
    src_points: list[tuple[float, float]],
    dst_points: list[tuple[float, float]],
    anchor_border: bool = True,
) -> Image.Image:
    """Smooth Thin-Plate Spline (TPS) image warp from `src_points` [(x,y), ...] to `dst_points` [(x,y), ...]."""
    pil = _to_pil(_to_float01(img))
    w, h = pil.size
    arr = np.asarray(pil)
    sp, dp = list(src_points), list(dst_points)
    if anchor_border:
        for bx in np.linspace(0, w - 1, 9):
            sp.extend([(bx, 0.0), (bx, float(h - 1))])
            dp.extend([(bx, 0.0), (bx, float(h - 1))])
        for by in np.linspace(0, h - 1, 9)[1:-1]:
            sp.extend([(0.0, by), (float(w - 1), by)])
            dp.extend([(0.0, by), (float(w - 1), by)])
    src_a = np.asarray(sp, dtype=np.float64)
    dst_a = np.asarray(dp, dtype=np.float64)
    gh, gw = max(32, h // 8), max(32, w // 8)
    gy, gx = np.meshgrid(np.linspace(0, h - 1, gh), np.linspace(0, w - 1, gw), indexing="ij")
    q = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rbf = RBFInterpolator(dst_a, src_a, kernel="thin_plate_spline", smoothing=1.0)
    mapped = rbf(q).reshape(gh, gw, 2).astype(np.float32)
    map_x = cv2.resize(mapped[..., 0], (w, h), interpolation=cv2.INTER_CUBIC)
    map_y = cv2.resize(mapped[..., 1], (w, h), interpolation=cv2.INTER_CUBIC)
    warped = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(warped, "RGB")
