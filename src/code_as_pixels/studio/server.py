"""Zero-dependency HTTP + SSE server for Code as Pixels Trajectory Studio (Live GPU & Offline modes)."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import queue
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..sandbox.region import change_mask
from ..t2i.engine import T2IConfig
from ..t2i.tree import TrajectoryTreeSession, export_standalone_html, import_t2i_trace_to_tree, import_ti2i_trace_to_tree
from ..utils.io import save_png_atomic, write_json_atomic
from ..utils.viz import change_heatmap, outline_mask

STATIC_DIR = Path(__file__).resolve().parent / "static"

_VARIANT_CACHE: OrderedDict[tuple[str, int, int, str], bytes] = OrderedDict()
_VARIANT_BYTES = 0
_VARIANT_LOCK = threading.Lock()
_VARIANT_BUDGET = 160 * 1024 * 1024
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_SUMMARY_CACHE: dict[str, tuple[int, dict]] = {}
_ROOT_SESSION = "__studio_root__"


def image_variant(path: Path, width: int, fmt: str = "webp") -> tuple[bytes, str]:
    """Return `path` as a fast compressed WebP/JPEG at most `width` px wide, cached in memory per mtime."""
    global _VARIANT_BYTES
    width = max(32, min(2048, int(width)))
    fmt = "webp" if fmt == "webp" else "jpeg"
    key = (str(path), path.stat().st_mtime_ns, width, fmt)
    with _VARIANT_LOCK:
        hit = _VARIANT_CACHE.get(key)
        if hit is not None:
            _VARIANT_CACHE.move_to_end(key)
            return hit, ("image/webp" if fmt == "webp" else "image/jpeg")
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        if fmt == "webp":
            try:
                im.save(buf, "WEBP", quality=76, method=1)
            except Exception:
                fmt = "jpeg"
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=78)
        else:
            im.save(buf, "JPEG", quality=78)
    data = buf.getvalue()
    with _VARIANT_LOCK:
        prev = _VARIANT_CACHE.pop(key, None)
        if prev is not None:
            _VARIANT_BYTES -= len(prev)
        _VARIANT_CACHE[key] = data
        _VARIANT_BYTES += len(data)
        while _VARIANT_BYTES > _VARIANT_BUDGET and len(_VARIANT_CACHE) > 1:
            _, evicted = _VARIANT_CACHE.popitem(last=False)
            _VARIANT_BYTES -= len(evicted)
    return data, ("image/webp" if fmt == "webp" else "image/jpeg")


def create_builtin_demo_tree(out_dir: str | Path) -> Path:
    """Create a lightweight illustrative T2I trajectory tree (Base + AI Rewind + AI Polish + Human Branch) for zero-GPU preview."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    W, H = 512, 512

    def _scene(apples: list[tuple[int, int, tuple[int, int, int]]], mug_col=(66, 126, 204), blur: float = 0.0, spoon: bool = False):
        img = Image.new("RGB", (W, H), (244, 241, 236))
        d = ImageDraw.Draw(img)
        # Soft sunlit wooden table surface
        d.rectangle([0, 310, W, H], fill=(214, 182, 146))
        d.line([0, 310, W, 310], fill=(184, 148, 112), width=3)
        # Blue ceramic mug on the right
        d.ellipse([306, 336, 444, 376], fill=(182, 152, 118))  # shadow
        d.rounded_rectangle([318, 200, 428, 355], radius=18, fill=mug_col, outline=(42, 82, 138), width=3)
        d.arc([412, 232, 458, 316], start=-90, end=90, fill=mug_col, width=12)
        d.ellipse([318, 188, 428, 214], fill=(228, 236, 246), outline=(42, 82, 138), width=3)
        if spoon:
            d.line([444, 342, 488, 322], fill=(176, 182, 190), width=6)
            d.ellipse([474, 312, 502, 330], fill=(204, 210, 218), outline=(140, 146, 154), width=2)
        # Apples on the left
        for cx, cy, col in apples:
            d.ellipse([cx - 38, cy + 28, cx + 38, cy + 48], fill=(176, 146, 114))
            d.ellipse([cx - 36, cy - 36, cx + 36, cy + 36], fill=col)
            d.ellipse([cx - 18, cy - 22, cx - 4, cy - 8], fill=(255, 224, 224))
            d.line([cx, cy - 34, cx + 5, cy - 48], fill=(104, 72, 48), width=4)
        if blur > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        return np.array(img)

    # b0: Base diffusion only drew 2 red apples (missing the 3rd apple)
    a_base = [(108, 308, (212, 56, 54)), (198, 316, (198, 48, 48))]
    # b1 (AI Round 1): Rewinds 25 -> 15 and paints a 3rd apple at (154, 250)
    a_ai1 = a_base + [(154, 250, (218, 62, 56))]
    # b2 (AI Round 2): Polishes mug shade to vivid cobalt blue at step 34
    # b3 (Human Branch): Human steers from b1 step 25 -> "Turn the leftmost apple green and add a silver spoon"
    a_hum = [(108, 308, (74, 174, 88)), (198, 316, (198, 48, 48)), (154, 250, (218, 62, 56))]

    steps = [15, 25, 34, 42]
    sigmas = [round(1.0 - k / 50.0, 4) for k in range(51)]
    blurs = {15: 6.5, 25: 3.5, 34: 1.6, 42: 0.6}

    def _write_branch(bid: str, apples, mug_col, spoon=False, start_k=0):
        frames = []
        for k in steps:
            if k < start_k:
                continue
            rel = f"branches/{bid}/step{k:02d}.png"
            save_png_atomic(_scene(apples, mug_col=mug_col, blur=blurs[k], spoon=spoon), dst / rel)
            frames.append(dict(step=k, sigma=sigmas[k], preview=rel, full_preview=rel, has_latent=False))
        final = _scene(apples, mug_col=mug_col, blur=0.0, spoon=spoon)
        rel_f = f"branches/{bid}/final.png"
        save_png_atomic(final, dst / rel_f)
        frames.append(dict(step=50, sigma=0.0, preview=rel_f, full_preview=rel_f, has_latent=False))
        return frames, final

    f0, fin0 = _write_branch("b0", a_base, (112, 134, 162))
    f1, fin1 = _write_branch("b1", a_ai1, (112, 134, 162), start_k=15)
    f2, fin2 = _write_branch("b2", a_ai1, (48, 114, 212), start_k=34)
    f3, fin3 = _write_branch("b3", a_hum, (112, 134, 162), spoon=True, start_k=25)

    def _artifacts(bid: str, prev_rgb: np.ndarray, draft_rgb: np.ndarray, parent_fin: np.ndarray, child_fin: np.ndarray):
        mpx = change_mask(draft_rgb, prev_rgb, dilate_px=8)
        rel_d = f"branches/{bid}/draft.png"
        rel_m = f"branches/{bid}/mask.png"
        rel_o = f"branches/{bid}/mask_overlay.png"
        rel_h = f"branches/{bid}/diff_vs_parent.png"
        save_png_atomic(draft_rgb, dst / rel_d)
        save_png_atomic(mpx * 255, dst / rel_m)
        save_png_atomic(outline_mask(draft_rgb, mpx, color=(0, 185, 110), px=4, gap=8), dst / rel_o)
        save_png_atomic(change_heatmap(child_fin, parent_fin, gain=3.0), dst / rel_h)
        return rel_d, rel_m, rel_o, rel_h, round(float(mpx.mean()), 4)

    p0_25 = _scene(a_base, (112, 134, 162), blur=blurs[25])
    d1 = _scene(a_ai1, (112, 134, 162), blur=blurs[25])
    b1_d, b1_m, b1_o, b1_h, b1_mf = _artifacts("b1", p0_25, d1, fin0, fin1)

    p1_34 = _scene(a_ai1, (112, 134, 162), blur=blurs[34])
    d2 = _scene(a_ai1, (48, 114, 212), blur=blurs[34])
    b2_d, b2_m, b2_o, b2_h, b2_mf = _artifacts("b2", p1_34, d2, fin1, fin2)

    p1_25 = _scene(a_ai1, (112, 134, 162), blur=blurs[25])
    d3 = _scene(a_hum, (112, 134, 162), blur=blurs[25], spoon=True)
    b3_d, b3_m, b3_o, b3_h, b3_mf = _artifacts("b3", p1_25, d3, fin1, fin3)

    code_b1 = (
        "from PIL import ImageDraw\n\n"
        "def edit_image(img):\n"
        "    out = img.copy()\n"
        "    d = ImageDraw.Draw(out)\n"
        "    # Paint a third red apple stacked cleanly behind the front two\n"
        "    d.ellipse([118, 214, 190, 286], fill=(218, 62, 56))\n"
        "    d.line([154, 216, 159, 202], fill=(104, 72, 48), width=4)\n"
        "    return out\n"
    )
    code_b2 = (
        "import numpy as np\n"
        "from PIL import Image\n\n"
        "def edit_image(img):\n"
        "    arr = np.array(img, dtype=np.float32)\n"
        "    # Deepen the muted mug into vivid cobalt blue inside its bounding region\n"
        "    roi = arr[195:360, 312:455]\n"
        "    mask = (roi[..., 2] > roi[..., 0] + 12)\n"
        "    roi[mask] = np.clip(roi[mask] * [0.48, 0.86, 1.32], 0, 255)\n"
        "    return Image.fromarray(arr.astype(np.uint8))\n"
    )
    code_b3 = (
        "import numpy as np\n"
        "from PIL import Image, ImageDraw\n\n"
        "def edit_image(img):\n"
        "    out = img.copy()\n"
        "    arr = np.array(out)\n"
        "    # Recolor the leftmost apple from red to crisp green\n"
        "    yy, xx = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]\n"
        "    apple = ((xx - 108) ** 2 + (yy - 308) ** 2) <= 37 ** 2\n"
        "    arr[apple] = np.clip(arr[apple][:, [1, 0, 2]] * [1.15, 0.85, 1.1], 0, 255)\n"
        "    out = Image.fromarray(arr)\n"
        "    # Add a small silver spoon beside the mug\n"
        "    d = ImageDraw.Draw(out)\n"
        "    d.line([444, 342, 488, 322], fill=(182, 188, 196), width=6)\n"
        "    d.ellipse([474, 312, 502, 330], fill=(204, 210, 218))\n"
        "    return out\n"
    )

    tree = dict(
        version="1.0",
        task="t2i",
        prompt="Three red apples to the left of a bright blue ceramic mug on a wooden table",
        backbone="flux",
        height=512,
        width=512,
        steps=50,
        guidance=3.5,
        seed=42,
        sigmas=sigmas,
        interactive_steps=steps,
        film_steps=steps,
        root_branch="b0",
        selected_branch="b2",
        drafts={},
        branches={
            "b0": dict(
                id="b0",
                label="Base Diffusion",
                short_summary="Plain ODE (only 2 apples)",
                author="base",
                parent_branch=None,
                edit_step=None,
                reentry_step=0,
                instruction=None,
                diagnosis="Baseline frozen ODE trajectory without programmatic intervention.",
                code_plan=None,
                code=None,
                draft=None,
                draft_view=None,
                mask=None,
                mask_overlay=None,
                diff_vs_parent=None,
                controls=None,
                nfe=50,
                seconds=11.4,
                status="done",
                frames=f0,
                final_image="branches/b0/final.png",
            ),
            "b1": dict(
                id="b1",
                label="AI Round 1",
                short_summary="Add missing 3rd red apple",
                author="ai",
                parent_branch="b0",
                edit_step=25,
                edit_sigma=sigmas[25],
                reentry_step=15,
                reentry_sigma=sigmas[15],
                instruction=None,
                diagnosis="The base generation only rendered 2 red apples instead of 3. Rewinding from step 25 back to step 15 gives diffusion full structural freedom to harmonize a third apple behind the front pair.",
                code_plan="Paint a shaded red apple silhouette with stem at (154, 250) and re-enter at step 15 with fresh masked noise + 3 SDE steps.",
                code=code_b1,
                draft=b1_d,
                draft_view=b1_d,
                mask=b1_m,
                mask_overlay=b1_o,
                diff_vs_parent=b1_h,
                controls=dict(eps_mode="fresh", sde_steps=3, eta=0.5, sde_region="mask", mask_frac=b1_mf),
                nfe=35,
                seconds=8.2,
                status="done",
                frames=f1,
                final_image="branches/b1/final.png",
            ),
            "b2": dict(
                id="b2",
                label="AI Round 2",
                short_summary="Boost mug to vivid blue",
                author="ai",
                parent_branch="b1",
                edit_step=34,
                edit_sigma=sigmas[34],
                reentry_step=34,
                reentry_sigma=sigmas[34],
                instruction=None,
                diagnosis="Count is now exact (3 red apples), but the mug looks muted slate-gray rather than bright blue. An in-place localized color boost at step 34 preserves geometry while saturating the glaze.",
                code_plan="Shift chroma inside the mug region toward vivid cobalt blue and re-enter in-place with reuse noise.",
                code=code_b2,
                draft=b2_d,
                draft_view=b2_d,
                mask=b2_m,
                mask_overlay=b2_o,
                diff_vs_parent=b2_h,
                controls=dict(eps_mode="reuse", sde_steps=0, eta=0.0, sde_region="mask", mask_frac=b2_mf),
                nfe=16,
                seconds=3.9,
                status="done",
                ai_accepted=True,
                winner=True,
                frames=f2,
                final_image="branches/b2/final.png",
            ),
            "b3": dict(
                id="b3",
                label="Human Branch 1",
                short_summary="Green left apple + silver spoon",
                author="human",
                parent_branch="b1",
                edit_step=25,
                edit_sigma=sigmas[25],
                reentry_step=25,
                reentry_sigma=sigmas[25],
                instruction="Make the leftmost apple crisp green and place a small silver spoon beside the mug.",
                diagnosis="Forked from AI Round 1 at step 25 per human instruction: hue-shifted the left apple to green and sketched a metallic spoon silhouette to the right of the mug.",
                code_plan="Apply localized circular hue shift on the left apple and draw a silver spoon at (444..502, 312..342).",
                code=code_b3,
                draft=b3_d,
                draft_view=b3_d,
                mask=b3_m,
                mask_overlay=b3_o,
                diff_vs_parent=b3_h,
                controls=dict(eps_mode="fresh", sde_steps=2, eta=0.4, sde_region="mask", mask_frac=b3_mf),
                nfe=25,
                seconds=5.8,
                status="done",
                frames=f3,
                final_image="branches/b3/final.png",
            ),
        },
        updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    write_json_atomic(tree, dst / "tree.json")
    return dst


def create_builtin_ti2i_demo_tree(out_dir: str | Path) -> Path:
    """Create an illustrative TI2I editing branch tree (Source + AI FlowEdit-Fresh + AI Unified-Lambda + Human Fork)."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    W, H = 512, 512
    T = 40
    sigmas = [round(1.0 - k / T, 4) for k in range(T + 1)]

    def _render(sky=(158, 198, 232), cup=(196, 72, 66), watercolor=False, steam=False):
        img = Image.new("RGB", (W, H), sky)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 320, W, H], fill=(208, 174, 138))
        d.ellipse([160, 344, 356, 384], fill=(176, 144, 110))
        d.rounded_rectangle([176, 196, 336, 362], radius=22, fill=cup, outline=(72, 46, 42), width=3)
        d.arc([318, 224, 376, 320], start=-90, end=90, fill=cup, width=14)
        d.ellipse([176, 182, 336, 212], fill=(242, 236, 224), outline=(72, 46, 42), width=3)
        if steam:
            for ox in (228, 256, 284):
                d.line([(ox, 174), (ox - 8, 142), (ox + 8, 112), (ox - 4, 84)], fill=(250, 248, 244), width=5)
        if watercolor:
            img = img.filter(ImageFilter.SMOOTH_MORE)
        return np.array(img)

    src = _render()
    r1_out = _render(sky=(244, 218, 182), cup=(196, 72, 66), watercolor=True)
    r2_out = _render(sky=(246, 206, 152), cup=(62, 134, 196), watercolor=True)
    h1_out = _render(sky=(246, 206, 152), cup=(62, 134, 196), watercolor=True, steam=True)

    rel_src = "branches/b0/final.png"
    save_png_atomic(src, dst / rel_src)
    save_png_atomic(src, dst / "source.png")

    def _save_child(bid: str, parent_rgb: np.ndarray, draft_rgb: np.ndarray, out_rgb: np.ndarray):
        mpx = change_mask(draft_rgb, parent_rgb, dilate_px=8)
        if not mpx.any():
            mpx = np.ones((H, W), dtype=np.uint8)
        rd, rm, ro, rh, rf = (
            f"branches/{bid}/draft.png",
            f"branches/{bid}/mask.png",
            f"branches/{bid}/mask_overlay.png",
            f"branches/{bid}/diff_vs_parent.png",
            f"branches/{bid}/final.png",
        )
        save_png_atomic(draft_rgb, dst / rd)
        save_png_atomic(mpx * 255, dst / rm)
        save_png_atomic(outline_mask(draft_rgb, mpx, color=(0, 185, 110), px=4, gap=8), dst / ro)
        save_png_atomic(change_heatmap(out_rgb, parent_rgb, gain=3.0), dst / rh)
        save_png_atomic(out_rgb, dst / rf)
        return rd, rm, ro, rh, rf, round(float(mpx.mean()), 4)

    b1_d, b1_m, b1_o, b1_h, b1_f, b1_mf = _save_child("b1", src, r1_out, r1_out)
    b2_d, b2_m, b2_o, b2_h, b2_f, b2_mf = _save_child("b2", src, r2_out, r2_out)
    b3_d, b3_m, b3_o, b3_h, b3_f, b3_mf = _save_child("b3", r2_out, h1_out, h1_out)

    tree = dict(
        version="1.0",
        task="ti2i",
        profile="v2",
        prompt="Turn the cup blue in warm sunset watercolor style",
        src_prompt="A red ceramic mug on a wooden table under a pale blue sky.",
        backbone="qwen",
        height=H,
        width=W,
        steps=T,
        guidance=4.2,
        seed=42,
        sigmas=sigmas,
        interactive_steps=[0, T],
        film_steps=[0, T],
        root_branch="b0",
        selected_branch="b2",
        drafts={},
        branches={
            "b0": dict(
                id="b0", label="Source Image", short_summary="Original input image", author="source",
                parent_branch=None, edit_step=None, reentry_step=0, instruction=None,
                diagnosis="Original unedited input image.", code_plan=None, code=None,
                draft=None, draft_view=None, mask=None, mask_overlay=None, diff_vs_parent=None,
                controls=None, nfe=0, seconds=0.0, status="done",
                frames=[dict(step=0, sigma=1.0, preview=rel_src, full_preview=rel_src, has_latent=False),
                        dict(step=T, sigma=0.0, preview=rel_src, full_preview=rel_src, has_latent=False)],
                final_image=rel_src,
            ),
            "b1": dict(
                id="b1", label="AI Round 1", short_summary="Round 1 (flowedit_fresh · λ=1.00 · s14)", author="ai",
                parent_branch="b0", edit_step=14, edit_sigma=sigmas[14], reentry_step=14, reentry_sigma=sigmas[14],
                instruction="Turn the cup blue in warm sunset watercolor style",
                diagnosis="Warm watercolor wash preserves mug geometry via flowedit_fresh, but mug color needs stronger blue shift.",
                code_plan="INIT_UPGRADED_CODE",
                code="def edit_image(img):\n    return sf.watercolor_wet_edge(img, edge_darkening=0.3)\n",
                draft=b1_d, draft_view=b1_d, mask=b1_m, mask_overlay=b1_o, diff_vs_parent=b1_h,
                controls=dict(mode="flowedit_fresh", start_step=14, lam=1.0, tar_cfg=4.2, beta=0.9, region_mode="global", mask_frac=b1_mf),
                nfe=52, seconds=7.4, status="done",
                frames=[dict(step=T, sigma=0.0, preview=b1_f, full_preview=b1_f, has_latent=False)],
                final_image=b1_f,
            ),
            "b2": dict(
                id="b2", label="AI Round 2", short_summary="Round 2 (unified_lambda · λ=0.22 · s12)", author="ai",
                parent_branch="b0", edit_step=12, edit_sigma=sigmas[12], reentry_step=12, reentry_sigma=sigmas[12],
                instruction="Turn the cup blue in warm sunset watercolor style",
                diagnosis="Recolored mug to cobalt blue in pixel draft before unified_lambda rendering; cleanly fulfills both color and watercolor style.",
                code_plan="REVISE_CODE_AND_RERUN",
                code="import numpy as np\nfrom PIL import Image\n\ndef edit_image(img):\n    arr = np.array(img)\n    arr[196:362, 176:376] = arr[196:362, 176:376][:, :, [2, 1, 0]]\n    return sf.watercolor_wet_edge(Image.fromarray(arr))\n",
                draft=b2_d, draft_view=b2_d, mask=b2_m, mask_overlay=b2_o, diff_vs_parent=b2_h,
                controls=dict(mode="unified_lambda", start_step=12, lam=0.22, tar_cfg=4.4, beta=0.95, region_mode="global", mask_frac=b2_mf),
                nfe=56, seconds=8.1, status="done", ai_accepted=True, winner=True,
                frames=[dict(step=T, sigma=0.0, preview=b2_f, full_preview=b2_f, has_latent=False)],
                final_image=b2_f,
            ),
            "b3": dict(
                id="b3", label="Human Branch 1", short_summary="Add rising steam (unified_lambda · λ=0.40 · s20)", author="human",
                parent_branch="b2", edit_step=20, edit_sigma=sigmas[20], reentry_step=20, reentry_sigma=sigmas[20],
                instruction="Add gentle white steam rising from the hot blue mug",
                diagnosis="Human prompt fork from Round 2: sketched soft rising steam wisps above the mug rim with localized draft_mask.",
                code_plan="Draw rising steam curls above mug rim",
                code="from PIL import ImageDraw\n\ndef edit_image(img):\n    out = img.copy()\n    d = ImageDraw.Draw(out)\n    for ox in (228, 256, 284):\n        d.line([(ox, 174), (ox - 8, 142), (ox + 8, 112)], fill=(250, 248, 244), width=5)\n    return out\n",
                draft=b3_d, draft_view=b3_d, mask=b3_m, mask_overlay=b3_o, diff_vs_parent=b3_h,
                controls=dict(mode="unified_lambda", start_step=20, lam=0.4, tar_cfg=4.2, beta=0.85, region_mode="draft_mask", mask_frac=b3_mf),
                nfe=40, seconds=5.5, status="done",
                frames=[dict(step=T, sigma=0.0, preview=b3_f, full_preview=b3_f, has_latent=False)],
                final_image=b3_f,
            ),
        },
        updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    write_json_atomic(tree, dst / "tree.json")
    return dst


class StudioServer:
    """State holder for live/offline Studio HTTP server (supports single session OR multi-case gallery)."""

    def __init__(
        self,
        session_dir: Path,
        live: bool = False,
        cfg: T2IConfig | None = None,
        backbone=None,
    ):
        self.live = live
        self.root_dir = Path(session_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._default_cfg = replace(cfg) if cfg else T2IConfig()
        self.cfg = replace(self._default_cfg)
        root_tree = self.root_dir / "tree.json"
        root_trace = self.root_dir / "trace.json"
        if not root_tree.exists() and root_trace.exists():
            trace = json.loads(root_trace.read_text())
            if "rounds" in trace and (self.root_dir / "source.png").exists():
                import_ti2i_trace_to_tree(self.root_dir, self.root_dir)
            else:
                import_t2i_trace_to_tree(self.root_dir, self.root_dir)

        self.case_dirs: dict[str, Path] = {}
        self._scan_gallery()
        active = next(iter(self.case_dirs), _ROOT_SESSION if self.live else None)
        self._open_session(active, self.case_dirs.get(active, self.root_dir), backbone=backbone)
        self._job_lock = threading.Lock()
        self._busy = False
        self._last_status: dict = {"event": "idle", "message": "Ready"}
        self._listeners: list[queue.Queue] = []

    def _scan_gallery(self) -> None:
        root_saved = (self.root_dir / "tree.json").exists()
        if root_saved and not self.live:
            return
        found: dict[str, Path] = {}
        if self.live and root_saved:
            found[_ROOT_SESSION] = self.root_dir
        for sub in sorted(self.root_dir.iterdir()):
            if sub.name == _ROOT_SESSION or not sub.is_dir():
                continue
            if not (sub / "tree.json").exists() and (sub / "trace.json").exists():
                tr_raw = json.loads((sub / "trace.json").read_text())
                if "rounds" in tr_raw and (sub / "source.png").exists():
                    import_ti2i_trace_to_tree(sub, sub)
                else:
                    import_t2i_trace_to_tree(sub, sub)
            if (sub / "tree.json").exists():
                found[sub.name] = sub
        if self.live:
            found = dict(sorted(found.items(), key=lambda item: (item[1] / "tree.json").stat().st_mtime_ns, reverse=True))
        self.case_dirs = found

    def _model_config(self, kind: str) -> T2IConfig:
        if kind not in ("flux", "qwen", "longcat"):
            raise ValueError(f"Unsupported backbone {kind!r}. Choose from: flux, qwen, longcat.")
        defaults = self._default_cfg
        if kind == defaults.backbone:
            return replace(defaults)
        return replace(defaults, backbone=kind, model_path=None, steps=0, guidance=0.0)

    def _open_session(self, case_id: str | None, directory: Path, *, backbone=None) -> None:
        previous = getattr(self, "session", None)
        session = TrajectoryTreeSession(directory, cfg=replace(self.cfg))
        if self.live and session.tree["branches"]:
            tree = session.tree
            self.cfg = self._model_config(tree.get("backbone", self.cfg.backbone))
            session.cfg = replace(self.cfg)
            if tree["task"] == "t2i":
                session.cfg.height, session.cfg.width = tree["height"], tree["width"]
                session.cfg.steps, session.cfg.guidance = tree["steps"], tree["guidance"]
            session.cfg.seed = tree.get("seed", session.cfg.seed)

        if backbone is not None and self._default_cfg.backbone == session.cfg.backbone:
            session._bb = backbone
        if previous and previous.cfg.backbone == session.cfg.backbone and previous._bb is not None:
            session._bb = previous._bb
            if self.live and session.tree["branches"] and session.tree["task"] == "t2i":
                session._bb.set_size(session.cfg.height, session.cfg.width)
                session._bb.cfg = session.cfg.guidance

        self.active_case, self.session_dir, self.session = case_id, directory, session

    def _require_idle(self) -> None:
        if self._busy:
            raise RuntimeError("A generation job is already running. Please wait for it to finish.")

    def switch_case(self, case_id: str) -> dict:
        with self._job_lock:
            self._require_idle()
            self._scan_gallery()
            if case_id not in self.case_dirs:
                raise KeyError(f"Unknown case_id: {case_id!r}")
            self._open_session(case_id, self.case_dirs[case_id])
            self.broadcast({"event": "tree_updated", "message": "Opened saved session"})
        return self.state_payload()

    def start_live_tree(self, kind: str, task: str) -> None:
        """Start a tree in an empty directory. Call from a job or under the job lock."""
        self.cfg = self._model_config(kind)
        case_id, directory = self.active_case, self.session_dir
        if self.session.tree_path.exists():
            directory = Path(tempfile.mkdtemp(prefix="session-", dir=self.root_dir))
            case_id = directory.name
        self._open_session(case_id, directory)
        self.session.tree["task"] = task

    def new_session(self, task: str) -> dict:
        if task not in ("t2i", "ti2i"):
            raise ValueError(f"Unknown task: {task!r}")
        with self._job_lock:
            self._require_idle()
            self.start_live_tree(self.cfg.backbone, task)
            self.broadcast({"event": "tree_updated", "message": "New session"})
        return self.state_payload()

    def set_next_backbone(self, kind: str) -> dict:
        with self._job_lock:
            self._require_idle()
            self.cfg = self._model_config(kind)
            self.broadcast({"event": "tree_updated", "message": "Changed model for new sessions"})
        return self.state_payload()

    def _gallery_summary(self) -> list[dict]:
        self._scan_gallery()
        out: list[dict] = []
        for cid, cdir in self.case_dirs.items():
            tp = cdir / "tree.json"
            try:
                mt = tp.stat().st_mtime_ns
                cached = _SUMMARY_CACHE.get(str(tp))
                if cached and cached[0] == mt:
                    out.append(cached[1])
                    continue
                tr = json.loads(tp.read_text())
                bs = tr.get("branches", {})
                sel = bs.get(tr.get("selected_branch")) or bs.get(tr.get("root_branch"))
                thumb = f"/media-case/{cid}/{sel['final_image']}?v={mt // 1_000_000_000}" if (sel and sel.get("final_image")) else ""
                item = dict(
                    id=cid,
                    task=tr.get("task", "t2i"),
                    category=tr.get("category", ""),
                    prompt=tr.get("prompt", cid),
                    backbone=tr.get("backbone", "flux"),
                    n_branches=len(bs),
                    thumb=thumb,
                )
                _SUMMARY_CACHE[str(tp)] = (mt, item)
                out.append(item)
            except Exception:
                continue
        return out

    def warm_media_cache(self) -> None:
        """Pre-encode tiny thumbnails & active-case stage frames in RAM in a background thread."""
        def _warm():
            try:
                for cid, cdir in list(self.case_dirs.items()):
                    tp = cdir / "tree.json"
                    if not tp.exists():
                        continue
                    tr = json.loads(tp.read_text())
                    bs = tr.get("branches", {})
                    sel = bs.get(tr.get("selected_branch")) or bs.get(tr.get("root_branch"))
                    if sel and sel.get("final_image"):
                        fp = cdir / sel["final_image"]
                        if fp.exists():
                            image_variant(fp, 128, "webp")
                            if cid == self.active_case:
                                image_variant(fp, 640, "webp")
                    if cid == self.active_case or not self.case_dirs:
                        for b in bs.values():
                            for rel, w in [
                                (b.get("draft_view") or b.get("draft"), 144),
                                (b.get("final_image"), 144),
                                (b.get("final_image"), 640),
                            ]:
                                if rel and (cdir / rel).exists():
                                    image_variant(cdir / rel, w, "webp")
                            for f in b.get("frames") or []:
                                rel = f.get("preview")
                                if rel and (cdir / rel).exists():
                                    image_variant(cdir / rel, 384, "webp")
            except Exception:
                pass
        threading.Thread(target=_warm, daemon=True).start()

    def broadcast(self, payload: dict) -> None:
        self._last_status = payload
        for q in list(self._listeners):
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        if q in self._listeners:
            self._listeners.remove(q)

    def state_payload(self) -> dict:
        return dict(
            live=self.live,
            busy=self._busy,
            status=self._last_status,
            active_case=self.active_case,
            cases=self._gallery_summary(),
            config=dict(
                backbone=self.cfg.backbone,
                vlm_backend=self.cfg.vlm_backend,
                vlm_model=self.cfg.vlm_model,
                seed=self.cfg.seed,
            ),
            tree=self.session.tree,
        )

    def load_demo(self) -> dict:
        create_builtin_demo_tree(self.session_dir)
        self.session.tree = json.loads((self.session_dir / "tree.json").read_text())
        self.broadcast({"event": "tree_updated", "message": "Loaded interactive demo tree"})
        return self.state_payload()

    def run_job(self, label: str, fn, *, background: bool = False):
        with self._job_lock:
            self._require_idle()
            self._busy = True

        def _worker():
            terminal = {"event": "job_error", "message": "Generation interrupted."}
            try:
                self.broadcast({"event": "job_start", "message": label})
                result = fn(self.broadcast)
                terminal = {"event": "job_done", "message": "Complete", "tree": self.session.tree}
                return result
            except Exception as e:
                terminal = {"event": "job_error", "message": str(e)}
                if not background:
                    raise
            finally:
                with self._job_lock:
                    self._busy = False
                    self.broadcast(terminal)

        if background:
            threading.Thread(target=_worker, daemon=True).start()
            return None
        return _worker()


def _make_handler(studio: StudioServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict, status: int = HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(
            self,
            path: Path,
            content_type: str | None = None,
            download_name: str | None = None,
            width: int | None = None,
            cache_control: str = "no-cache",
            allow_webp: bool = False,
        ):
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            st = path.stat()
            fmt = "webp" if (width and allow_webp) else ("jpeg" if width else "raw")
            etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{width or 0}-{fmt}"'
            if not download_name and self.headers.get("If-None-Match") == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_control)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if width and path.suffix.lower() in _IMAGE_EXTS:
                try:
                    data, content_type = image_variant(path, width, fmt=fmt)
                except Exception:
                    data = path.read_bytes()
            else:
                data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("ETag", etag)
            if width:
                self.send_header("Vary", "Accept")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(data)

        def _media_width(self, query: str, path: Path) -> tuple[int | None, str]:
            qs = parse_qs(query)
            cc = "no-cache" if "t" in qs else "public, max-age=86400"
            try:
                return int(qs["w"][0]), cc
            except (KeyError, IndexError, ValueError):
                return None, cc

        def _accepts_webp(self) -> bool:
            return "image/webp" in (self.headers.get("Accept") or "").lower()

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            p = parsed.path

            if p in ("/", "/index.html"):
                return self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            if p in ("/styles.css", "/app.js"):
                return self._send_file(STATIC_DIR / p.lstrip("/"))
            if p == "/api/state":
                return self._send_json(studio.state_payload())
            if p == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = studio.subscribe()
                try:
                    self.wfile.write(f"data: {json.dumps(studio._last_status)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=20.0)
                            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    studio.unsubscribe(q)
                    self.close_connection = True
                return
            if p == "/api/export-html":
                is_gallery = bool(studio.case_dirs) and not studio.live
                export_src = studio.root_dir if is_gallery else studio.session_dir
                if not is_gallery and not (export_src / "tree.json").exists():
                    return self._send_json({"error": "No tree to export yet."}, status=400)
                with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tf:
                    out_p = Path(tf.name)
                try:
                    export_standalone_html(export_src, out_p)
                    return self._send_file(out_p, "text/html; charset=utf-8", download_name="code_as_pixels_tree.html")
                finally:
                    out_p.unlink(missing_ok=True)
            if p.startswith("/media-case/"):
                rest = p[len("/media-case/") :].lstrip("/")
                parts = rest.split("/", 1)
                cdir = studio.case_dirs.get(unquote(parts[0]))
                if len(parts) != 2 or cdir is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                target = (cdir / unquote(parts[1])).resolve()
                if not target.is_relative_to(cdir.resolve()):
                    return self.send_error(HTTPStatus.FORBIDDEN)
                w, cc = self._media_width(parsed.query, target)
                return self._send_file(target, width=w, cache_control=cc, allow_webp=self._accepts_webp())
            if p.startswith("/media/"):
                rel = p[len("/media/") :].lstrip("/")
                target = (studio.session_dir / rel).resolve()
                if not target.is_relative_to(studio.session_dir.resolve()):
                    return self.send_error(HTTPStatus.FORBIDDEN)
                w, cc = self._media_width(parsed.query, target)
                return self._send_file(target, width=w, cache_control=cc, allow_webp=self._accepts_webp())

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            p = parsed.path
            try:
                body = self._read_json()
            except Exception as e:
                return self._send_json({"error": f"Invalid JSON: {e}"}, status=400)

            if p == "/api/demo" and not studio.live:
                return self._send_json(studio.load_demo())

            if p == "/api/switch-case":
                cid = str(body.get("case_id", ""))
                try:
                    return self._send_json(studio.switch_case(cid))
                except Exception as e:
                    return self._send_json({"error": str(e)}, status=400)

            if p == "/api/select":
                bid = body.get("branch_id")
                if bid in studio.session.tree.get("branches", {}):
                    studio.session.tree["selected_branch"] = bid
                    studio.session.save()
                return self._send_json(studio.state_payload())

            if not studio.live:
                return self._send_json(
                    {"error": "Studio is running in Offline Explorer mode. Restart with `--live` on a GPU machine to run generation."},
                    status=400,
                )

            try:
                if p == "/api/new-session":
                    return self._send_json(studio.new_session(str(body.get("task", "t2i"))))

                if p == "/api/set-backbone":
                    bb_kind = str(body.get("backbone", "")).strip().lower()
                    return self._send_json(studio.set_next_backbone(bb_kind))

                if p == "/api/generate-base":
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        return self._send_json({"error": "Prompt cannot be empty."}, status=400)
                    seed = int(body.get("seed", studio.cfg.seed))
                    bb_req = str(body.get("backbone") or studio.cfg.backbone).strip().lower()

                    def generate(progress):
                        studio.start_live_tree(bb_req, "t2i")
                        return studio.session.generate_base(prompt, seed=seed, progress=progress)

                    studio.run_job(
                        "Generating base diffusion trajectory...",
                        generate,
                        background=True,
                    )
                    return self._send_json({"ok": True})

                if p == "/api/ti2i-init":
                    img_b64 = str(body.get("image_b64", "")).strip()
                    instruction = str(body.get("instruction", "")).strip()
                    if not img_b64:
                        return self._send_json({"error": "Please upload a source image first."}, status=400)
                    if not instruction:
                        return self._send_json({"error": "Edit instruction cannot be empty."}, status=400)
                    if "," in img_b64 and img_b64.startswith("data:"):
                        img_b64 = img_b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(img_b64)
                    src_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    bb_req = str(body.get("backbone") or studio.cfg.backbone).strip().lower()
                    seed = int(body.get("seed", studio.cfg.seed))
                    profile = str(body.get("profile", "v2"))
                    auto_run = bool(body.get("auto_run", False))
                    rounds = int(body.get("rounds", 3)) if auto_run else 0

                    def load_image(progress):
                        studio.start_live_tree(bb_req, "ti2i")
                        root = studio.session.init_ti2i_source(src_img, instruction, profile=profile, seed=seed, progress=progress)
                        if auto_run:
                            studio.session.ti2i_ai_takeover(parent_branch=root["id"], rounds=rounds, profile=profile, progress=progress)

                    studio.run_job("Loading source image...", load_image, background=auto_run)
                    return self._send_json(studio.state_payload())

                if p == "/api/ti2i-ai-takeover":
                    branch_id = body.get("branch_id") or None
                    rounds = int(body.get("rounds", 3))
                    profile = str(body.get("profile", studio.session.tree.get("profile", "v2")))
                    studio.run_job(
                        f"AI closed-loop TI2I ({rounds} rounds)...",
                        lambda cb: studio.session.ti2i_ai_takeover(parent_branch=branch_id, rounds=rounds, profile=profile, progress=cb),
                        background=True,
                    )
                    return self._send_json({"ok": True})

                if p == "/api/ti2i-human-draft":
                    parent_branch = str(body.get("parent_branch") or studio.session.tree.get("selected_branch") or "b0")
                    instruction = str(body.get("instruction", "")).strip()
                    if not instruction:
                        return self._send_json({"error": "Please enter a steering instruction."}, status=400)
                    profile = str(body.get("profile", studio.session.tree.get("profile", "v2")))
                    draft = studio.run_job(
                        "Planning image editing draft...",
                        lambda cb: studio.session.ti2i_human_draft(parent_branch, instruction, profile=profile, progress=cb),
                    )
                    return self._send_json({"draft": draft, "tree": studio.session.tree})

                if p == "/api/ti2i-human-fork":
                    parent_branch = str(body.get("parent_branch") or studio.session.tree.get("selected_branch") or "b0")
                    instruction = str(body.get("instruction", "")).strip()
                    if not instruction and not body.get("code") and not body.get("draft_id"):
                        return self._send_json({"error": "Please enter a steering instruction or code."}, status=400)
                    profile = str(body.get("profile", studio.session.tree.get("profile", "v2")))
                    studio.run_job(
                        f"Forking TI2I branch from {parent_branch}...",
                        lambda cb: studio.session.ti2i_human_fork(
                            parent_branch=parent_branch,
                            instruction=instruction or studio.session.tree.get("prompt", ""),
                            draft_id=body.get("draft_id"),
                            code_override=body.get("code"),
                            mode=body.get("mode") or None,
                            start_step=body.get("start_step"),
                            lam=body.get("lam"),
                            tar_cfg=body.get("tar_cfg"),
                            beta=body.get("beta"),
                            region_mode=body.get("region_mode") or None,
                            tar_prompt=body.get("tar_prompt") or None,
                            src_prompt=body.get("src_prompt") or None,
                            profile=profile,
                            progress=cb,
                        ),
                        background=True,
                    )
                    return self._send_json({"ok": True})

                if p == "/api/ai-takeover":
                    branch_id = body.get("branch_id") or None
                    strategy = body.get("strategy", "filmstrip")
                    rounds = int(body.get("rounds", 2))
                    studio.run_job(
                        f"AI taking over ({strategy})...",
                        lambda cb: studio.session.ai_takeover(branch_id=branch_id, strategy=strategy, rounds=rounds, progress=cb),
                        background=True,
                    )
                    return self._send_json({"ok": True})

                if p == "/api/human-draft":
                    parent_branch = str(body["parent_branch"])
                    edit_step = int(body["edit_step"])
                    instruction = str(body.get("instruction", "")).strip()
                    if not instruction:
                        return self._send_json({"error": "Please enter an instruction."}, status=400)
                    draft = studio.run_job(
                        "Planning text-to-image draft...",
                        lambda cb: studio.session.human_draft(parent_branch, edit_step, instruction, progress=cb),
                    )
                    return self._send_json({"draft": draft, "tree": studio.session.tree})

                if p == "/api/human-rerun-code":
                    draft_id = str(body["draft_id"])
                    code = str(body["code"])
                    draft = studio.run_job(
                        "Re-running draft code...",
                        lambda _progress: studio.session.human_rerun_code(draft_id, code),
                    )
                    return self._send_json({"draft": draft, "tree": studio.session.tree})

                if p == "/api/human-fork":
                    parent_branch = str(body["parent_branch"])
                    edit_step = int(body["edit_step"])
                    instruction = str(body.get("instruction", "")).strip()
                    studio.run_job(
                        f"Forking branch at step {edit_step}...",
                        lambda cb: studio.session.human_fork_denoise(
                            parent_branch=parent_branch,
                            edit_step=edit_step,
                            instruction=instruction,
                            draft_id=body.get("draft_id"),
                            code_override=body.get("code"),
                            reentry_step=body.get("reentry_step"),
                            eps_mode=body.get("eps_mode"),
                            sde_steps=body.get("sde_steps"),
                            eta=body.get("eta"),
                            sde_region=body.get("sde_region"),
                            progress=cb,
                        ),
                        background=True,
                    )
                    return self._send_json({"ok": True})

                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

    return Handler


def serve_studio(
    session_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 7860,
    live: bool = False,
    cfg: T2IConfig | None = None,
    demo: bool = False,
) -> None:
    """Start the Code as Pixels Trajectory Studio web server."""
    sdir = Path(session_dir)
    has_subcases = sdir.is_dir() and any(
        d.is_dir() and ((d / "tree.json").exists() or (d / "trace.json").exists()) for d in sdir.iterdir()
    )
    if demo or (not live and not has_subcases and not (sdir / "tree.json").exists() and not (sdir / "trace.json").exists()):
        create_builtin_demo_tree(sdir / "demo_t2i_apples")
        create_builtin_ti2i_demo_tree(sdir / "demo_ti2i_watercolor_mug")

    studio = StudioServer(sdir, live=live, cfg=cfg)
    studio.warm_media_cache()
    httpd = ThreadingHTTPServer((host, int(port)), _make_handler(studio))
    mode_label = f"LIVE GPU ({studio.cfg.backbone})" if live else "OFFLINE EXPLORER"
    print(f"\n  Code as Pixels — Trajectory Studio [{mode_label}]", flush=True)
    print(f"  Session: {sdir.resolve()}", flush=True)
    print(f"  Open:    http://{host}:{port}\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Trajectory Studio.", flush=True)
    finally:
        httpd.server_close()
