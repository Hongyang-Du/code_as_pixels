"""CPU-only unit tests for Code as Pixels core modules (sandbox, masks, NPR filters, T2I/TI2I helpers, CLI)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from code_as_pixels.backbones.flow import DEFAULT_MODEL_REPOS, downsample_mask, resolve_model_source
from code_as_pixels.cli import build_parser
from code_as_pixels.sandbox import (
    adaptive_edit_region,
    build_bg_only_mask_and_plate,
    change_mask,
    check_code_safety,
    cholesky_color_transfer,
    gen_size,
    grabcut_soft_mask,
    paste_edit_fullres,
    run_pixel_code,
    soft_ellipse_mask,
    style_filters as sf,
)
from code_as_pixels.t2i.engine import T2IConfig, clamp_common_controls, film_steps_for, scaled_steps
from code_as_pixels.ti2i.prompts import (
    TI2IConfig,
    build_final_select_prompt,
    build_plan_prompt,
    build_review_prompt,
    clamp_ti2i_config,
)
from code_as_pixels.ti2i.renderer import composite_output, compute_edit_metrics, resolve_region_state
from code_as_pixels.utils.viz import build_contact_sheet
from code_as_pixels.vlm.budget import Budget, BudgetExceeded
from code_as_pixels.vlm.client import audit_codex_events


def _synthetic_image(w: int = 128, h: int = 128) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip((xx / max(1, w - 1)) * 220 + 20, 0, 255).astype(np.uint8)
    g = np.clip((yy / max(1, h - 1)) * 200 + 30, 0, 255).astype(np.uint8)
    b = np.full((h, w), 110, dtype=np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    # Central subject rectangle for GrabCut tests
    arr[32:96, 40:88] = [200, 60, 60]
    return Image.fromarray(arr, "RGB")


def test_ast_sandbox_safety():
    assert check_code_safety("import numpy as np\ndef edit_image(img): return img") == ""
    assert "banned import" in check_code_safety("import os\ndef edit_image(img): return img")
    assert "banned call" in check_code_safety("def edit_image(img):\n    open('/etc/passwd')\n    return img")
    assert "banned attribute" in check_code_safety("def edit_image(img):\n    return img.__class__.__subclasses__()")
    assert "banned import" in check_code_safety("import style_filters as sf", allow_extended=False)
    assert check_code_safety("import style_filters as sf", allow_extended=True) == ""


def test_run_pixel_code_standard_and_extended():
    im = _synthetic_image(96, 96)
    code = """
import numpy as np
from PIL import Image
def edit_image(img):
    arr = np.array(img)
    arr[10:30, 10:30] = [0, 255, 0]
    return Image.fromarray(arr)
"""
    out, err = run_pixel_code(code, im, allow_extended=False, timeout=20)
    assert err == "" and out is not None
    assert out.shape == (96, 96, 3)
    assert tuple(out[20, 20]) == (0, 255, 0)

    # Extended mode with preloaded `sf` and `ORIG_IMG`
    code_ext = """
def edit_image(img):
    styled = sf.pixel_art_crisp(img, grid_long_side=32, n_colors=12)
    assert ORIG_IMG.size == img.size
    return styled
"""
    out2, err2 = run_pixel_code(code_ext, im, orig_image=im, allow_extended=True, timeout=30)
    assert err2 == "" and out2 is not None and out2.shape == (96, 96, 3)


def test_region_masks_and_semantic_masks():
    im = _synthetic_image(160, 120)
    H, W = gen_size(160, 120, mult=16, area=256 * 256)
    assert H % 16 == 0 and W % 16 == 0

    arr = np.array(im)
    arr2 = arr.copy()
    arr2[20:40, 20:40] = [255, 255, 255]
    m = change_mask(arr2, arr, dilate_px=4)
    assert m.shape == (120, 160) and m.sum() > 400

    ed_full, m_full = paste_edit_fullres(arr, arr, arr2, dilate_px=4)
    assert ed_full.shape == arr.shape and m_full.any()

    m_adapt = adaptive_edit_region(im, Image.fromarray(arr2), H, W)
    assert m_adapt.shape == (H, W) and m_adapt.any()

    lat_m = downsample_mask(m_adapt > 0, (H // 8, W // 8), dilate=0)
    assert tuple(lat_m.shape) == (1, 1, H // 8, W // 8)

    ell = soft_ellipse_mask((160, 120), [0.25, 0.25, 0.75, 0.75])
    assert ell.shape == (120, 160) and 0.0 <= ell.min() and ell.max() <= 1.0 and ell[60, 80] > 0.9

    gc = grabcut_soft_mask(im, [0.25, 0.20, 0.75, 0.80])
    assert gc.shape == (120, 160) and gc.max() > 0.5

    bg_mask, plate, fg_alpha = build_bg_only_mask_and_plate(im, [0.25, 0.20, 0.75, 0.80])
    assert bg_mask.shape == (120, 160) and plate.size == (160, 120) and fg_alpha.shape == (120, 160)

    ref = Image.fromarray(np.full((64, 64, 3), [40, 180, 220], dtype=np.uint8), "RGB")
    matched = cholesky_color_transfer(im, ref, strength=0.6)
    assert matched.size == im.size


def test_style_filters_smoke():
    im = _synthetic_image(96, 96)
    for fn in (
        sf.kuwahara_oil,
        sf.watercolor_wet_edge,
        sf.sumi_ink_wash,
        sf.xdog_manga_screentone,
        sf.cel_anime_shade,
        sf.pointillist_dots,
        sf.pixel_art_crisp,
        sf.clay_stop_motion,
    ):
        out = fn(im)
        assert isinstance(out, Image.Image) and out.size == im.size
    warped = sf.tps_warp(im, [(48.0, 48.0)], [(52.0, 44.0)])
    assert warped.size == im.size


def test_t2i_and_ti2i_configs_and_prompts():
    assert film_steps_for(50) == [15, 25, 34, 42]
    assert len(scaled_steps(40, [15, 25, 34, 42])) == 4

    t2i_cfg = T2IConfig(backbone="flux")
    assert t2i_cfg.resolved_geometry() == (1024, 1024, 50, 3.5)
    cl = clamp_common_controls({"eps_mode": "invalid", "sde_steps": 99, "eta": 2.0, "sde_region": "mask"})
    assert cl["eps_mode"] == "fresh" and cl["sde_steps"] == 5 and cl["eta"] == 0.8

    ti2i_cfg = TI2IConfig(backbone="qwen", profile="v2")
    cl2 = clamp_ti2i_config({"mode": "unified_lambda", "start_step": 100, "tar_cfg": 99.0, "region_mode": "head_soft_mask", "mask_box": [0.8, 0.7, 0.2, 0.1]}, backbone="qwen", profile="v2")
    assert cl2["start_step"] == 36 and cl2["tar_cfg"] == 6.0 and cl2["mask_box"] == [0.2, 0.1, 0.8, 0.7]

    p_plan = build_plan_prompt("make it oil painting", (512, 512), "def edit_image(img): return img", 0.0, backbone="qwen", profile="v2")
    assert "sf.kuwahara_oil" in p_plan and "head_soft_mask" in p_plan
    p_rev = build_review_prompt("make it oil painting", "a photo", 1, 3, (512, 512), 1.0, cl2, "def edit_image(img): return img", [], backbone="qwen", profile="v2")
    assert "CHAIN_CODE_ON_OUTPUT" in p_rev
    p_sel = build_final_select_prompt("make it oil painting", "global", [{"round": 1}, {"round": 2}])
    assert "Round 2" in p_sel

    im = _synthetic_image(128, 128)
    rstate = resolve_region_state(im, im, cl2, 128, 128, torch.device("cpu"))
    assert rstate["is_local"] and tuple(rstate["m_lat"].shape) == (1, 1, 16, 16)
    comp = composite_output(im, im, "head_soft_mask", rstate["soft_px"])
    met = compute_edit_metrics(im, comp, rstate["soft_px"], True)
    assert met["full_psnr"] == 99.0 and met["outside_mask_psnr"] == 99.0


def test_budget_codex_audit_and_cli_parser():
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "budget.json"
        b = Budget(str(bp), limit_usd=1.0)
        b.reserve("gpt-6.2-sol", 1000, 1000)
        c = b.charge("gpt-6.2-sol", 1000, 1000)
        assert c > 0 and bp.exists()
        # Unknown model falls back cleanly to default price
        b.reserve("custom-vlm-model", 100, 100)
        b.release()
        try:
            b.reserve("gpt-6-astra", 1_000_000, 1_000_000)
            assert False, "Expected BudgetExceeded"
        except BudgetExceeded:
            pass

        # Contact sheet export
        im = _synthetic_image(64, 64)
        sheet = Path(td) / "sheet.png"
        build_contact_sheet([("Plain", im), ("Final", im)], "Test prompt", sheet, cell=64)
        assert sheet.exists()

    # Codex event audit
    clean_lines = [
        json.dumps({"type": "thread.started"}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message"}}),
        json.dumps({"type": "item.completed", "item": {"type": "error", "message": "Falling back from WebSockets to HTTPS transport"}}),
    ]
    assert audit_codex_events(clean_lines) == []
    bad_lines = [json.dumps({"type": "item.completed", "item": {"type": "command_execution"}})]
    assert len(audit_codex_events(bad_lines)) == 1

    # Backbone resolution & CLI parser (flux, qwen, longcat)
    assert resolve_model_source("flux") == DEFAULT_MODEL_REPOS["flux"]
    assert resolve_model_source("qwen", "/custom/qwen") == "/custom/qwen"
    assert resolve_model_source("longcat") == "meituan-longcat/LongCat-Image"

    t2i_lc = T2IConfig(backbone="longcat")
    assert t2i_lc.resolved_geometry() == (1024, 1024, 50, 4.5)

    # Guardrails with flowedit_fresh preserved on qwen & longcat
    q_fe = clamp_ti2i_config({"mode": "flowedit_fresh", "start_step": 30, "tar_cfg": 4.2}, backbone="qwen", profile="v2")
    assert q_fe["mode"] == "flowedit_fresh" and q_fe["start_step"] == 18
    lc_fe = clamp_ti2i_config({"mode": "flowedit_fresh", "start_step": 32, "tar_cfg": 4.5}, backbone="longcat", profile="v2")
    assert lc_fe["mode"] == "flowedit_fresh" and lc_fe["start_step"] == 23
    lc_ul = clamp_ti2i_config({"mode": "unified_lambda", "start_step": 30, "lam": 0.6, "beta": 0.0}, backbone="longcat", profile="v1")
    assert lc_ul["start_step"] == 21 and lc_ul["lam"] == 0.25
    assert "LongCat-Image" in build_plan_prompt("make it sunset", (512, 512), "def edit_image(img): return img", 0.0, backbone="longcat", profile="v1")

    ap = build_parser()
    ns = ap.parse_args(["t2i", "--prompt", "two red apples", "--backbone", "longcat", "--out", "/tmp/o"])
    assert ns.command == "t2i" and ns.backbone == "longcat" and ns.strategy == "filmstrip"
    ns2 = ap.parse_args(["ti2i", "--image", "a.png", "--instruction", "make sky blue", "--backbone", "longcat", "--out", "/tmp/o"])
    assert ns2.command == "ti2i" and ns2.backbone == "longcat" and ns2.profile == "v2"
    ns3 = ap.parse_args(["studio", "--live", "--backbone", "longcat"])
    assert ns3.command == "studio" and ns3.backbone == "longcat" and ns3.live is True
