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
    ns4 = ap.parse_args(["ti2i", "--image", "a.png", "--instruction", "make sky blue", "--backbone", "h3", "--profile", "v1", "--out", "/tmp/o"])
    assert ns4.command == "ti2i" and ns4.backbone == "h3" and ns4.profile == "v1" and ns4.best_of_k == 1
    ns4_bok = ap.parse_args(["ti2i", "--image", "a.png", "--instruction", "make sky blue", "--backbone", "h3", "--best-of-k", "3", "--out", "/tmp/o"])
    assert ns4_bok.best_of_k == 3
    ns4_anth = ap.parse_args(["ti2i", "--image", "a.png", "--instruction", "make sky blue", "--backbone", "h3", "--vlm-backend", "anthropic", "--vlm-model", "claude-fable-5-2", "--out", "/tmp/o"])
    assert ns4_anth.vlm_backend == "anthropic" and ns4_anth.vlm_model == "claude-fable-5-2"
    ns5 = ap.parse_args(["download-models", "h3"])
    assert ns5.command == "download-models" and ns5.models == ["h3"]


def test_minimax_h3_backbone_schema_prompts_and_e2e_loop(monkeypatch):
    """End-to-end audit of MiniMax-H3-Image CAP support (schemas, clamping, 16x masks, all 4 H3 modes)."""
    import threading
    from code_as_pixels.backbones import MiniMaxH3ImageBackbone
    from code_as_pixels.ti2i import runner as ti2i_runner
    from code_as_pixels.ti2i.prompts import active_plan_schema, active_review_schema

    # 1. Repo & profile registration
    assert resolve_model_source("h3") == "MiniMaxAI/MiniMax-H3-Image"
    assert resolve_model_source("h3", "/local/h3") == "/local/h3"
    assert len(MiniMaxH3ImageBackbone.SAMPLE_SIGMAS) == 7
    assert MiniMaxH3ImageBackbone.SAMPLE_SIGMAS[0] == 1.0 and MiniMaxH3ImageBackbone.SAMPLE_SIGMAS[-1] == 0.0

    # 2. Schemas omit flowedit_fresh on H3 while keeping it on other backbones
    for prof in ("v1", "v2"):
        ps = active_plan_schema("h3", prof)
        rs = active_review_schema("h3", prof)
        assert ps["properties"]["mode"]["enum"] == ["unified_lambda", "code_only"]
        assert rs["properties"]["mode"]["enum"] == ["unified_lambda", "code_only"]
    assert "flowedit_fresh" in active_plan_schema("qwen", "v2")["properties"]["mode"]["enum"]

    # 3. Clamping enforces H3 PDD invariants (lam=0, tar_cfg=1, beta<=1, no flowedit_fresh, no preserve_box)
    cl_h3 = clamp_ti2i_config(
        {
            "mode": "flowedit_fresh",
            "start_step": 99,
            "lam": 0.7,
            "tar_cfg": 5.5,
            "beta": 1.4,
            "region_mode": "global",
            "preserve_box": [0.1, 0.1, 0.5, 0.5],
        },
        backbone="h3",
        profile="v2",
    )
    assert cl_h3["mode"] == "unified_lambda"
    assert cl_h3["start_step"] == 5
    assert cl_h3["lam"] == 0.0
    assert cl_h3["tar_cfg"] == 1.0
    assert cl_h3["beta"] == 1.0
    assert cl_h3["preserve_box"] == []

    # 4. Prompts contain H3 Context-IR & diagnostic instructions
    p_v1 = build_plan_prompt("replace sky", (512, 512), "def edit_image(img): return img", 0.0, backbone="h3", profile="v1")
    p_v2 = build_plan_prompt("replace sky", (512, 512), "def edit_image(img): return img", 0.0, backbone="h3", profile="v2")
    assert "<Picture 1>" in p_v1 and "<Picture 2>" in p_v1 and "Context-IR" in p_v1
    assert "V2 PROFILE EXTENSIONS" not in p_v1 and "V2 PROFILE EXTENSIONS" in p_v2
    r_h3 = build_review_prompt("replace sky", "a photo", 1, 3, (512, 512), 0.25, cl_h3, "def edit_image(img): return img", [], backbone="h3", profile="v1")
    assert "H3-SPECIFIC DIAGNOSIS" in r_h3 and "tar_cfg = 1.0" in r_h3

    # 5. 16x spatial-ratio mask shapes across all 5 region modes
    im = _synthetic_image(128, 96)
    arr2 = np.array(im)
    arr2[20:50, 20:60] = [255, 255, 0]
    draft_im = Image.fromarray(arr2, "RGB")
    for rm in ("global", "draft_mask", "head_soft_mask", "person_soft_mask", "bg_only_keep_person"):
        rs = resolve_region_state(
            im,
            draft_im,
            {"region_mode": rm, "mask_box": [0.2, 0.2, 0.8, 0.8], "preserve_box": []},
            256,
            320,
            torch.device("cpu"),
            spatial_ratio=16,
        )
        assert tuple(rs["m_lat"].shape) == (1, 1, 16, 20), f"Bad m_lat shape for {rm}: {rs['m_lat'].shape}"

    # 6. Full 3-round mocked end-to-end _run_single_case covering Native H3, Dual-Ref, Masked SDEdit, and CHAIN code_only
    class _FakeH3Backbone:
        kind = "h3"
        spatial_ratio = 16
        latent_channels = 24
        device = torch.device("cpu")
        pipe = None
        cfg = 1.0

        def __init__(self):
            self.h = 256
            self.w = 256
            self.lat_hw = (16, 16)
            self.edit_cond_calls: list[dict] = []
            self.vel_calls: list[float] = []

        def set_size(self, height: int, width: int) -> None:
            assert height % 32 == 0 and width % 32 == 0, (height, width)
            self.h, self.w = height, width
            self.lat_hw = (height // 16, width // 16)

        def sigmas(self, T: int = 6) -> list[float]:
            return list(MiniMaxH3ImageBackbone.SAMPLE_SIGMAS)

        def init_noise(self, seed: int) -> torch.Tensor:
            g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
            return torch.randn((1, 24, *self.lat_hw), generator=g, dtype=torch.float32)

        def encode(self, rgb: np.ndarray) -> torch.Tensor:
            assert rgb.shape[:2] == (self.h, self.w)
            return torch.zeros((1, 24, *self.lat_hw), dtype=torch.float32)

        def decode(self, lat: torch.Tensor) -> np.ndarray:
            assert tuple(lat.shape) == (1, 24, *self.lat_hw)
            return np.full((self.h, self.w, 3), 120, dtype=np.uint8)

        def encode_text(self, prompt: str) -> dict:
            raise AssertionError("H3 TI2I loop must NOT call encode_text for cond_src or style_ref")

        def encode_edit_cond(self, prompt: str, ref_images: list, seed: int = 1234) -> dict:
            self.edit_cond_calls.append({"prompt": prompt, "n_refs": len(ref_images), "seed": seed})
            return {"tag": "h3_cond", "n_refs": len(ref_images)}

        def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
            assert cond is not None and cond.get("tag") == "h3_cond"
            assert tuple(x.shape) == (1, 24, *self.lat_hw)
            self.vel_calls.append(round(float(sigma), 4))
            return torch.zeros_like(x)

    # Use smaller 256x256 H3 canvas in unit test so PIL/CV runs in milliseconds while still asserting mult=32
    monkeypatch.setattr(ti2i_runner, "gen_size", lambda w, h, mult=16, area=1024 * 1024: (256, 256) if mult == 32 else (128, 128))

    vlm_responses = [
        # Round-0 Plan: Native Context-IR H3 (s=0, b=0.0, global)
        {
            "plan_note": "Native H3 pass first",
            "region_mode": "global",
            "mask_box": [],
            "preserve_box": [0.2, 0.2, 0.6, 0.6],  # should be clamped to [] on H3!
            "mode": "unified_lambda",
            "start_step": 0,
            "lam": 0.5,  # should be clamped to 0.0!
            "tar_cfg": 4.0,  # should be clamped to 1.0!
            "beta": 0.0,
            "src_prompt": "synthetic gradient image",
            "tar_prompt": "Edit <Picture 1> to add a green square.",
            "use_style_ref_color": True,  # must be ignored on H3!
            "style_ref_prompt": "oil painting",
            "upgrade_initial_code": False,
            "code_plan": "",
            "new_code": "",
        },
        # Review R1 -> REVISE_CODE_AND_RERUN with Dual-Reference (s=0, b=1.0, draft_mask)
        {
            "diagnosis": "Use code blueprint for exact square placement",
            "verdict": "partial",
            "action": "REVISE_CODE_AND_RERUN",
            "reason": "Need exact box layout",
            "region_mode": "draft_mask",
            "mask_box": [],
            "preserve_box": [],
            "mode": "unified_lambda",
            "start_step": 0,
            "lam": 0.0,
            "tar_cfg": 1.0,
            "beta": 1.0,
            "tar_prompt": "Use <Picture 2> layout on <Picture 1>.",
            "code_plan": "Draw green square",
            "new_code": "import numpy as np\nfrom PIL import Image\ndef edit_image(img):\n    a = np.array(img)\n    a[20:60, 20:60] = [0, 220, 0]\n    return Image.fromarray(a)\n",
        },
        # Review R2 -> TUNE_SAMPLER with Masked SDEdit (s=3, b=0.9, draft_mask)
        {
            "diagnosis": "Harmonize draft in place with 3-step SDEdit",
            "verdict": "partial",
            "action": "TUNE_SAMPLER",
            "reason": "Refine edges",
            "region_mode": "draft_mask",
            "mask_box": [],
            "preserve_box": [],
            "mode": "unified_lambda",
            "start_step": 3,
            "lam": 0.0,
            "tar_cfg": 1.0,
            "beta": 0.9,
            "tar_prompt": "Harmonize the green square in <Picture 1>.",
            "code_plan": "",
            "new_code": "",
        },
        # Final selection across R1, R2, R3
        {"reason": "R2 dual-ref looks best", "best_round": 2, "verdict": "pass"},
    ]
    call_idx = {"i": 0}

    def _fake_call_vlm(*args, **kwargs):
        resp = vlm_responses[call_idx["i"]]
        call_idx["i"] += 1
        return resp

    monkeypatch.setattr(ti2i_runner, "call_vlm", _fake_call_vlm)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "input.png"
        _synthetic_image(128, 128).save(src_p)
        fake_bb = _FakeH3Backbone()
        cfg = TI2IConfig(backbone="h3", profile="v2", max_rounds=3, vlm_backend="codex", save_contact_sheet=True)
        rec = {
            "case": "test/h3_case",
            "task": "test",
            "cid": "h3_case",
            "instruction": "Add a green square",
            "source_path": str(src_p),
            "source_paths": [str(src_p)],
            "code": "",
        }
        trace = ti2i_runner._run_single_case(cfg, fake_bb, rec, td_p / "run1", threading.Lock())
        assert trace["backbone"] == "h3" and trace["steps"] == 6
        assert trace["total_rounds"] == 3 and trace["selected_round"] == 2
        assert [c["n_refs"] for c in fake_bb.edit_cond_calls] == [1, 2, 1]
        assert [r["nfe"] for r in trace["rounds"]] == [6, 6, 3]
        assert len(fake_bb.vel_calls) == 15
        assert (td_p / "run1" / "final.png").exists() and (td_p / "run1" / "contact_sheet.png").exists()

        # Also verify CHAIN_CODE_ON_OUTPUT + code_only (nfe=0 lossless polish)
        chain_resps = [
            vlm_responses[0],
            {
                "diagnosis": "Restore untouched border from ORIG_IMG",
                "verdict": "partial",
                "action": "CHAIN_CODE_ON_OUTPUT",
                "reason": "Surgical polish",
                "region_mode": "global",
                "mask_box": [],
                "preserve_box": [],
                "mode": "code_only",
                "start_step": 0,
                "lam": 0.0,
                "tar_cfg": 1.0,
                "beta": 0.0,
                "tar_prompt": "",
                "code_plan": "Copy top border from ORIG_IMG",
                "new_code": "import numpy as np\nfrom PIL import Image\ndef edit_image(img):\n    a = np.array(img)\n    o = np.array(ORIG_IMG)\n    a[:10, :] = o[:10, :]\n    return Image.fromarray(a)\n",
            },
            {"reason": "R2 polished", "best_round": 2, "verdict": "pass"},
        ]
        call_idx["i"] = 0
        vlm_responses[:] = chain_resps
        fake_bb2 = _FakeH3Backbone()
        cfg2 = TI2IConfig(backbone="h3", profile="v1", max_rounds=2, vlm_backend="codex", save_contact_sheet=False)
        trace2 = ti2i_runner._run_single_case(cfg2, fake_bb2, rec, td_p / "run2", threading.Lock())
        assert trace2["total_rounds"] == 2 and [r["nfe"] for r in trace2["rounds"]] == [6, 0]
        assert trace2["rounds"][1]["action_taken"] == "CHAIN_CODE_ON_OUTPUT"


def test_v3_harness_policy_h3_guardrail_and_best_of_k(monkeypatch):
    """Verify v3 harness rules, H3 dual_ref[global] runtime guardrail, and multi-seed Best-of-K tournament."""
    import threading
    from code_as_pixels.backbones import MiniMaxH3ImageBackbone
    from code_as_pixels.ti2i import runner as ti2i_runner
    from code_as_pixels.ti2i.prompts import build_seed_select_prompt, seed_select_schema

    # 1. Default best_of_k == 1, dynamic schema & prompts
    assert TI2IConfig().best_of_k == 1
    sch4 = seed_select_schema(4)
    assert sch4["properties"]["best_round"]["enum"] == [1, 2, 3, 4]
    sp = build_seed_select_prompt("vivid colorization", 3)
    assert "Candidate 3" in sp and "Visual Quality & Richness" in sp

    # 2. All verified v5 H3 + v3 T2I harness rules and 3-pillar final selector present
    from code_as_pixels.ti2i.prompts import build_final_select_prompt

    p_h3 = build_plan_prompt("colorize line art", (512, 512), "def edit_image(img): return img", 0.0, backbone="h3", profile="v2")
    assert "NEVER pair Dual-Reference" in p_h3 and "H3 v5 HARNESS RULES" in p_h3
    assert "Global Latent SDEdit (`start_step = 3`" in p_h3 and "Data charts" in p_h3
    assert "Mandatory Full Environmental Relighting" in p_h3 and "NEVER paste original pixels back" in p_h3
    cl_h3_r = clamp_ti2i_config({"mode": "unified_lambda", "region_mode": "global"}, backbone="h3", profile="v2")
    r1_h3 = build_review_prompt("zoom in", "a photo", 1, 3, (512, 512), 1.0, cl_h3_r, "def edit_image(img): return img", [], backbone="h3", profile="v2")
    assert "ROUND-1 QUALITY BAR" in r1_h3 and "Instruction Completeness & Boldness" in r1_h3
    p_qw = build_plan_prompt("colorize line art", (512, 512), "def edit_image(img): return img", 0.0, backbone="qwen", profile="v2")
    assert "NEVER rely on pure 0-diffusion `code_only`" in p_qw and "MAXIMIZE VISUAL CRAFT" in p_qw
    cl_q = clamp_ti2i_config({"mode": "unified_lambda", "region_mode": "global"}, backbone="qwen", profile="v2")
    r1_q = build_review_prompt("colorize line art", "a sketch", 1, 3, (512, 512), 1.0, cl_q, "def edit_image(img): return img", [], backbone="qwen", profile="v2")
    assert "ROUND-1 QUALITY BAR" in r1_q
    fs_prompt = build_final_select_prompt("relight portrait", "global", [{"round": 1}, {"round": 2}])
    assert "evaluate all 3 pillars rigorously" in fs_prompt
    assert "Instruction Following" in fs_prompt and "Visual Quality & Natural Aesthetic Craft" in fs_prompt and "Visual Consistency" in fs_prompt

    # 3. Mocked end-to-end H3 run testing:
    #    (a) dual_ref[global] runtime guardrail -> beta=0.0 when draft is identity (frac=0)
    #    (b) best_of_k=3 runs 3 seeds reusing single encode_edit_cond, invokes low-reasoning selector, cleans up cand_*.png
    class _FakeH3BestOfK:
        kind = "h3"
        spatial_ratio = 16
        latent_channels = 24
        device = torch.device("cpu")
        pipe = None
        cfg = 1.0

        def __init__(self):
            self.h = 256
            self.w = 256
            self.lat_hw = (16, 16)
            self.edit_cond_calls: list[dict] = []
            self.decode_idx = 0

        def set_size(self, height: int, width: int) -> None:
            self.h, self.w = height, width
            self.lat_hw = (height // 16, width // 16)

        def sigmas(self, T: int = 6) -> list[float]:
            return list(MiniMaxH3ImageBackbone.SAMPLE_SIGMAS)

        def init_noise(self, seed: int) -> torch.Tensor:
            g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
            return torch.randn((1, 24, *self.lat_hw), generator=g, dtype=torch.float32)

        def encode(self, rgb: np.ndarray) -> torch.Tensor:
            return torch.zeros((1, 24, *self.lat_hw), dtype=torch.float32)

        def decode(self, lat: torch.Tensor) -> np.ndarray:
            self.decode_idx += 1
            val = 40 * self.decode_idx  # cand 1 -> 40, cand 2 -> 80, cand 3 -> 120
            return np.full((self.h, self.w, 3), val, dtype=np.uint8)

        def encode_edit_cond(self, prompt: str, ref_images: list, seed: int = 1234) -> dict:
            self.edit_cond_calls.append({"n_refs": len(ref_images), "seed": seed})
            return {"tag": "h3_cond"}

        def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
            return torch.zeros_like(x)

    monkeypatch.setattr(ti2i_runner, "gen_size", lambda w, h, mult=16, area=1024 * 1024: (256, 256))

    vlm_calls: list[dict] = []
    responses = [
        # Plan tries forbidden dual_ref[global] (s=0, beta=0.9, region_mode=global) on identity draft -> guardrail must drop beta to 0.0!
        {
            "plan_note": "Test guardrail + best_of_k",
            "region_mode": "global",
            "mask_box": [],
            "preserve_box": [],
            "mode": "unified_lambda",
            "start_step": 0,
            "lam": 0.0,
            "tar_cfg": 1.0,
            "beta": 0.9,
            "src_prompt": "source",
            "tar_prompt": "Rich vivid colorized illustration of <Picture 1>.",
            "use_style_ref_color": False,
            "style_ref_prompt": "",
            "upgrade_initial_code": False,
            "code_plan": "",
            "new_code": "",
        },
        # Best-of-3 selector picks candidate 2 (pixel value 80)
        {"reason": "Candidate 2 has best contrast", "best_round": 2, "verdict": "pass"},
    ]

    def _fake_call_vlm(prompt, images, schema, **kwargs):
        vlm_calls.append({"schema_name": kwargs.get("schema_name"), "reasoning": kwargs.get("reasoning"), "n_images": len(images)})
        return responses[len(vlm_calls) - 1]

    monkeypatch.setattr(ti2i_runner, "call_vlm", _fake_call_vlm)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "src.png"
        _synthetic_image(128, 128).save(src_p)
        bb = _FakeH3BestOfK()
        cfg = TI2IConfig(backbone="h3", profile="v2", max_rounds=1, best_of_k=3, vlm_backend="codex", save_contact_sheet=False)
        rec = {
            "case": "test/bok3",
            "task": "test",
            "cid": "bok3",
            "instruction": "Colorize richly",
            "source_path": str(src_p),
            "source_paths": [str(src_p)],
            "code": "",
        }
        trace = ti2i_runner._run_single_case(cfg, bb, rec, td_p / "run_bok", threading.Lock())
        assert trace["best_of_k"] == 3
        # Guardrail forced beta=0.0 -> single ref image (n_refs=1) and single encode_edit_cond call shared by all 3 seeds!
        assert len(bb.edit_cond_calls) == 1 and bb.edit_cond_calls[0]["n_refs"] == 1
        assert trace["rounds"][0]["config"]["beta"] == 0.0
        assert trace["rounds"][0]["nfe"] == 18  # 3 seeds * 6 PDD steps
        assert trace["rounds"][0]["best_of_k"] == 3 and trace["rounds"][0]["selected_seed_index"] == 2
        # Selector called with low reasoning + 4 images (source + 3 candidates)
        assert vlm_calls[1] == {"schema_name": "ti2i_seed_select", "reasoning": "low", "n_images": 4}
        # Winning candidate 2 (RGB=80) saved as final.png and temp cand_*.png cleaned up
        final_arr = np.array(Image.open(td_p / "run_bok" / "final.png"))
        assert int(final_arr[0, 0, 0]) == 80
        assert not list((td_p / "run_bok" / "round1").glob("cand_*.png"))


def test_anthropic_vlm_backend_mocked(monkeypatch):
    """Verify Anthropic Messages API structured-output backend, image encoding, effort mapping, and budget charging."""
    import json
    import urllib.request
    from code_as_pixels.vlm import Budget, call_vlm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    captured: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "id": "msg_test_123",
                "model": "claude-fable-5-2",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1200, "output_tokens": 300},
                "content": [{"type": "text", "text": json.dumps({"winner": 1, "note": "ok"})}],
            }).encode("utf-8")

    def _fake_urlopen(req, timeout=240):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        im_p = td_p / "im.png"
        _synthetic_image(64, 64).save(im_p)
        budget = Budget(str(td_p / "cost.json"), limit_usd=10.0)
        schema = {
            "type": "object",
            "properties": {"winner": {"type": "integer"}, "note": {"type": "string"}},
            "required": ["winner", "note"],
            "additionalProperties": False,
        }
        out = call_vlm(
            "pick winner",
            [im_p],
            schema,
            backend="anthropic",
            model="claude-fable-5-2",
            reasoning="xhigh",
            budget=budget,
            stream_log_path=td_p / "anth_log",
        )
        assert out == {"winner": 1, "note": "ok"}
        assert captured["url"].endswith("/v1/messages")
        assert captured["payload"]["output_config"]["effort"] == "max"
        assert captured["payload"]["thinking"] == {"type": "adaptive"}
        assert captured["payload"]["messages"][0]["content"][0]["type"] == "image"
        assert budget.state["calls"] == 1 and budget.state["input_tokens"] == 1200 and budget.state["output_tokens"] == 300
        assert (td_p / "anth_log.jsonl").exists()

