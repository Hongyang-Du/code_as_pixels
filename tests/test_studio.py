"""CPU-only integration tests for T2I Trajectory Tree engine, AI Takeover, Human Forking, Studio HTTP API, and static HTML export."""

from __future__ import annotations

import json
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from code_as_pixels.studio.server import (
    StudioServer,
    _make_handler,
    create_builtin_demo_tree,
    create_builtin_ti2i_demo_tree,
)
from code_as_pixels.t2i.engine import T2IConfig
from code_as_pixels.t2i.tree import TrajectoryTreeSession, export_standalone_html, import_t2i_trace_to_tree
from code_as_pixels.utils.io import save_png_atomic, write_json_atomic


class _MockBackbone:
    """Fast deterministic CPU flow-matching mock backbone for end-to-end tree testing."""

    def __init__(self, height: int = 64, width: int = 64):
        self.kind = "flux"
        self.device = "cpu"
        self.h, self.w = height, width
        self.lat_hw = (height // 8, width // 8)
        self.cfg = 3.5
        self.pipe = type("P", (), {})()

    def set_size(self, height: int, width: int):
        self.h, self.w = height, width
        self.lat_hw = (height // 8, width // 8)

    def encode_text(self, prompt: str):
        return {"prompt": prompt}

    def sigmas(self, T: int) -> list[float]:
        return [float(1.0 - i / T) for i in range(T + 1)]

    def init_noise(self, seed: int) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        return torch.randn((1, 16, *self.lat_hw), generator=g, dtype=torch.float32)

    def pipeline_noise(self, n: int = 1, seed: int = 42) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(seed)
        return torch.randn((n, 16, *self.lat_hw), generator=g, dtype=torch.float32)

    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        # Linear drift toward a constant target latent
        target = torch.zeros_like(x) + 0.2
        return (x - target) / max(sigma, 1e-2) * 0.1

    def euler_step(self, x: torch.Tensor, v: torch.Tensor, s: float, sn: float) -> torch.Tensor:
        return x + (sn - s) * v

    def decode(self, lat: torch.Tensor) -> np.ndarray:
        ch = lat[0, :3].detach().cpu().numpy().transpose(1, 2, 0)
        img = np.clip((ch * 60.0 + 128.0), 0, 255).astype(np.uint8)
        return np.array(Image.fromarray(img).resize((self.w, self.h), Image.Resampling.BILINEAR))

    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        sm = np.array(Image.fromarray(rgb).resize((self.lat_hw[1], self.lat_hw[0]), Image.Resampling.BILINEAR))
        t = (torch.from_numpy(sm).permute(2, 0, 1).float() - 128.0) / 60.0
        out = torch.zeros((1, 16, *self.lat_hw), dtype=torch.float32)
        out[0, :3] = t
        return out


def test_tree_base_and_human_fork_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        bb = _MockBackbone(64, 64)
        cfg = T2IConfig(backbone="flux", height=64, width=64, steps=20, view_size=64, device="cpu", vlm_backend="codex")
        sess = TrajectoryTreeSession(td, cfg=cfg, backbone=bb)

        b0 = sess.generate_base("two red apples on a wooden table", seed=7)
        assert b0["id"] == "b0" and b0["author"] == "base"
        assert (Path(td) / b0["final_image"]).exists()
        assert any(f["has_latent"] for f in b0["frames"])

        # Direct human fork using custom code override at first cached step
        edit_step = next(f["step"] for f in b0["frames"] if f["has_latent"])
        code = (
            "from PIL import ImageDraw\n"
            "def edit_image(img):\n"
            "    out = img.copy()\n"
            "    ImageDraw.Draw(out).rectangle([8, 8, 28, 28], fill=(20, 220, 60))\n"
            "    return out\n"
        )
        b1 = sess.human_fork_denoise(
            parent_branch="b0",
            edit_step=edit_step,
            instruction="Paint a green square in the top-left",
            code_override=code,
            reentry_step=edit_step,
            eps_mode="fresh",
            sde_steps=2,
            eta=0.4,
        )
        assert b1["id"] == "b1" and b1["author"] == "human" and b1["parent_branch"] == "b0"
        assert (Path(td) / b1["draft"]).exists()
        assert (Path(td) / b1["mask"]).exists()
        assert (Path(td) / b1["diff_vs_parent"]).exists()

        # Re-run modified code in sandbox on the saved draft
        draft_id = next(iter(sess.tree["drafts"].keys()))
        code2 = code.replace("(20, 220, 60)", "(220, 40, 40)")
        d2 = sess.human_rerun_code(draft_id, code2)
        assert "(220, 40, 40)" in d2["code"]


def test_builtin_demo_and_standalone_html_export():
    with tempfile.TemporaryDirectory() as td:
        sdir = create_builtin_demo_tree(Path(td) / "demo")
        tree = json.loads((sdir / "tree.json").read_text())
        assert set(tree["branches"].keys()) == {"b0", "b1", "b2", "b3"}
        assert tree["branches"]["b1"]["author"] == "ai"
        assert tree["branches"]["b3"]["author"] == "human"

        html_out = export_standalone_html(sdir, Path(td) / "standalone.html")
        text = html_out.read_text()
        assert html_out.exists() and len(text) > 10_000
        assert "window.__CAP_STATIC_TREE__" in text
        assert "data:image/png;base64," in text


def test_import_t2i_trace_adapter():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "cli_case"
        src.mkdir()
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        img2 = img.copy()
        img2[10:30, 10:30] = [240, 50, 50]
        save_png_atomic(img, src / "plain.png")
        save_png_atomic(img, src / "film_r1_step15.png")
        save_png_atomic(img, src / "film_r1_step25.png")
        save_png_atomic(img2, src / "round1_draft.png")
        save_png_atomic(np.full((64, 64), 255, dtype=np.uint8), src / "round1_mask.png")
        save_png_atomic(img2, src / "round1_final.png")
        save_png_atomic(img2, src / "final.png")
        write_json_atomic(
            dict(
                prompt="A red square",
                backbone="flux",
                steps=50,
                seed=42,
                film_steps=[15, 25],
                history=[
                    dict(
                        round=1,
                        action="EDIT",
                        code_ok=True,
                        applied_edit_step=25,
                        applied_reentry_step=15,
                        diagnosis="Missing red square",
                        code_plan="Draw red square",
                        code="def edit_image(img): return img",
                        eps_mode="fresh",
                        sde_steps=2,
                        eta=0.5,
                        mask_frac=0.1,
                    )
                ],
            ),
            src / "trace.json",
        )
        out_tree = import_t2i_trace_to_tree(src, Path(td) / "imported")
        tree = json.loads(out_tree.read_text())
        assert "b0" in tree["branches"] and "b1" in tree["branches"]
        assert tree["branches"]["b1"]["reentry_step"] == 15


def test_studio_http_server_endpoints():
    with tempfile.TemporaryDirectory() as td:
        sdir = create_builtin_demo_tree(Path(td) / "sess")
        studio = StudioServer(sdir, live=False)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(studio))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                assert r.status == 200 and b"Code as Pixels" in r.read()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as r:
                st = json.loads(r.read().decode())
                assert st["live"] is False and "b0" in st["tree"]["branches"]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/media/branches/b0/final.png") as r:
                assert r.status == 200 and r.read(8).startswith(b"\x89PNG")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export-html") as r:
                assert r.status == 200 and b"window.__CAP_STATIC_TREE__" in r.read()
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_multi_case_gallery_switching_and_export():
    with tempfile.TemporaryDirectory() as td:
        gdir = Path(td) / "gallery"
        create_builtin_demo_tree(gdir / "case01")
        create_builtin_demo_tree(gdir / "case02")
        studio = StudioServer(gdir, live=False)
        st = studio.state_payload()
        assert len(st["cases"]) == 2 and st["active_case"] == "case01"
        st2 = studio.switch_case("case02")
        assert st2["active_case"] == "case02"

        out_html = export_standalone_html(gdir, Path(td) / "gallery.html")
        txt = out_html.read_text()
        assert "window.__CAP_STATIC_GALLERY__" in txt and "case02" in txt


def test_import_ti2i_trace_and_dual_task_gallery():
    from code_as_pixels.t2i.tree import import_ti2i_trace_to_tree

    with tempfile.TemporaryDirectory() as td:
        gdir = Path(td) / "gallery"
        create_builtin_demo_tree(gdir / "t2i_case01")

        # Synthesize a minimal 2-round TI2I trace (Round 1 from source, Round 2 chained on Round 1)
        src_ti2i = Path(td) / "ti2i_raw"
        (src_ti2i / "round1").mkdir(parents=True)
        (src_ti2i / "round2").mkdir(parents=True)
        img_a = np.full((64, 64, 3), 120, dtype=np.uint8)
        img_b = np.full((64, 64, 3), 180, dtype=np.uint8)
        mask = np.full((64, 64), 255, dtype=np.uint8)
        Image.fromarray(img_a).save(src_ti2i / "source.png")
        for rdir in (src_ti2i / "round1", src_ti2i / "round2"):
            Image.fromarray(img_b).save(rdir / "draft.png")
            Image.fromarray(mask).save(rdir / "mask.png")
            Image.fromarray(img_b).save(rdir / "output.png")
            (rdir / "edit_image.py").write_text("def edit_image(img):\n    return img\n")
        (src_ti2i / "trace.json").write_text(
            json.dumps(
                {
                    "task": "color_alter",
                    "instruction": "Turn the object bright blue",
                    "backbone": "flux",
                    "resolution": [64, 64],
                    "selected_round": 2,
                    "rounds": [
                        {
                            "round": 1,
                            "action_taken": "INIT_PLAN",
                            "config": {"mode": "unified_lambda", "start_step": 12, "lam": 0.25, "tar_cfg": 5.5},
                            "nfe": 16,
                            "mask_fraction": 0.5,
                        },
                        {
                            "round": 2,
                            "action_taken": "CHAIN_CODE_ON_OUTPUT",
                            "config": {"mode": "code_only", "start_step": 12, "lam": 0.25, "tar_cfg": 5.5},
                            "nfe": 0,
                            "mask_fraction": 0.5,
                        },
                    ],
                }
            )
        )

        import_ti2i_trace_to_tree(src_ti2i, gdir / "ti2i_case01")
        studio = StudioServer(gdir, live=False)
        st = studio.state_payload()
        tasks = {c["id"]: c["task"] for c in st["cases"]}
        assert tasks == {"t2i_case01": "t2i", "ti2i_case01": "ti2i"}
        st_ti2i = studio.switch_case("ti2i_case01")
        assert st_ti2i["tree"]["task"] == "ti2i"
        assert st_ti2i["tree"]["branches"]["b2"]["parent_branch"] == "b1"
        assert st_ti2i["tree"]["branches"]["b2"]["winner"] is True


def test_live_ti2i_branching_and_studio_http_api(monkeypatch):
    import base64
    import io
    import time

    with tempfile.TemporaryDirectory() as td:
        bb = _MockBackbone(64, 64)
        cfg = T2IConfig(backbone="qwen", height=64, width=64, steps=20, view_size=64, device="cpu", vlm_backend="codex")
        sess = TrajectoryTreeSession(Path(td) / "live_ti2i", cfg=cfg, backbone=bb)

        src = Image.fromarray(np.full((64, 64, 3), [120, 140, 180], dtype=np.uint8), "RGB")
        b0 = sess.init_ti2i_source(src, "Add a green patch and warm glow", profile="v2", seed=7)
        assert b0["id"] == "b0" and sess.tree["task"] == "ti2i"

        code1 = (
            "from PIL import ImageDraw\n"
            "def edit_image(img):\n"
            "    out = img.copy()\n"
            "    ImageDraw.Draw(out).rectangle([8, 8, 40, 40], fill=(40, 210, 80))\n"
            "    return out\n"
        )
        # Fork with flowedit_fresh
        b1 = sess.ti2i_human_fork(
            parent_branch="b0",
            instruction="Add a bright green patch",
            code_override=code1,
            mode="flowedit_fresh",
            start_step=16,
            tar_cfg=4.2,
            beta=0.9,
            region_mode="draft_mask",
        )
        assert b1["id"] == "b1" and b1["author"] == "human" and b1["controls"]["mode"] == "flowedit_fresh"
        assert (Path(td) / "live_ti2i" / b1["final_image"]).exists()

        # Re-run modified code on the stored TI2I draft
        did = next(iter(sess.tree["drafts"].keys()))
        d2 = sess.human_rerun_code(did, code1.replace("(40, 210, 80)", "(220, 60, 40)"))
        assert "(220, 60, 40)" in d2["code"]

        # Chain a code_only branch from b1
        b2 = sess.ti2i_human_fork(
            parent_branch="b1",
            instruction="Polish with red square",
            draft_id=did,
            mode="code_only",
        )
        assert b2["id"] == "b2" and b2["controls"]["mode"] == "code_only" and b2["nfe"] == 0

        # Built-in TI2I demo tree
        ti2i_demo = create_builtin_ti2i_demo_tree(Path(td) / "ti2i_demo")
        td_json = json.loads((ti2i_demo / "tree.json").read_text())
        assert td_json["task"] == "ti2i" and set(td_json["branches"].keys()) == {"b0", "b1", "b2", "b3"}

        # Live Studio HTTP endpoints for /api/set-backbone and /api/ti2i-init
        studio = StudioServer(Path(td) / "http_live", live=True, cfg=cfg, backbone=bb)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(studio))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            def _post(path: str, payload: dict) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    return json.loads(r.read().decode())

            st_bb = _post("/api/set-backbone", {"backbone": "longcat"})
            assert st_bb["config"]["backbone"] == "longcat"

            buf = io.BytesIO()
            src.save(buf, format="PNG")
            b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            st_init = _post("/api/ti2i-init", {"image_b64": b64, "instruction": "Make it sunset", "auto_run": False})
            assert st_init["tree"]["task"] == "ti2i" and st_init["tree"]["backbone"] == "longcat"
            assert "b0" in st_init["tree"]["branches"]

            progress_states = []
            broadcast = studio.broadcast

            def observe_progress(message):
                progress_states.append((message["event"], studio.state_payload()["busy"]))
                broadcast(message)

            def fake_draft(parent_branch, instruction, *, profile, progress):
                progress({"event": "status", "message": "Planning..."})
                if instruction == "fail":
                    raise RuntimeError("Could not plan draft")
                return {"id": "draft", "parent_branch": parent_branch}

            monkeypatch.setattr(studio, "broadcast", observe_progress)
            monkeypatch.setattr(studio.session, "ti2i_human_draft", fake_draft)

            preview_path = "/api/ti2i-human-draft"
            with pytest.raises(urllib.error.HTTPError) as err:
                _post(preview_path, {"instruction": "fail"})
            assert err.value.code == 400
            assert progress_states == [("job_start", True), ("status", True), ("job_error", False)]

            progress_states.clear()
            st_draft = _post(preview_path, {"instruction": "Make the patch smaller"})
            assert st_draft["draft"] == {"id": "draft", "parent_branch": "b0"}
            assert progress_states == [("job_start", True), ("status", True), ("job_done", False)]
            time.sleep(0.05)
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_live_sessions_preserve_trees_and_resume_checkpoints(tmp_path, monkeypatch):
    from base64 import b64encode
    from io import BytesIO
    from time import monotonic, sleep

    def post(port, route, payload=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/{route}",
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            return json.load(response)

    cfg = T2IConfig(backbone="flux", device="cpu", width=64, height=64, steps=20, view_size=64, vlm_backend="codex")
    bb = _MockBackbone(64, 64)
    monkeypatch.setattr("code_as_pixels.t2i.tree.create_backbone", lambda *args, **kwargs: _MockBackbone(64, 64))
    legacy = TrajectoryTreeSession(tmp_path, cfg=cfg, backbone=bb)
    base = legacy.generate_base("A blue mug", seed=7)
    checkpoint = next(f["step"] for f in base["frames"] if f["has_latent"])
    original = legacy.tree_path.read_bytes()
    png = BytesIO()
    Image.new("RGB", (64, 64), "green").save(png, format="PNG")
    upload = {"image_b64": b64encode(png.getvalue()).decode(), "backbone": "qwen"}

    studio = StudioServer(tmp_path, live=True, cfg=cfg, backbone=bb)
    original_id = studio.active_case
    with ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(studio)) as httpd:
        port = httpd.server_address[1]
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            first = post(port, "ti2i-init", {**upload, "instruction": "Make the mug gold"})
            second = post(port, "ti2i-init", {**upload, "instruction": "Make the mug blue"})
            assert len({original_id, first["active_case"], second["active_case"]}) == 3
            assert (tmp_path / "tree.json").read_bytes() == original

            assert post(port, "generate-base", {"prompt": "A pink mug", "backbone": "flux", "seed": 11})["ok"]
            deadline = monotonic() + 5
            generated = post(port, "state")
            while generated["busy"] and monotonic() < deadline:
                sleep(0.02)
                generated = post(port, "state")
            assert generated["status"]["event"] == "job_done"
            assert generated["tree"]["prompt"] == "A pink mug"
            assert generated["active_case"] not in {first["active_case"], second["active_case"], original_id}

            blank = post(port, "new-session", {"task": "t2i"})
            assert not blank["tree"]["branches"]
            assert {c["prompt"] for c in blank["cases"]} == {"A blue mug", "Make the mug gold", "Make the mug blue", "A pink mug"}
        finally:
            httpd.shutdown()
            worker.join()

    restarted = StudioServer(tmp_path, live=True, cfg=cfg, backbone=bb)
    assert restarted.session.tree["prompt"] == "A pink mug"
    assert restarted.switch_case(first["active_case"])["tree"]["backbone"] == "qwen"
    reopened = restarted.switch_case(original_id)
    assert reopened["tree"]["seed"] == 7
    assert restarted.session.cfg.steps == 20
    restarted.set_next_backbone("longcat")
    assert restarted.session.cfg.backbone == "flux"
    restarted.session._bb = bb
    code = "from PIL import ImageDraw\ndef edit_image(img):\n    out = img.copy()\n    ImageDraw.Draw(out).rectangle((5, 5, 20, 20), fill=(20, 220, 60))\n    return out\n"
    resumed = restarted.session.human_fork_denoise("b0", checkpoint, "Add a green patch", code_override=code)
    assert resumed["parent_branch"] == "b0"
    assert (tmp_path / resumed["final_image"]).is_file()
