"""Unified T2I Trajectory Tree engine supporting Autonomous AI Takeover and Human-in-the-Loop branching.

Every T2I generation session is stored as a tree of branches under `<session_dir>/`:
  tree.json                      Complete tree metadata, branches, frames, diagnoses, code & controls
  branches/<bid>/
    step<k:02d>.png              Cached x0_hat preview at step k (512px view)
    final.png                    Final denoised image (full resolution)
    draft.png                    Pixel-edited preview before latent re-entry (child branches)
    mask.png                     Binary pixel edit mask (child branches)
    mask_overlay.png             Draft with crisp contour outline around edited region
    diff_vs_parent.png           Inferno difference heatmap vs parent branch final
    edit_image.py                Exact Python code that produced the fork
    latents/step<k:02d>.pt       Optional CPU latent checkpoint (x_k, v_k) for instant live forking
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from ..backbones import create_backbone, encode_text_lowvram, offload_heavy_text_encoders
from ..sandbox.region import change_mask
from ..sandbox.runner import run_pixel_code
from ..utils.io import load_rgb, save_png_atomic, write_json_atomic
from ..utils.viz import change_heatmap, outline_mask
from ..vlm.budget import Budget
from .engine import (
    CHECKS_PROMPT,
    EDIT_RULES_PROMPT,
    FRESH_SEED_BASE,
    NFECounter,
    REENTRY_HELP_TEXT,
    SDE_SEED_BASE,
    T2IConfig,
    anchor_table,
    apply_masked_reentry,
    clamp_common_controls,
    decode_preview,
    euler_sample,
    film_steps_for,
    make_sde_tuple,
    query_vlm,
    run_t2i_code,
    scaled_steps,
    to_view,
)
from .strategies import (
    ADAPTIVE_CONTROL,
    ADAPTIVE_INTRO,
    ADAPTIVE_SCHEMA,
    FILM_SCHEMA_EDIT_PROPS,
    FILMSTRIP_CONTROL,
    FILMSTRIP_INTRO,
    FILMSTRIP_SCHEMA,
    PROPOSAL_CONTROL,
    PROPOSAL_SCHEMA,
    SELECT_PROMPT,
    SELECT_SCHEMA,
    _film_text,
    _resolve_branch_steps,
)

ProgressFn = Callable[[dict], None]

HUMAN_FORK_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "diagnosis": {"type": "string"},
        "reentry_step": {"type": "integer"},
        "eps_mode": {"type": "string", "enum": ["fresh", "reuse"]},
        "sde_steps": {"type": "integer"},
        "eta": {"type": "number"},
        "sde_region": {"type": "string", "enum": ["mask", "global"]},
        "code_plan": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": [
        "summary",
        "diagnosis",
        "reentry_step",
        "eps_mode",
        "sde_steps",
        "eta",
        "sde_region",
        "code_plan",
        "code",
    ],
    "additionalProperties": False,
}

HUMAN_FORK_INTRO = """You are a precise visual retoucher and diffusion trajectory co-pilot inside a flow-matching text-to-image generator ({T} steps).
A human user paused generation at step {edit_step}/{T} (sigma={edit_sigma:.4f}) and wants to steer the image with an ADDITIONAL INSTRUCTION while keeping everything else coherent with the base prompt.

Your job:
1. Write a concise 3-6 word `summary` of the edit (e.g. "Turn left apple green").
2. Write a short `diagnosis` explaining what you see in the current preview and how your pixel edit achieves the human's request.
3. Choose `reentry_step` (0 = re-enter at {edit_step}, or an earlier step in [{min_re}, {edit_step}] when adding/moving/removing objects needs more denoising freedom) and re-entry controls (`eps_mode`, `sde_steps`, `eta`, `sde_region`).
4. Write clean, localized Python `def edit_image(img): ...` modifying ONLY the pixels needed for the human's request."""


def interactive_steps_for(T: int) -> list[int]:
    """Rich set of cached checkpoint steps (includes canonical filmstrip steps) for smooth interactive forking."""
    return sorted(set(scaled_steps(T, [10, 15, 20, 25, 30, 34, 38, 42])))


def _save_latent(path: Path, x_k: torch.Tensor, v_k: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    torch.save(dict(x=x_k.detach().cpu().to(torch.float32), v=v_k.detach().cpu().to(torch.float32)), tmp)
    tmp.replace(path)


def _load_latent(path: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.load(path, map_location="cpu")
    return d["x"].to(device), d["v"].to(device)


class TrajectoryTreeSession:
    """Manages an interactive or offline T2I trajectory tree stored in `session_dir/tree.json`."""

    def __init__(
        self,
        session_dir: str | Path,
        cfg: T2IConfig | None = None,
        backbone=None,
    ):
        self.dir = Path(session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or T2IConfig()
        self._bb = backbone
        self._cond_cache: dict[str, dict] = {}
        self._gpu_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._budget = (
            Budget(str(self.dir / "vlm_cost.json"), self.cfg.budget_usd)
            if self.cfg.vlm_backend in ("openai", "openai_api", "anthropic", "anthropic_api")
            else None
        )
        self.tree_path = self.dir / "tree.json"
        if self.tree_path.exists():
            self.tree = json.loads(self.tree_path.read_text())
        else:
            self.tree = self._empty_tree()

    def _empty_tree(self) -> dict:
        h, w, T, g = self.cfg.resolved_geometry()
        return dict(
            version="1.0",
            task="t2i",
            prompt="",
            backbone=self.cfg.backbone,
            height=h,
            width=w,
            steps=T,
            guidance=g,
            seed=self.cfg.seed,
            sigmas=[],
            interactive_steps=interactive_steps_for(T),
            film_steps=film_steps_for(T),
            root_branch=None,
            selected_branch=None,
            branches={},
            drafts={},
            updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def save(self) -> None:
        self.tree["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json_atomic(self.tree, self.tree_path)

    def _next_branch_id(self) -> str:
        existing = self.tree["branches"]
        n = 0
        while f"b{n}" in existing:
            n += 1
        return f"b{n}"

    def _ensure_backbone(self):
        if self._bb is None:
            h, w, T, guidance = self.cfg.resolved_geometry()
            bb = create_backbone(
                self.cfg.backbone,
                device=self.cfg.device,
                height=h,
                width=w,
                model_path=self.cfg.model_path,
                load_text_encoders=True,
                load_denoiser=True,
            )
            bb.cfg = guidance
            if self.cfg.backbone == "flux":
                offload_heavy_text_encoders(bb)
            self._bb = bb
        return self._bb

    def switch_backbone(self, kind: str) -> str:
        """Switch active frozen diffusion backbone (releases previous model from GPU if loaded)."""
        kind = kind.lower().strip()
        if kind not in ("flux", "qwen", "longcat"):
            raise ValueError(f"Unsupported backbone {kind!r}. Choose from: flux, qwen, longcat.")
        if kind != self.cfg.backbone:
            with self._gpu_lock:
                self.cfg.backbone = kind
                self.cfg.steps = 0
                self.cfg.guidance = 0.0
                self._cond_cache.clear()
                if self._bb is not None:
                    self._bb = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        return self.cfg.backbone

    def _get_cond(self, prompt: str) -> dict:
        if prompt not in self._cond_cache:
            bb = self._ensure_backbone()
            with self._gpu_lock:
                self._cond_cache[prompt] = encode_text_lowvram(bb, prompt)
        return self._cond_cache[prompt]

    def _emit(self, cb: ProgressFn | None, event: str, **payload) -> None:
        if cb is not None:
            cb({"event": event, **payload})

    # -----------------------------------------------------------------------
    # 1. Base Trajectory Generation (Root Branch `b0`)
    # -----------------------------------------------------------------------

    def generate_base(
        self,
        prompt: str,
        seed: int | None = None,
        progress: ProgressFn | None = None,
    ) -> dict:
        """Run the base plain ODE pass (0 -> T), caching previews & latents across interactive checkpoints."""
        bb = self._ensure_backbone()
        h, w, T, guidance = self.cfg.resolved_geometry()
        bb.cfg = guidance
        if (bb.h, bb.w) != (h, w):
            bb.set_size(h, w)
        seed_val = self.cfg.seed if seed is None else int(seed)
        cap_steps = interactive_steps_for(T)

        self._emit(progress, "status", message="Encoding prompt & initializing latent noise...", step=0, total=T)
        cond = self._get_cond(prompt)
        with self._gpu_lock:
            sig = bb.sigmas(T)
            noise = bb.pipeline_noise(n=1, seed=seed_val)[0:1]

        # Reset tree for new root prompt
        self.tree = self._empty_tree()
        self.tree.update(
            prompt=prompt,
            backbone=self.cfg.backbone,
            height=h,
            width=w,
            steps=T,
            guidance=guidance,
            seed=seed_val,
            sigmas=[round(float(s), 6) for s in sig],
            interactive_steps=cap_steps,
            film_steps=film_steps_for(T),
        )

        bid = "b0"
        bdir = self.dir / "branches" / bid
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True, exist_ok=True)

        ctr = NFECounter()
        t0 = time.time()

        def _vel(x, s):
            ctr.nfe += 1
            if ctr.nfe % 5 == 0 or ctr.nfe == 1:
                self._emit(progress, "progress", branch_id=bid, step=ctr.nfe, total=T, message=f"Denoising base trajectory ({ctr.nfe}/{T})...")
            return bb.velocity(x, s, cond)

        with self._gpu_lock:
            xf, _, caps = euler_sample(bb, _vel, noise, sig, T, 0, capture=cap_steps)
            final_rgb = bb.decode(xf)

        frames = self._save_branch_frames(bb, bdir, bid, sig, T, caps, final_rgb)
        branch = dict(
            id=bid,
            label="Base Diffusion",
            short_summary="Plain ODE trajectory",
            author="base",
            parent_branch=None,
            edit_step=None,
            reentry_step=0,
            instruction=None,
            diagnosis=None,
            code_plan=None,
            code=None,
            draft=None,
            mask=None,
            mask_overlay=None,
            diff_vs_parent=None,
            controls=None,
            nfe=ctr.nfe,
            seconds=round(time.time() - t0, 2),
            status="done",
            frames=frames,
            final_image=f"branches/{bid}/final.png",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        with self._state_lock:
            self.tree["root_branch"] = bid
            self.tree["selected_branch"] = bid
            self.tree["branches"][bid] = branch
            self.save()
        self._emit(progress, "branch_done", branch_id=bid, branch=branch)
        return branch

    def _save_branch_frames(
        self,
        bb,
        bdir: Path,
        bid: str,
        sig: list[float],
        T: int,
        caps: dict[int, tuple[torch.Tensor, torch.Tensor]],
        final_rgb: np.ndarray,
    ) -> list[dict]:
        frames: list[dict] = []
        lat_dir = bdir / "latents"
        with self._gpu_lock:
            for k in sorted(caps.keys()):
                x_k, v_k = caps[k]
                full, view = decode_preview(bb, x_k, v_k, sig[k], view_size=self.cfg.view_size)
                rel_view = f"branches/{bid}/step{k:02d}.png"
                rel_full = f"branches/{bid}/step{k:02d}_full.png"
                save_png_atomic(view, self.dir / rel_view)
                save_png_atomic(full, self.dir / rel_full)
                _save_latent(lat_dir / f"step{k:02d}.pt", x_k, v_k)
                frames.append(
                    dict(
                        step=int(k),
                        sigma=round(float(sig[k]), 5),
                        preview=rel_view,
                        full_preview=rel_full,
                        has_latent=True,
                    )
                )
        rel_final = f"branches/{bid}/final.png"
        rel_final_view = f"branches/{bid}/step{T:02d}.png"
        save_png_atomic(final_rgb, self.dir / rel_final)
        save_png_atomic(to_view(final_rgb, view_size=self.cfg.view_size), self.dir / rel_final_view)
        frames.append(
            dict(
                step=int(T),
                sigma=0.0,
                preview=rel_final_view,
                full_preview=rel_final,
                has_latent=False,
            )
        )
        return frames

    # -----------------------------------------------------------------------
    # 2. Core Branch Execution Primitive (Shared by AI & Human)
    # -----------------------------------------------------------------------

    def _fork_from_checkpoint(
        self,
        parent_id: str,
        edit_step: int,
        reentry_step: int,
        ed_view: np.ndarray,
        code: str,
        controls: dict,
        author: str,
        label: str,
        short_summary: str,
        instruction: str | None = None,
        diagnosis: str | None = None,
        code_plan: str | None = None,
        progress: ProgressFn | None = None,
    ) -> dict:
        bb = self._ensure_backbone()
        parent = self.tree["branches"][parent_id]
        T = int(self.tree["steps"])
        sig = [float(s) for s in self.tree["sigmas"]]
        prompt = self.tree["prompt"]
        cond = self._get_cond(prompt)

        lat_p = self.dir / "branches" / parent_id / "latents" / f"step{edit_step:02d}.pt"
        if not lat_p.exists():
            raise FileNotFoundError(f"No cached latent checkpoint at {parent_id} step {edit_step}.")

        frame = next(f for f in parent["frames"] if int(f["step"]) == int(edit_step))
        view_rgb = np.array(load_rgb(self.dir / frame["preview"]))
        full_rgb = np.array(load_rgb(self.dir / frame["full_preview"]))

        bid = self._next_branch_id()
        bdir = self.dir / "branches" / bid
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "edit_image.py").write_text(code.rstrip() + "\n")

        bid_num = int(bid[1:]) if bid[1:].isdigit() else 1
        fresh_seed = FRESH_SEED_BASE + self.tree["seed"] * 97 + bid_num * 13 + edit_step
        sde_seed = SDE_SEED_BASE + self.tree["seed"] * 97 + bid_num * 13 + edit_step

        self._emit(
            progress,
            "status",
            branch_id=bid,
            message=f"Re-entering trajectory at step {reentry_step}/{T}...",
            step=reentry_step,
            total=T,
        )
        t0 = time.time()
        ctr = NFECounter()
        cap_steps = [s for s in self.tree["interactive_steps"] if s > reentry_step]
        # Ensure even late re-entry branches (e.g. step 42) still cache one forkable checkpoint
        # so humans or follow-up AI rounds can always branch off any completed branch.
        if not cap_steps and reentry_step < T - 2:
            cap_steps = [min(T - 2, reentry_step + max(2, (T - reentry_step) // 2))]

        def _vel(x, s):
            ctr.nfe += 1
            cur_step = min(T, reentry_step + ctr.nfe)
            if ctr.nfe % 4 == 0 or ctr.nfe == 1:
                self._emit(
                    progress,
                    "progress",
                    branch_id=bid,
                    step=cur_step,
                    total=T,
                    message=f"Denoising {label} (step {cur_step}/{T})...",
                )
            return bb.velocity(x, s, cond)

        with self._gpu_lock:
            x_k, v_k = _load_latent(lat_p, bb.device)
            x_in, m_lat, mpx, ed_full = apply_masked_reentry(
                bb,
                sig,
                x_k,
                v_k,
                edit_step,
                reentry_step,
                full_rgb,
                view_rgb,
                ed_view,
                controls["eps_mode"],
                fresh_seed,
            )
            xf, _, caps = euler_sample(
                bb,
                _vel,
                x_in,
                sig,
                T,
                reentry_step,
                sde=make_sde_tuple(controls, m_lat, sde_seed),
                capture=cap_steps,
            )
            final_rgb = bb.decode(xf)

        # Save draft, mask, contoured overlay, and diff heatmap vs parent final
        rel_draft = f"branches/{bid}/draft.png"
        rel_draft_view = f"branches/{bid}/draft_view.png"
        rel_mask = f"branches/{bid}/mask.png"
        rel_overlay = f"branches/{bid}/mask_overlay.png"
        rel_diff = f"branches/{bid}/diff_vs_parent.png"

        save_png_atomic(ed_full, self.dir / rel_draft)
        save_png_atomic(ed_view, self.dir / rel_draft_view)
        save_png_atomic(mpx * 255, self.dir / rel_mask)
        save_png_atomic(outline_mask(ed_full, mpx, color=(0, 185, 110), px=4, gap=8), self.dir / rel_overlay)

        parent_final_p = self.dir / parent["final_image"]
        if parent_final_p.exists():
            parent_final = np.array(load_rgb(parent_final_p))
            if parent_final.shape == final_rgb.shape:
                save_png_atomic(change_heatmap(final_rgb, parent_final, gain=3.0), self.dir / rel_diff)
            else:
                rel_diff = None
        else:
            rel_diff = None

        frames = self._save_branch_frames(bb, bdir, bid, sig, T, caps, final_rgb)
        branch = dict(
            id=bid,
            label=label,
            short_summary=short_summary,
            author=author,
            parent_branch=parent_id,
            edit_step=int(edit_step),
            edit_sigma=round(float(sig[edit_step]), 5),
            reentry_step=int(reentry_step),
            reentry_sigma=round(float(sig[reentry_step]), 5),
            instruction=instruction,
            diagnosis=diagnosis,
            code_plan=code_plan,
            code=code,
            draft=rel_draft,
            draft_view=rel_draft_view,
            mask=rel_mask,
            mask_overlay=rel_overlay,
            diff_vs_parent=rel_diff,
            controls=dict(
                eps_mode=controls["eps_mode"],
                sde_steps=controls["sde_steps"],
                eta=controls["eta"],
                sde_region=controls["sde_region"],
                mask_frac=round(float(mpx.mean()), 5),
            ),
            nfe=ctr.nfe,
            seconds=round(time.time() - t0, 2),
            status="done",
            frames=frames,
            final_image=f"branches/{bid}/final.png",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        with self._state_lock:
            self.tree["branches"][bid] = branch
            self.tree["selected_branch"] = bid
            self.save()
        self._emit(progress, "branch_done", branch_id=bid, branch=branch)
        return branch

    # -----------------------------------------------------------------------
    # 3. Mode A: Autonomous AI Takeover (`filmstrip` or `multi-proposal`)
    # -----------------------------------------------------------------------

    def ai_takeover(
        self,
        branch_id: str | None = None,
        strategy: str = "filmstrip",
        rounds: int = 2,
        progress: ProgressFn | None = None,
    ) -> list[dict]:
        """Let the VLM autonomously inspect a branch's filmstrip and grow AI child branch(es)."""
        cur_bid = branch_id or self.tree.get("selected_branch") or self.tree.get("root_branch")
        if not cur_bid or cur_bid not in self.tree["branches"]:
            raise ValueError("Generate a base trajectory before running AI Takeover.")

        T = int(self.tree["steps"])
        sig = [float(s) for s in self.tree["sigmas"]]
        prompt_text = self.tree["prompt"]
        fsteps = self.tree["film_steps"]
        min_re = scaled_steps(T, [10])[0]
        tel = dict(vlm_calls=0, vlm_sec=0.0)
        created: list[dict] = []

        if strategy == "adaptive":
            # Online adaptive multi-stop controller (Arm A): starts at ~step 18 (closest cached step),
            # dynamically chooses reentry_step & next_stop_step, and renders EVERY edited branch to Final for reference!
            re_anchors = scaled_steps(T, [10, 15, 20, 26, 31, 38])
            nxt_anchors = scaled_steps(T, [15, 20, 26, 31, 38, 43])
            history_a: list[dict] = []
            max_stops = 3
            stops = 0
            edits_a = 0
            target_step = scaled_steps(T, [18])[0]

            while target_step and stops < max_stops and edits_a < rounds:
                branch = self.tree["branches"][cur_bid]
                avail = [f for f in branch["frames"] if int(f["step"]) < T and f.get("has_latent")]
                if not avail:
                    break
                fr = min(avail, key=lambda f: abs(int(f["step"]) - target_step))
                k = int(fr["step"])
                vp = self.dir / fr["preview"]
                view_rgb = np.array(load_rgb(vp))
                stops += 1

                allowed_re = [a for a in re_anchors if a < k]
                allowed_next = [a for a in nxt_anchors if a > min([k] + allowed_re)]
                hist_str = (
                    "\n".join(
                        f"  - checkpoint at step {h['step']}: action={h['action']}, reentry_step={h.get('reentry_step')}, "
                        f"next_stop_step={h.get('next_stop_step')}, diagnosis={h['diagnosis']}"
                        for h in history_a
                    )
                    or "  (none yet)"
                )
                ctl = ADAPTIVE_CONTROL.format(
                    T=T,
                    allowed_re=", ".join(map(str, allowed_re)) or "(none)",
                    allowed_next=", ".join(map(str, allowed_next)) or "(none)",
                    stops_left=max_stops - stops,
                    edits_left=rounds - edits_a,
                )
                vlm_prompt = (
                    f"{ADAPTIVE_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
                    f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
                    f"CURRENT CHECKPOINT STATE:\n- Target PROMPT: {prompt_text}\n"
                    f"- Preview image size: {view_rgb.shape[1]}x{view_rgb.shape[0]} pixels\n"
                    f"- Current checkpoint: step {k}/{T}, sigma={sig[k]:.4f}, steps remaining={T - k}\n"
                    f"- Edits used so far: {edits_a}/{rounds}\n- Prior checkpoint history:\n{hist_str}\n\n"
                    "Inspect the attached preview image carefully and return JSON matching the schema."
                )
                self._emit(progress, "status", message=f"Adaptive Stop {stops}: inspecting step {k}/{T} (σ={sig[k]:.2f})...")
                raw = query_vlm(self.cfg, vlm_prompt, [vp], ADAPTIVE_SCHEMA, tel, budget=self._budget)
                action = raw.get("action") if raw.get("action") in ("EDIT", "SKIP", "ACCEPT_AND_FINISH") else "SKIP"
                diag = str(raw.get("diagnosis", "")).strip()

                if action == "ACCEPT_AND_FINISH":
                    with self._state_lock:
                        self.tree["branches"][cur_bid]["ai_accepted"] = True
                        self.tree["branches"][cur_bid]["ai_accept_note"] = diag
                        self.tree["selected_branch"] = cur_bid
                        self.save()
                    self._emit(progress, "ai_accept", branch_id=cur_bid, diagnosis=diag)
                    break

                r_raw = int(raw.get("reentry_step", 0) or 0)
                k_re = k if r_raw in (0, k) else max(min_re, min(k, r_raw))
                n_raw = int(raw.get("next_stop_step", 0) or 0)
                base_step = k_re if action == "EDIT" else k
                valid_n = [a for a in nxt_anchors if a > base_step]
                nxt = 0 if n_raw == 0 else (n_raw if n_raw in valid_n else (min(valid_n) if valid_n else 0))

                if action == "SKIP":
                    history_a.append(dict(step=k, action="SKIP", reentry_step=None, next_stop_step=nxt, diagnosis=diag))
                    target_step = nxt
                    continue

                dec = clamp_common_controls(raw)
                self._emit(progress, "status", message=f"Adaptive Stop {stops}: editing step {k} → re-entry {k_re}...")
                ed_view, code, err = run_t2i_code(self.cfg, dec["code"], view_rgb, vp, prompt_text, tel, budget=self._budget)
                if ed_view is None:
                    history_a.append(dict(step=k, action="SKIP", reentry_step=None, next_stop_step=nxt, diagnosis=f"{diag} ({err})"))
                    target_step = nxt
                    continue

                summary = (dec["code_plan"] or diag or f"Adaptive edit @ t{k}").split(".")[0][:54]
                child = self._fork_from_checkpoint(
                    parent_id=cur_bid,
                    edit_step=k,
                    reentry_step=k_re,
                    ed_view=ed_view,
                    code=code,
                    controls=dec,
                    author="ai",
                    label=f"AI Adaptive {edits_a + 1}",
                    short_summary=summary,
                    diagnosis=diag,
                    code_plan=dec["code_plan"],
                    progress=progress,
                )
                created.append(child)
                history_a.append(dict(step=k, action="EDIT", reentry_step=k_re, next_stop_step=nxt, diagnosis=diag))
                cur_bid = child["id"]
                edits_a += 1
                target_step = nxt
            return created

        if strategy == "multi-proposal":
            branch = self.tree["branches"][cur_bid]
            film_frames = [
                f for f in branch["frames"] if int(f["step"]) in set(fsteps) | {T}
            ]
            edit_frames = [f for f in film_frames if int(f["step"]) < T and f.get("has_latent")]
            edit_steps = [int(f["step"]) for f in edit_frames]
            if not edit_steps:
                return []

            self._emit(progress, "status", message="AI inspecting filmstrip to propose 3 parallel branches...")
            vlm_frames = [
                dict(step=int(f["step"]), path=self.dir / f["preview"], view=np.array(load_rgb(self.dir / f["preview"])))
                for f in film_frames
            ]
            ctl = PROPOSAL_CONTROL.format(edit_steps=", ".join(map(str, edit_steps)), min_re=min_re)
            vlm_prompt = (
                f"{FILMSTRIP_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
                f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
                f"CURRENT STATE:\n- Target PROMPT: {prompt_text}\n"
                f"- Preview image size: {vlm_frames[0]['view'].shape[1]}x{vlm_frames[0]['view'].shape[0]} pixels\n"
                f"{_film_text(sig, T, vlm_frames)}\n\nInspect the attached images carefully and return JSON matching the schema."
            )
            raw = query_vlm(self.cfg, vlm_prompt, [f["path"] for f in vlm_frames], PROPOSAL_SCHEMA, tel, budget=self._budget)
            if raw.get("action") != "PROPOSE":
                self._emit(progress, "ai_accept", branch_id=cur_bid, diagnosis=raw.get("diagnosis", ""))
                return []

            cands = []
            for idx, pr in enumerate(list(raw.get("proposals") or [])[:3], start=1):
                dec = clamp_common_controls(pr)
                e, r, _ = _resolve_branch_steps(pr, edit_steps, min_re)
                fr = next(f for f in vlm_frames if f["step"] == e)
                self._emit(progress, "status", message=f"Running pixel code for Proposal {idx}/3 (step {e} → {r})...")
                ed_view, code, err = run_t2i_code(self.cfg, dec["code"], fr["view"], fr["path"], prompt_text, tel, budget=self._budget)
                if ed_view is None:
                    continue
                strat_lbl = str(pr.get("strategy_label", f"Proposal {idx}")).strip() or f"Proposal {idx}"
                child = self._fork_from_checkpoint(
                    parent_id=cur_bid,
                    edit_step=e,
                    reentry_step=r,
                    ed_view=ed_view,
                    code=code,
                    controls=dec,
                    author="ai",
                    label=f"AI Proposal {idx}",
                    short_summary=strat_lbl[:48],
                    diagnosis=str(raw.get("diagnosis", "")).strip(),
                    code_plan=dec["code_plan"],
                    progress=progress,
                )
                created.append(child)
                cands.append(child)

            if cands:
                self._emit(progress, "status", message="AI selecting best candidate branch...")
                parent_final_view = self.dir / self.tree["branches"][cur_bid]["frames"][-1]["preview"]
                sel_paths = [parent_final_view] + [self.dir / c["frames"][-1]["preview"] for c in cands]
                sel = query_vlm(
                    self.cfg,
                    SELECT_PROMPT.format(checks=CHECKS_PROMPT, n=len(cands), prompt=prompt_text),
                    sel_paths,
                    SELECT_SCHEMA,
                    tel,
                    budget=self._budget,
                )
                b_idx = int(sel.get("best_idx", 0) or 0)
                if 1 <= b_idx <= len(cands):
                    win_id = cands[b_idx - 1]["id"]
                    with self._state_lock:
                        self.tree["selected_branch"] = win_id
                        self.tree["branches"][win_id]["winner"] = True
                        self.tree["branches"][win_id]["selection_reason"] = sel.get("reason", "")
                        self.save()
            return created

        # Default strategy: `filmstrip` (up to `rounds` sequential AI rewind rounds)
        history: list[dict] = []
        edits = 0
        for rnd in range(1, max(1, int(rounds)) + 1):
            branch = self.tree["branches"][cur_bid]
            film_frames = [
                f for f in branch["frames"] if int(f["step"]) in set(fsteps) | {T}
            ]
            edit_frames = [f for f in film_frames if int(f["step"]) < T and f.get("has_latent")]
            edit_steps = [int(f["step"]) for f in edit_frames]
            if not edit_steps:
                break

            self._emit(progress, "status", message=f"AI Round {rnd}: inspecting trajectory filmstrip...")
            vlm_frames = [
                dict(step=int(f["step"]), path=self.dir / f["preview"], view=np.array(load_rgb(self.dir / f["preview"])))
                for f in film_frames
            ]
            hist_str = "\n".join(
                f"  - round {h['round']}: action={h['action']}, edit_step={h.get('applied_edit_step')}, "
                f"reentry_step={h.get('applied_reentry_step')}, diagnosis={h['diagnosis']}"
                for h in history
            )
            ctl = FILMSTRIP_CONTROL.format(
                edit_steps=", ".join(map(str, edit_steps)),
                min_re=min_re,
                edits=edits,
                max_edits=rounds,
            )
            vlm_prompt = (
                f"{FILMSTRIP_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
                f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
                f"CURRENT STATE:\n- Target PROMPT: {prompt_text}\n"
                f"- Preview image size: {vlm_frames[0]['view'].shape[1]}x{vlm_frames[0]['view'].shape[0]} pixels\n"
                f"{_film_text(sig, T, vlm_frames)}\n- Prior rounds:\n{hist_str or '  (none yet)'}\n\n"
                "Inspect the attached images carefully and return JSON matching the schema."
            )
            raw = query_vlm(self.cfg, vlm_prompt, [f["path"] for f in vlm_frames], FILMSTRIP_SCHEMA, tel, budget=self._budget)
            action = raw.get("action") if raw.get("action") in ("EDIT", "ACCEPT_AND_FINISH") else "ACCEPT_AND_FINISH"
            diag = str(raw.get("diagnosis", "")).strip()
            if action == "ACCEPT_AND_FINISH":
                with self._state_lock:
                    self.tree["branches"][cur_bid]["ai_accepted"] = True
                    self.tree["branches"][cur_bid]["ai_accept_note"] = diag
                    self.tree["selected_branch"] = cur_bid
                    self.save()
                self._emit(progress, "ai_accept", branch_id=cur_bid, diagnosis=diag)
                break

            dec = clamp_common_controls(raw)
            e, r, _ = _resolve_branch_steps(raw, edit_steps, min_re)
            fr = next(f for f in vlm_frames if f["step"] == e)
            self._emit(progress, "status", message=f"AI Round {rnd}: executing pixel edit at step {e} (re-entry {r})...")
            ed_view, code, err = run_t2i_code(self.cfg, dec["code"], fr["view"], fr["path"], prompt_text, tel, budget=self._budget)
            if ed_view is None:
                history.append(dict(round=rnd, action="EDIT_FAILED", applied_edit_step=e, applied_reentry_step=r, diagnosis=f"{diag} ({err})"))
                break

            summary = (dec["code_plan"] or diag or f"Edit at step {e}").split(".")[0][:54]
            child = self._fork_from_checkpoint(
                parent_id=cur_bid,
                edit_step=e,
                reentry_step=r,
                ed_view=ed_view,
                code=code,
                controls=dec,
                author="ai",
                label=f"AI Round {rnd}",
                short_summary=summary,
                diagnosis=diag,
                code_plan=dec["code_plan"],
                progress=progress,
            )
            created.append(child)
            history.append(dict(round=rnd, action="EDIT", applied_edit_step=e, applied_reentry_step=r, diagnosis=diag))
            cur_bid = child["id"]
            edits += 1

        return created

    # -----------------------------------------------------------------------
    # 4. Mode B: Human-in-the-Loop Interactive Branching (Draft -> Optional Code Tweak -> Denoise)
    # -----------------------------------------------------------------------

    def human_draft(
        self,
        parent_branch: str,
        edit_step: int,
        instruction: str,
        progress: ProgressFn | None = None,
    ) -> dict:
        """Ask the VLM to draft `edit_image(img)` for a human instruction at `(parent_branch, edit_step)` (<2s, zero GPU)."""
        parent = self.tree["branches"][parent_branch]
        frame = next(f for f in parent["frames"] if int(f["step"]) == int(edit_step))
        view_path = self.dir / frame["preview"]
        view_rgb = np.array(load_rgb(view_path))
        T = int(self.tree["steps"])
        sig = [float(s) for s in self.tree["sigmas"]]
        min_re = scaled_steps(T, [10])[0]
        tel = dict(vlm_calls=0, vlm_sec=0.0)

        self._emit(progress, "status", message=f"Drafting pixel code for step {edit_step}...")
        vlm_prompt = (
            f"{HUMAN_FORK_INTRO.format(T=T, edit_step=edit_step, edit_sigma=sig[edit_step], min_re=min_re)}\n\n"
            f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
            f"CURRENT STATE:\n"
            f"- Base PROMPT: {self.tree['prompt']}\n"
            f"- HUMAN ADDITIONAL INSTRUCTION: {instruction}\n"
            f"- Preview image size: {view_rgb.shape[1]}x{view_rgb.shape[0]} pixels\n"
            f"- Paused step: {edit_step}/{T} (sigma={sig[edit_step]:.4f})\n\n"
            "Inspect the attached preview image and return JSON matching the schema."
        )
        raw = query_vlm(self.cfg, vlm_prompt, [view_path], HUMAN_FORK_SCHEMA, tel, budget=self._budget)
        dec = clamp_common_controls(raw)
        r_raw = int(raw.get("reentry_step", 0) or 0)
        reentry = edit_step if r_raw == 0 else max(min_re, min(edit_step, r_raw))

        ed_view, code, err = run_t2i_code(self.cfg, dec["code"], view_rgb, view_path, instruction, tel, budget=self._budget)
        if ed_view is None:
            raise RuntimeError(f"Draft code failed in sandbox: {err}")

        return self._store_draft(
            parent_branch=parent_branch,
            edit_step=edit_step,
            reentry_step=reentry,
            instruction=instruction,
            summary=str(raw.get("summary", instruction[:42])).strip(),
            diagnosis=str(raw.get("diagnosis", "")).strip(),
            code_plan=dec["code_plan"],
            code=code,
            controls=dec,
            view_rgb=view_rgb,
            ed_view=ed_view,
        )

    def human_rerun_code(self, draft_id: str, new_code: str) -> dict:
        """Re-execute user-modified Python `edit_image(img)` in the sandbox without calling the VLM or GPU."""
        d = self.tree["drafts"][draft_id]
        if self.tree.get("task") == "ti2i":
            parent = self.tree["branches"][d["parent_branch"]]
            base_im = load_rgb(self.dir / parent["final_image"])
            root_b = self.tree["branches"].get(self.tree.get("root_branch") or "b0")
            orig_im = load_rgb(self.dir / root_b["final_image"]) if (root_b and root_b.get("final_image")) else base_im
            allow_ext = d.get("profile", "v2") == "v2"
            ed_arr, err = run_pixel_code(new_code, base_im, orig_image=orig_im, allow_extended=allow_ext, timeout=60)
            if ed_arr is None:
                raise RuntimeError(f"Code failed in sandbox: {err}")
            return self._store_ti2i_draft(
                parent_branch=d["parent_branch"],
                instruction=d["instruction"],
                summary=d["summary"],
                diagnosis=d["diagnosis"],
                code_plan=d["code_plan"],
                code=new_code,
                ti2i_cfg=d["ti2i_cfg"],
                src_prompt=d.get("src_prompt", ""),
                profile=d.get("profile", "v2"),
                base_im=base_im,
                ed_im=Image.fromarray(ed_arr),
                draft_id=draft_id,
            )
        parent = self.tree["branches"][d["parent_branch"]]
        frame = next(f for f in parent["frames"] if int(f["step"]) == int(d["edit_step"]))
        view_rgb = np.array(load_rgb(self.dir / frame["preview"]))
        ed_view, err = run_pixel_code(new_code, view_rgb, allow_extended=False, timeout=30)
        if ed_view is None:
            raise RuntimeError(f"Code failed in sandbox: {err}")
        if not change_mask(ed_view, view_rgb, 0).any():
            raise RuntimeError("Code ran cleanly but changed zero pixels.")
        return self._store_draft(
            parent_branch=d["parent_branch"],
            edit_step=d["edit_step"],
            reentry_step=d["reentry_step"],
            instruction=d["instruction"],
            summary=d["summary"],
            diagnosis=d["diagnosis"],
            code_plan=d["code_plan"],
            code=new_code,
            controls=d["controls"],
            view_rgb=view_rgb,
            ed_view=ed_view,
            draft_id=draft_id,
        )

    def _store_draft(
        self,
        parent_branch: str,
        edit_step: int,
        reentry_step: int,
        instruction: str,
        summary: str,
        diagnosis: str,
        code_plan: str,
        code: str,
        controls: dict,
        view_rgb: np.ndarray,
        ed_view: np.ndarray,
        draft_id: str | None = None,
    ) -> dict:
        did = draft_id or f"d_{uuid.uuid4().hex[:8]}"
        ddir = self.dir / "drafts" / did
        ddir.mkdir(parents=True, exist_ok=True)
        mpx = change_mask(ed_view, view_rgb, dilate_px=8)
        rel_draft = f"drafts/{did}/draft.png"
        rel_mask = f"drafts/{did}/mask.png"
        rel_overlay = f"drafts/{did}/overlay.png"
        save_png_atomic(ed_view, self.dir / rel_draft)
        save_png_atomic(mpx * 255, self.dir / rel_mask)
        save_png_atomic(outline_mask(ed_view, mpx, color=(0, 185, 110), px=3, gap=6), self.dir / rel_overlay)

        rec = dict(
            id=did,
            parent_branch=parent_branch,
            edit_step=int(edit_step),
            reentry_step=int(reentry_step),
            instruction=instruction,
            summary=summary,
            diagnosis=diagnosis,
            code_plan=code_plan,
            code=code,
            controls=dict(
                eps_mode=controls["eps_mode"],
                sde_steps=controls["sde_steps"],
                eta=controls["eta"],
                sde_region=controls["sde_region"],
                mask_frac=round(float(mpx.mean()), 5),
            ),
            draft_image=rel_draft,
            mask_image=rel_mask,
            overlay_image=rel_overlay,
        )
        with self._state_lock:
            self.tree["drafts"][did] = rec
            self.save()
        return rec

    def human_fork_denoise(
        self,
        parent_branch: str,
        edit_step: int,
        instruction: str,
        draft_id: str | None = None,
        code_override: str | None = None,
        reentry_step: int | None = None,
        eps_mode: str | None = None,
        sde_steps: int | None = None,
        eta: float | None = None,
        sde_region: str | None = None,
        progress: ProgressFn | None = None,
    ) -> dict:
        """Create a new Human-steered branch by drafting (if needed) and denoising from `reentry_step -> T`."""
        if draft_id and draft_id in self.tree["drafts"]:
            d = self.tree["drafts"][draft_id]
            if code_override is not None and code_override.strip() != d["code"].strip():
                d = self.human_rerun_code(draft_id, code_override)
        elif code_override and code_override.strip():
            parent = self.tree["branches"][parent_branch]
            frame = next(f for f in parent["frames"] if int(f["step"]) == int(edit_step))
            view_rgb = np.array(load_rgb(self.dir / frame["preview"]))
            ed_view, err = run_pixel_code(code_override, view_rgb, allow_extended=False, timeout=30)
            if ed_view is None:
                raise RuntimeError(f"Code failed in sandbox: {err}")
            d = self._store_draft(
                parent_branch=parent_branch,
                edit_step=edit_step,
                reentry_step=reentry_step or edit_step,
                instruction=instruction,
                summary=instruction[:48],
                diagnosis="Direct user-authored pixel code edit.",
                code_plan="",
                code=code_override,
                controls=dict(eps_mode=eps_mode or "fresh", sde_steps=sde_steps or 2, eta=eta or 0.4, sde_region=sde_region or "mask"),
                view_rgb=view_rgb,
                ed_view=ed_view,
            )
        else:
            d = self.human_draft(parent_branch, edit_step, instruction, progress=progress)

        controls = dict(d["controls"])
        if eps_mode in ("fresh", "reuse"):
            controls["eps_mode"] = eps_mode
        if sde_steps is not None:
            controls["sde_steps"] = max(0, min(5, int(sde_steps)))
        if eta is not None:
            controls["eta"] = max(0.0, min(0.8, float(eta)))
        if sde_region in ("mask", "global"):
            controls["sde_region"] = sde_region

        min_re = scaled_steps(int(self.tree["steps"]), [10])[0]
        r_step = d["reentry_step"] if reentry_step is None else max(min_re, min(int(edit_step), int(reentry_step)))
        ed_view = np.array(load_rgb(self.dir / d["draft_image"]))

        human_count = sum(1 for b in self.tree["branches"].values() if b["author"] == "human") + 1
        return self._fork_from_checkpoint(
            parent_id=d["parent_branch"],
            edit_step=d["edit_step"],
            reentry_step=r_step,
            ed_view=ed_view,
            code=d["code"],
            controls=controls,
            author="human",
            label=f"Human Branch {human_count}",
            short_summary=d["summary"] or instruction[:48],
            instruction=d["instruction"],
            diagnosis=d["diagnosis"],
            code_plan=d["code_plan"],
            progress=progress,
        )

    # -----------------------------------------------------------------------
    # 5. Live TI2I Trajectory Tree (Source -> AI Closed-Loop Rounds -> Human Prompt Forking)
    # -----------------------------------------------------------------------

    def _ti2i_backbone_key(self) -> str:
        bb = self.cfg.backbone.lower()
        return bb if bb in ("flux", "qwen", "longcat") else "flux"

    def init_ti2i_source(
        self,
        source_img: Image.Image,
        instruction: str,
        profile: str = "v2",
        seed: int | None = None,
        progress: ProgressFn | None = None,
    ) -> dict:
        """Initialize a new interactive TI2I session tree with root source branch `b0`."""
        from ..sandbox.region import gen_size
        from ..ti2i.prompts import TI2I_BACKBONE_PROFILES

        bb_key = self._ti2i_backbone_key()
        prof = TI2I_BACKBONE_PROFILES[bb_key]
        T = int(prof["steps"])
        src_rgb = source_img.convert("RGB")
        w_orig, h_orig = src_rgb.size
        H, W = gen_size(w_orig, h_orig)
        src_resized = src_rgb.resize((W, H), Image.Resampling.LANCZOS)
        seed_val = self.cfg.seed if seed is None else int(seed)
        sigmas = [round(1.0 - k / T, 4) for k in range(T + 1)]

        rel_src = "branches/b0/final.png"
        save_png_atomic(np.array(src_resized), self.dir / rel_src)
        save_png_atomic(np.array(src_resized), self.dir / "source.png")

        b0 = dict(
            id="b0",
            label="Source Image",
            short_summary="Original input image",
            author="source",
            parent_branch=None,
            edit_step=None,
            reentry_step=0,
            instruction=None,
            diagnosis="Original unedited input image.",
            code_plan=None,
            code=None,
            draft=None,
            draft_view=None,
            mask=None,
            mask_overlay=None,
            diff_vs_parent=None,
            controls=None,
            nfe=0,
            seconds=0.0,
            status="done",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            frames=[
                dict(step=0, sigma=1.0, preview=rel_src, full_preview=rel_src, has_latent=False),
                dict(step=T, sigma=0.0, preview=rel_src, full_preview=rel_src, has_latent=False),
            ],
            final_image=rel_src,
        )
        with self._state_lock:
            self.tree = dict(
                version="1.0",
                task="ti2i",
                profile=profile,
                prompt=instruction.strip(),
                src_prompt="",
                backbone=bb_key,
                height=H,
                width=W,
                steps=T,
                guidance=float(prof["cfg_default"]),
                seed=seed_val,
                sigmas=sigmas,
                interactive_steps=[0, T],
                film_steps=[0, T],
                root_branch="b0",
                selected_branch="b0",
                branches={"b0": b0},
                drafts={},
                updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            self.save()
        self._emit(progress, "branch_done", branch=b0)
        return b0

    def _store_ti2i_draft(
        self,
        parent_branch: str,
        instruction: str,
        summary: str,
        diagnosis: str,
        code_plan: str,
        code: str,
        ti2i_cfg: dict,
        src_prompt: str,
        profile: str,
        base_im: Image.Image,
        ed_im: Image.Image,
        draft_id: str | None = None,
    ) -> dict:
        from ..ti2i.renderer import resolve_region_state

        did = draft_id or f"d_{uuid.uuid4().hex[:8]}"
        ddir = self.dir / "drafts" / did
        ddir.mkdir(parents=True, exist_ok=True)
        W, H = base_im.size
        rstate = resolve_region_state(base_im, ed_im, ti2i_cfg, H, W, torch.device("cpu"))
        soft_px = rstate["soft_px"]
        m_u8 = (soft_px > 0.08).astype(np.uint8)
        ed_arr = np.array(ed_im.resize((W, H), Image.Resampling.LANCZOS))

        rel_draft = f"drafts/{did}/draft.png"
        rel_mask = f"drafts/{did}/mask.png"
        rel_overlay = f"drafts/{did}/overlay.png"
        save_png_atomic(ed_arr, self.dir / rel_draft)
        save_png_atomic(np.clip(np.rint(soft_px * 255.0), 0, 255).astype(np.uint8), self.dir / rel_mask)
        save_png_atomic(outline_mask(ed_arr, m_u8, color=(0, 185, 110), px=3, gap=6), self.dir / rel_overlay)

        rec = dict(
            id=did,
            task="ti2i",
            profile=profile,
            parent_branch=parent_branch,
            edit_step=int(ti2i_cfg.get("start_step", 12)),
            reentry_step=int(ti2i_cfg.get("start_step", 12)),
            instruction=instruction,
            summary=summary,
            diagnosis=diagnosis,
            code_plan=code_plan,
            code=code,
            src_prompt=src_prompt,
            ti2i_cfg=ti2i_cfg,
            controls=dict(
                mode=ti2i_cfg["mode"],
                start_step=ti2i_cfg["start_step"],
                lam=ti2i_cfg["lam"],
                tar_cfg=ti2i_cfg["tar_cfg"],
                beta=ti2i_cfg["beta"],
                region_mode=ti2i_cfg["region_mode"],
                mask_frac=round(float(m_u8.mean()), 5),
            ),
            draft_image=rel_draft,
            mask_image=rel_mask,
            overlay_image=rel_overlay,
        )
        with self._state_lock:
            self.tree["drafts"][did] = rec
            self.save()
        return rec

    def _ti2i_render_branch(
        self,
        parent_id: str,
        ti2i_cfg: dict,
        src_prompt: str,
        code: str,
        draft_im: Image.Image,
        author: str,
        label: str,
        short_summary: str,
        instruction: str,
        diagnosis: str,
        code_plan: str,
        seed_offset: int = 0,
        progress: ProgressFn | None = None,
    ) -> dict:
        from ..ti2i.prompts import TI2I_BACKBONE_PROFILES
        from ..ti2i.renderer import composite_output, compute_edit_metrics, render_unified_4knob, resolve_region_state

        bb_key = self._ti2i_backbone_key()
        prof = TI2I_BACKBONE_PROFILES[bb_key]
        T = int(self.tree.get("steps") or prof["steps"])
        src_cfg_val = float(prof["src_cfg"])
        parent = self.tree["branches"][parent_id]
        base_im = load_rgb(self.dir / parent["final_image"])
        W, H = base_im.size
        draft_rs = draft_im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

        bid = self._next_branch_id()
        bdir = self.dir / "branches" / bid
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "edit_image.py").write_text((code or "").rstrip() + "\n")

        self._emit(progress, "status", message=f"Rendering {label} ({ti2i_cfg['mode']}, s={ti2i_cfg['start_step']})...", step=0, total=T)
        t0 = time.time()
        mode = ti2i_cfg["mode"]
        if mode == "code_only":
            rstate = resolve_region_state(base_im, draft_rs, ti2i_cfg, H, W, torch.device("cpu"))
            soft_px = rstate["soft_px"]
            is_local = rstate["is_local"]
            mask_frac = round(float((soft_px > 0.08).mean()), 4)
            out_img = draft_rs.copy()
            nfe = 0
            sig = [round(1.0 - k / T, 4) for k in range(T + 1)]
        else:
            bb = self._ensure_backbone()
            rstate = resolve_region_state(base_im, draft_rs, ti2i_cfg, H, W, bb.device)
            soft_px = rstate["soft_px"]
            is_local = rstate["is_local"]
            m_lat = rstate["m_lat"]
            mask_frac = round(float(m_lat.mean()), 4)
            with self._gpu_lock:
                bb.set_size(H, W)
                sig = bb.sigmas(T)
                z_base = bb.encode(np.array(rstate["src_for_render"]))
                z_out = bb.encode(np.array(base_im))
                zdraft = bb.encode(np.array(draft_rs))
                cond_src = encode_text_lowvram(bb, src_prompt or "A realistic photograph.")
                cond_tar = encode_text_lowvram(bb, ti2i_cfg.get("tar_prompt") or instruction)
                seed_val = int(self.tree.get("seed", self.cfg.seed)) + seed_offset
                out_lat, nfe = render_unified_4knob(
                    bb,
                    z_base,
                    zdraft,
                    m_lat,
                    cond_src,
                    cond_tar,
                    sig,
                    seed_val,
                    ti2i_cfg,
                    is_local=is_local,
                    face_lam_lat=rstate["face_lam_lat"],
                    z_outside=z_out,
                    src_cfg=src_cfg_val,
                )
                decoded = Image.fromarray(bb.decode(out_lat))
            out_img = composite_output(base_im, decoded, ti2i_cfg["region_mode"], soft_px, rstate["fg_alpha"])
        render_sec = round(time.time() - t0, 2)

        rel_draft = f"branches/{bid}/draft.png"
        rel_mask = f"branches/{bid}/mask.png"
        rel_overlay = f"branches/{bid}/mask_overlay.png"
        rel_diff = f"branches/{bid}/diff_vs_parent.png"
        rel_final = f"branches/{bid}/final.png"

        d_arr = np.array(draft_rs)
        out_arr = np.array(out_img)
        m_u8 = (soft_px > 0.08).astype(np.uint8)
        save_png_atomic(d_arr, self.dir / rel_draft)
        save_png_atomic(np.clip(np.rint(soft_px * 255.0), 0, 255).astype(np.uint8), self.dir / rel_mask)
        save_png_atomic(outline_mask(d_arr, m_u8, color=(0, 185, 110), px=4, gap=8), self.dir / rel_overlay)
        save_png_atomic(change_heatmap(out_arr, np.array(base_im), gain=3.0), self.dir / rel_diff)
        save_png_atomic(out_arr, self.dir / rel_final)

        met = compute_edit_metrics(base_im, out_img, soft_px, is_local)
        start_step = int(ti2i_cfg.get("start_step", T // 3))
        edit_step = max(2, T - 4) if mode == "code_only" else max(2, min(T - 4, start_step))
        sig_at = float(sig[min(edit_step, len(sig) - 1)])

        branch = dict(
            id=bid,
            label=label,
            short_summary=short_summary,
            author=author,
            parent_branch=parent_id,
            edit_step=edit_step,
            edit_sigma=round(sig_at, 4),
            reentry_step=edit_step,
            reentry_sigma=round(sig_at, 4),
            instruction=instruction,
            diagnosis=diagnosis,
            code_plan=code_plan,
            code=code,
            draft=rel_draft,
            draft_view=rel_draft,
            mask=rel_mask,
            mask_overlay=rel_overlay,
            diff_vs_parent=rel_diff,
            controls=dict(
                mode=mode,
                start_step=start_step,
                lam=float(ti2i_cfg.get("lam", 0.3)),
                tar_cfg=float(ti2i_cfg.get("tar_cfg", prof["cfg_default"])),
                beta=float(ti2i_cfg.get("beta", 0.8)),
                region_mode=ti2i_cfg.get("region_mode", "draft_mask"),
                tar_prompt=ti2i_cfg.get("tar_prompt", ""),
                mask_frac=mask_frac,
            ),
            metrics=met,
            nfe=nfe,
            seconds=render_sec,
            status="done",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            frames=[dict(step=T, sigma=0.0, preview=rel_final, full_preview=rel_final, has_latent=False)],
            final_image=rel_final,
        )
        with self._state_lock:
            self.tree["sigmas"] = [round(float(s), 6) for s in sig]
            self.tree["branches"][bid] = branch
            self.tree["selected_branch"] = bid
            if src_prompt and not self.tree.get("src_prompt"):
                self.tree["src_prompt"] = src_prompt
            self.save()
        self._emit(progress, "branch_done", branch=branch)
        return branch

    def ti2i_human_draft(
        self,
        parent_branch: str,
        instruction: str,
        profile: str = "v2",
        progress: ProgressFn | None = None,
    ) -> dict:
        """Ask VLM to draft Python pixel code + 4-knob TI2I config for a human steering prompt on `parent_branch`."""
        from ..ti2i.prompts import PLAN_SCHEMA_V1, PLAN_SCHEMA_V2, build_plan_prompt, clamp_ti2i_config
        from ..vlm.client import call_vlm

        bb_key = self._ti2i_backbone_key()
        parent = self.tree["branches"][parent_branch]
        base_path = self.dir / parent["final_image"]
        base_im = load_rgb(base_path)
        w, h = base_im.size
        starter = (
            "# Identity starter — author `def edit_image(img):` from scratch if 2D code helps "
            "(set upgrade_initial_code=true).\ndef edit_image(img):\n    return img.copy()\n"
        )
        self._emit(progress, "status", message=f"Planning TI2I code & sampler for '{instruction[:42]}'...")
        plan_prompt = build_plan_prompt(instruction, (w, h), starter, 0.0, backbone=bb_key, profile=profile)
        schema = PLAN_SCHEMA_V2 if profile == "v2" else PLAN_SCHEMA_V1
        plan = call_vlm(
            plan_prompt,
            [base_path, base_path],
            schema,
            backend=self.cfg.vlm_backend,
            timeout=self.cfg.vlm_timeout,
            model=self.cfg.vlm_model,
            reasoning=self.cfg.vlm_reasoning,
            retries=self.cfg.vlm_retries,
            budget=self._budget,
            schema_name="studio_ti2i_plan",
        )
        ti2i_cfg = clamp_ti2i_config(plan, backbone=bb_key, profile=profile)
        if not ti2i_cfg["tar_prompt"]:
            ti2i_cfg["tar_prompt"] = instruction
        src_prompt = str(plan.get("src_prompt", "")).strip() or self.tree.get("src_prompt") or "A realistic photograph."

        code = starter
        ed_im = base_im.copy()
        if plan.get("upgrade_initial_code") and str(plan.get("new_code", "")).strip():
            cand_code = str(plan["new_code"])
            ed_arr, err = run_pixel_code(cand_code, base_im, orig_image=base_im, allow_extended=(profile == "v2"), timeout=60)
            if ed_arr is not None:
                code = cand_code
                ed_im = Image.fromarray(ed_arr)

        return self._store_ti2i_draft(
            parent_branch=parent_branch,
            instruction=instruction,
            summary=(str(plan.get("code_plan") or plan.get("plan_note") or instruction).split(".")[0])[:54],
            diagnosis=str(plan.get("plan_note", "")).strip(),
            code_plan=str(plan.get("code_plan", "")).strip(),
            code=code,
            ti2i_cfg=ti2i_cfg,
            src_prompt=src_prompt,
            profile=profile,
            base_im=base_im,
            ed_im=ed_im,
        )

    def ti2i_human_fork(
        self,
        parent_branch: str,
        instruction: str,
        draft_id: str | None = None,
        code_override: str | None = None,
        mode: str | None = None,
        start_step: int | None = None,
        lam: float | None = None,
        tar_cfg: float | None = None,
        beta: float | None = None,
        region_mode: str | None = None,
        tar_prompt: str | None = None,
        src_prompt: str | None = None,
        profile: str = "v2",
        progress: ProgressFn | None = None,
    ) -> dict:
        """Fork a new human-steered TI2I branch from `parent_branch` using `flowedit_fresh`, `unified_lambda`, or `code_only`."""
        from ..ti2i.prompts import clamp_ti2i_config

        bb_key = self._ti2i_backbone_key()
        parent = self.tree["branches"][parent_branch]
        base_im = load_rgb(self.dir / parent["final_image"])

        if draft_id and draft_id in self.tree["drafts"]:
            d = self.tree["drafts"][draft_id]
            if code_override is not None and code_override.strip() != d["code"].strip():
                d = self.human_rerun_code(draft_id, code_override)
        elif code_override and code_override.strip():
            ed_arr, err = run_pixel_code(code_override, base_im, orig_image=base_im, allow_extended=(profile == "v2"), timeout=60)
            if ed_arr is None:
                raise RuntimeError(f"Code failed in sandbox: {err}")
            raw_cfg = dict(
                mode=mode or "unified_lambda",
                region_mode=region_mode or "draft_mask",
                tar_prompt=tar_prompt or instruction,
            )
            if start_step is not None:
                raw_cfg["start_step"] = start_step
            if lam is not None:
                raw_cfg["lam"] = lam
            if tar_cfg is not None:
                raw_cfg["tar_cfg"] = tar_cfg
            if beta is not None:
                raw_cfg["beta"] = beta
            tcfg = clamp_ti2i_config(raw_cfg, backbone=bb_key, profile=profile)
            d = self._store_ti2i_draft(
                parent_branch=parent_branch,
                instruction=instruction,
                summary=instruction[:54],
                diagnosis="Direct user-authored pixel code edit.",
                code_plan="",
                code=code_override,
                ti2i_cfg=tcfg,
                src_prompt=src_prompt or self.tree.get("src_prompt") or "A realistic photograph.",
                profile=profile,
                base_im=base_im,
                ed_im=Image.fromarray(ed_arr),
            )
        else:
            d = self.ti2i_human_draft(parent_branch, instruction, profile=profile, progress=progress)

        merged = dict(d["ti2i_cfg"])
        if mode in ("flowedit_fresh", "unified_lambda", "code_only"):
            merged["mode"] = mode
        if start_step is not None:
            merged["start_step"] = int(start_step)
        if lam is not None:
            merged["lam"] = float(lam)
        if tar_cfg is not None:
            merged["tar_cfg"] = float(tar_cfg)
        if beta is not None:
            merged["beta"] = float(beta)
        if region_mode:
            merged["region_mode"] = region_mode
        if tar_prompt and tar_prompt.strip():
            merged["tar_prompt"] = tar_prompt.strip()
        final_cfg = clamp_ti2i_config(merged, backbone=bb_key, profile=profile)
        if not final_cfg["tar_prompt"]:
            final_cfg["tar_prompt"] = instruction

        draft_im = load_rgb(self.dir / d["draft_image"])
        human_count = sum(1 for b in self.tree["branches"].values() if b["author"] == "human") + 1
        mode_tag = "code_only" if final_cfg["mode"] == "code_only" else f"{final_cfg['mode']} · λ={final_cfg['lam']:.2f} · s{final_cfg['start_step']}"
        return self._ti2i_render_branch(
            parent_id=d["parent_branch"],
            ti2i_cfg=final_cfg,
            src_prompt=src_prompt or d.get("src_prompt") or "A realistic photograph.",
            code=d["code"],
            draft_im=draft_im,
            author="human",
            label=f"Human Branch {human_count}",
            short_summary=f"{d['summary'] or instruction[:36]} ({mode_tag})",
            instruction=instruction,
            diagnosis=d["diagnosis"],
            code_plan=d["code_plan"],
            seed_offset=len(self.tree["branches"]) * 13,
            progress=progress,
        )

    def ti2i_ai_takeover(
        self,
        parent_branch: str | None = None,
        rounds: int = 3,
        profile: str = "v2",
        progress: ProgressFn | None = None,
    ) -> list[dict]:
        """Run autonomous multi-round closed-loop TI2I refinement, adding each round live as a tree branch."""
        from ..ti2i.prompts import (
            FINAL_SELECT_SCHEMA,
            PLAN_SCHEMA_V1,
            PLAN_SCHEMA_V2,
            REVIEW_SCHEMA_V1,
            REVIEW_SCHEMA_V2,
            build_final_select_prompt,
            build_plan_prompt,
            build_review_prompt,
            clamp_ti2i_config,
        )
        from ..vlm.client import call_vlm

        bb_key = self._ti2i_backbone_key()
        root_id = parent_branch or self.tree.get("root_branch") or "b0"
        root_b = self.tree["branches"][root_id]
        source_path = self.dir / root_b["final_image"]
        source_im = load_rgb(source_path)
        w, h = source_im.size
        instruction = str(self.tree.get("prompt", "")).strip()
        if not instruction:
            raise RuntimeError("No edit instruction set on this TI2I session.")

        starter = (
            "# Identity starter — author `def edit_image(img):` from scratch if 2D code helps "
            "(set upgrade_initial_code=true).\ndef edit_image(img):\n    return img.copy()\n"
        )
        self._emit(progress, "status", message="AI Round-0 planner inspecting source image...")
        plan_prompt = build_plan_prompt(instruction, (w, h), starter, 0.0, backbone=bb_key, profile=profile)
        plan = call_vlm(
            plan_prompt,
            [source_path, source_path],
            PLAN_SCHEMA_V2 if profile == "v2" else PLAN_SCHEMA_V1,
            backend=self.cfg.vlm_backend,
            timeout=self.cfg.vlm_timeout,
            model=self.cfg.vlm_model,
            reasoning=self.cfg.vlm_reasoning,
            retries=self.cfg.vlm_retries,
            budget=self._budget,
            schema_name="studio_ti2i_ai_plan",
        )
        src_prompt = str(plan.get("src_prompt", "")).strip() or "A realistic photograph."
        cur_cfg = clamp_ti2i_config(plan, backbone=bb_key, profile=profile)
        if not cur_cfg["tar_prompt"]:
            cur_cfg["tar_prompt"] = instruction

        cur_code = starter
        cur_draft = source_im.copy()
        cur_action = "INIT_PLAN"
        if plan.get("upgrade_initial_code") and str(plan.get("new_code", "")).strip():
            ed_arr, _ = run_pixel_code(plan["new_code"], source_im, orig_image=source_im, allow_extended=(profile == "v2"), timeout=60)
            if ed_arr is not None:
                cur_code = str(plan["new_code"])
                cur_draft = Image.fromarray(ed_arr)
                cur_action = "INIT_UPGRADED_CODE"

        created: list[dict] = []
        rounds_hist: list[dict] = []
        cur_parent = root_id
        max_r = max(1, min(3, int(rounds)))

        for r_idx in range(1, max_r + 1):
            mode_tag = "code_only" if cur_cfg["mode"] == "code_only" else f"{cur_cfg['mode']} · λ={cur_cfg['lam']:.2f} · s{cur_cfg['start_step']}"
            chain_tag = f"Chain on R{r_idx - 1}" if cur_parent != root_id else f"Round {r_idx}"
            br = self._ti2i_render_branch(
                parent_id=cur_parent,
                ti2i_cfg=cur_cfg,
                src_prompt=src_prompt,
                code=cur_code,
                draft_im=cur_draft,
                author="ai",
                label=f"AI Round {r_idx}",
                short_summary=f"{chain_tag} ({mode_tag})",
                instruction=instruction,
                diagnosis=str(plan.get("plan_note", "")).strip() if r_idx == 1 else "",
                code_plan=cur_action,
                seed_offset=(r_idx - 1) * 7,
                progress=progress,
            )
            created.append(br)
            rounds_hist.append(dict(round=r_idx, action_taken=cur_action, config=cur_cfg))

            if r_idx < max_r:
                self._emit(progress, "status", message=f"AI Critic reviewing Round {r_idx}/{max_r}...")
                rev_prompt = build_review_prompt(
                    instruction,
                    src_prompt,
                    r_idx,
                    max_r,
                    (w, h),
                    float(br["controls"].get("mask_frac", 0.0)),
                    cur_cfg,
                    cur_code,
                    rounds_hist,
                    backbone=bb_key,
                    profile=profile,
                )
                rev = call_vlm(
                    rev_prompt,
                    [source_path, self.dir / br["draft"], self.dir / br["final_image"]],
                    REVIEW_SCHEMA_V2 if profile == "v2" else REVIEW_SCHEMA_V1,
                    backend=self.cfg.vlm_backend,
                    timeout=self.cfg.vlm_timeout,
                    model=self.cfg.vlm_model,
                    reasoning=self.cfg.vlm_reasoning,
                    retries=self.cfg.vlm_retries,
                    budget=self._budget,
                    schema_name="studio_ti2i_review",
                )
                with self._state_lock:
                    self.tree["branches"][br["id"]]["diagnosis"] = str(rev.get("diagnosis", "")).strip()
                    self.save()
                act = rev.get("action", "ACCEPT")
                if act == "ACCEPT":
                    with self._state_lock:
                        self.tree["branches"][br["id"]]["ai_accepted"] = True
                        self.tree["branches"][br["id"]]["winner"] = True
                        self.tree["selected_branch"] = br["id"]
                        self.save()
                    self._emit(progress, "ai_accept", branch_id=br["id"], diagnosis=rev.get("diagnosis", ""))
                    break

                next_cfg = clamp_ti2i_config(rev, backbone=bb_key, profile=profile)
                if not next_cfg["tar_prompt"]:
                    next_cfg["tar_prompt"] = cur_cfg["tar_prompt"]

                if act == "REVISE_CODE_AND_RERUN" and str(rev.get("new_code", "")).strip():
                    ed_arr, _ = run_pixel_code(rev["new_code"], source_im, orig_image=source_im, allow_extended=(profile == "v2"), timeout=60)
                    if ed_arr is not None:
                        cur_code = str(rev["new_code"])
                        cur_draft = Image.fromarray(ed_arr)
                        cur_parent = root_id
                        cur_action = "REVISE_CODE_AND_RERUN"
                    else:
                        cur_action = "TUNE_SAMPLER"
                elif act == "CHAIN_CODE_ON_OUTPUT" and str(rev.get("new_code", "")).strip():
                    prev_im = load_rgb(self.dir / br["final_image"])
                    ed_arr, _ = run_pixel_code(rev["new_code"], prev_im, orig_image=source_im, allow_extended=(profile == "v2"), timeout=60)
                    if ed_arr is not None:
                        cur_code = str(rev["new_code"])
                        cur_draft = Image.fromarray(ed_arr)
                        cur_parent = br["id"]
                        cur_action = "CHAIN_CODE_ON_OUTPUT"
                    else:
                        cur_action = "TUNE_SAMPLER"
                else:
                    cur_parent = root_id
                    cur_action = "TUNE_SAMPLER"
                cur_cfg = next_cfg
            elif len(created) > 1:
                self._emit(progress, "status", message="AI selecting best TI2I round...")
                sel_prompt = build_final_select_prompt(instruction, cur_cfg["region_mode"], rounds_hist)
                imgs = [source_path] + [self.dir / c["final_image"] for c in created]
                sel = call_vlm(
                    sel_prompt,
                    imgs,
                    FINAL_SELECT_SCHEMA,
                    backend=self.cfg.vlm_backend,
                    timeout=self.cfg.vlm_timeout,
                    model=self.cfg.vlm_model,
                    reasoning=self.cfg.vlm_reasoning,
                    retries=self.cfg.vlm_retries,
                    budget=self._budget,
                    schema_name="studio_ti2i_select",
                )
                best_idx = min(max(1, int(sel.get("best_round", len(created)))), len(created))
                win_id = created[best_idx - 1]["id"]
                with self._state_lock:
                    self.tree["selected_branch"] = win_id
                    self.tree["branches"][win_id]["winner"] = True
                    self.tree["branches"][win_id]["selection_reason"] = str(sel.get("reason", "")).strip()
                    self.save()
        return created


# ---------------------------------------------------------------------------
# Import existing CLI `trace.json` -> `tree.json` (Offline Explorer Adapter)
# ---------------------------------------------------------------------------


def import_t2i_trace_to_tree(case_dir: str | Path, out_dir: str | Path) -> Path:
    """Convert a completed `code-as-pixels t2i` (or E10 Arm A/B/C) case folder into a Studio `tree.json` session."""
    src = Path(case_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    trace = json.loads((src / "trace.json").read_text())

    T = int(trace.get("steps", 50))
    fsteps = trace.get("film_steps") or film_steps_for(T)
    sigmas = [round(1.0 - k / T, 4) for k in range(T + 1)]
    branches: dict[str, dict] = {}

    def _copy_if(src_p: Path, rel_dst: str) -> str | None:
        if not src_p.exists():
            return None
        target = dst / rel_dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, target)
        return rel_dst

    # Root branch b0
    b0_frames = []
    for k in fsteps:
        p = src / f"film_r1_step{k:02d}.png"
        if p.exists():
            rel = _copy_if(p, f"branches/b0/step{k:02d}.png")
            b0_frames.append(dict(step=k, sigma=sigmas[k], preview=rel, full_preview=rel, has_latent=False))
    plain_p = src / "plain.png"
    if not plain_p.exists():
        plain_p = src / f"film_r1_step{T:02d}.png"
    rel_b0_final = _copy_if(plain_p, "branches/b0/final.png") or _copy_if(src / "final.png", "branches/b0/final.png")
    b0_frames.append(dict(step=T, sigma=0.0, preview=rel_b0_final, full_preview=rel_b0_final, has_latent=False))
    branches["b0"] = dict(
        id="b0",
        label="Base Diffusion",
        short_summary="Plain ODE trajectory",
        author="base",
        parent_branch=None,
        edit_step=None,
        reentry_step=0,
        instruction=None,
        diagnosis=None,
        code_plan=None,
        code=None,
        draft=None,
        mask=None,
        mask_overlay=None,
        diff_vs_parent=None,
        controls=None,
        nfe=T,
        seconds=None,
        status="done",
        frames=b0_frames,
        final_image=rel_b0_final,
    )

    selected = "b0"
    parent_id = "b0"
    for h in trace.get("history", []):
        if h.get("action") != "EDIT" or not h.get("code_ok"):
            continue
        rnd = int(h.get("round", h.get("stop_idx", len(branches))))
        bid = f"b{len(branches)}"
        tag = f"round{rnd}" if (src / f"round{rnd}_draft.png").exists() else f"stop{rnd}"
        e = int(h.get("applied_edit_step", h.get("step", fsteps[0])))
        r = int(h.get("applied_reentry_step", e))

        rel_draft = _copy_if(src / f"{tag}_draft.png", f"branches/{bid}/draft.png")
        rel_mask = _copy_if(src / f"{tag}_mask.png", f"branches/{bid}/mask.png")
        rel_final = _copy_if(src / f"round{rnd}_final.png", f"branches/{bid}/final.png") or _copy_if(
            src / "final.png", f"branches/{bid}/final.png"
        )

        rel_overlay = None
        if rel_draft and rel_mask:
            d_arr = np.array(load_rgb(dst / rel_draft))
            m_arr = (np.array(Image.open(dst / rel_mask).convert("L")) > 127).astype(np.uint8)
            rel_overlay = f"branches/{bid}/mask_overlay.png"
            save_png_atomic(outline_mask(d_arr, m_arr, color=(0, 185, 110), px=4, gap=8), dst / rel_overlay)

        rel_diff = None
        if rel_final and branches[parent_id]["final_image"]:
            a = np.array(load_rgb(dst / rel_final))
            b = np.array(load_rgb(dst / branches[parent_id]["final_image"]))
            if a.shape == b.shape:
                rel_diff = f"branches/{bid}/diff_vs_parent.png"
                save_png_atomic(change_heatmap(a, b, gain=3.0), dst / rel_diff)

        frames = []
        if rnd == 1:
            for k in fsteps:
                p = src / f"film_r2_step{k:02d}.png"
                if p.exists():
                    rel = _copy_if(p, f"branches/{bid}/step{k:02d}.png")
                    frames.append(dict(step=k, sigma=sigmas[k], preview=rel, full_preview=rel, has_latent=False))
        frames.append(dict(step=T, sigma=0.0, preview=rel_final, full_preview=rel_final, has_latent=False))

        diag = str(h.get("diagnosis", "")).strip()
        plan = str(h.get("code_plan", "")).strip()
        branches[bid] = dict(
            id=bid,
            label=f"AI Round {rnd}",
            short_summary=(plan or diag or f"Edit at step {e}").split(".")[0][:54],
            author="ai",
            parent_branch=parent_id,
            edit_step=e,
            edit_sigma=sigmas[e],
            reentry_step=r,
            reentry_sigma=sigmas[r],
            instruction=None,
            diagnosis=diag,
            code_plan=plan,
            code=str(h.get("code", "")),
            draft=rel_draft,
            draft_view=rel_draft,
            mask=rel_mask,
            mask_overlay=rel_overlay,
            diff_vs_parent=rel_diff,
            controls=dict(
                eps_mode=h.get("eps_mode", "fresh"),
                sde_steps=h.get("sde_steps", 0),
                eta=h.get("eta", 0.0),
                sde_region=h.get("sde_region", "mask"),
                mask_frac=h.get("mask_frac", 0.0),
            ),
            nfe=T - r,
            seconds=None,
            status="done",
            frames=frames,
            final_image=rel_final,
        )
        parent_id = bid
        selected = bid

    tree = dict(
        version="1.0",
        task="t2i",
        prompt=trace.get("prompt", ""),
        backbone=trace.get("backbone", "flux"),
        height=1024,
        width=1024,
        steps=T,
        guidance=3.5,
        seed=trace.get("seed", 42),
        sigmas=sigmas,
        interactive_steps=fsteps,
        film_steps=fsteps,
        root_branch="b0",
        selected_branch=selected,
        branches=branches,
        drafts={},
        updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_tree = dst / "tree.json"
    write_json_atomic(tree, out_tree)
    return out_tree


def import_ti2i_trace_to_tree(trace_dir: str | Path, out_dir: str | Path) -> Path:
    """Import an existing TI2I case folder (`trace.json`, `source.png`, `roundK/...`) into a `tree.json` session."""
    src = Path(trace_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    trace = json.loads((src / "trace.json").read_text())

    def _copy_if(src_p: Path, rel_dst: str) -> str | None:
        if not src_p.exists():
            return None
        target = dst / rel_dst
        target.parent.mkdir(parents=True, exist_ok=True)
        if src_p.resolve() != target.resolve():
            shutil.copy2(src_p, target)
        return rel_dst

    res = trace.get("resolution") or [1024, 1024]
    H, W = (int(res[0]), int(res[1])) if isinstance(res, list) and len(res) == 2 else (1024, 1024)
    backbone = str(
        trace.get("backbone")
        or ("longcat" if "longcat" in str(src).lower() else ("qwen" if "qwen" in str(src).lower() else "flux"))
    )
    if backbone == "h3":
        T = int(trace.get("steps") or 6)
        sigmas = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.232, 0.0] if T == 6 else [round(1.0 - k / T, 4) for k in range(T + 1)]
    else:
        T = int(trace.get("steps") or (40 if backbone in ("qwen", "longcat") else 28))
        sigmas = [round(1.0 - k / T, 4) for k in range(T + 1)]

    rel_src = _copy_if(src / "source.png", "branches/b0/final.png")
    if rel_src is None:
        raise FileNotFoundError(f"No source.png found in TI2I trace dir {src}")

    branches: dict[str, dict] = {}
    branches["b0"] = dict(
        id="b0",
        label="Source Image",
        short_summary="Original input image",
        author="source",
        parent_branch=None,
        edit_step=None,
        reentry_step=0,
        instruction=None,
        diagnosis="Original unedited input photo.",
        code_plan=None,
        code=None,
        draft=None,
        draft_view=None,
        mask=None,
        mask_overlay=None,
        diff_vs_parent=None,
        controls=None,
        nfe=0,
        seconds=0.0,
        status="done",
        frames=[
            dict(step=0, sigma=1.0, preview=rel_src, full_preview=rel_src, has_latent=False),
            dict(step=T, sigma=0.0, preview=rel_src, full_preview=rel_src, has_latent=False),
        ],
        final_image=rel_src,
    )

    rounds = trace.get("rounds") or []
    sel_round = int(trace.get("selected_round") or (len(rounds) if rounds else 0))
    selected = "b0"
    prev_bid = "b0"

    for rinfo in rounds:
        rnd = int(rinfo.get("round", len(branches)))
        rdir = src / f"round{rnd}"
        if not rdir.exists():
            continue
        bid = f"b{rnd}"
        action = str(rinfo.get("action_taken", "INIT_PLAN"))
        parent_id = prev_bid if ("CHAIN" in action.upper() and prev_bid in branches) else "b0"

        cfg_d = rinfo.get("config") or {}
        if not cfg_d and (rdir / "config.json").exists():
            cfg_d = json.loads((rdir / "config.json").read_text())
        mode = str(cfg_d.get("mode", "unified_lambda"))
        lam = float(cfg_d.get("lam", 0.3))
        start_step = int(cfg_d.get("start_step", T // 3))
        tar_cfg = float(cfg_d.get("tar_cfg", 5.5))
        # Position fork cleanly along the [0..T] rail
        lo_s, hi_s = (1, max(1, T - 1)) if T <= 10 else (2, T - 4)
        if mode == "code_only":
            edit_step = hi_s
        else:
            edit_step = max(lo_s, min(hi_s, start_step))

        rel_draft = _copy_if(rdir / "draft.png", f"branches/{bid}/draft.png")
        rel_mask = _copy_if(rdir / "mask.png", f"branches/{bid}/mask.png")
        rel_final = _copy_if(rdir / "output.png", f"branches/{bid}/final.png")
        if rel_final is None:
            continue

        rel_overlay = None
        if rel_draft and rel_mask:
            d_arr = np.array(load_rgb(dst / rel_draft))
            m_im = Image.open(dst / rel_mask).convert("L")
            if m_im.size != (d_arr.shape[1], d_arr.shape[0]):
                m_im = m_im.resize((d_arr.shape[1], d_arr.shape[0]), Image.Resampling.NEAREST)
            m_arr = (np.array(m_im) > 127).astype(np.uint8)
            rel_overlay = f"branches/{bid}/mask_overlay.png"
            save_png_atomic(outline_mask(d_arr, m_arr, color=(0, 185, 110), px=4, gap=8), dst / rel_overlay)

        rel_diff = None
        parent_fin_rel = branches[parent_id]["final_image"]
        if rel_final and parent_fin_rel:
            a = np.array(load_rgb(dst / rel_final))
            b_im = load_rgb(dst / parent_fin_rel)
            if b_im.size != (a.shape[1], a.shape[0]):
                b_im = b_im.resize((a.shape[1], a.shape[0]), Image.Resampling.LANCZOS)
            rel_diff = f"branches/{bid}/diff_vs_parent.png"
            save_png_atomic(change_heatmap(a, np.array(b_im), gain=3.0), dst / rel_diff)

        code_text = ""
        if (rdir / "edit_image.py").exists():
            code_text = (rdir / "edit_image.py").read_text()
        elif isinstance(rinfo.get("code"), str):
            code_text = rinfo["code"]

        review = rinfo.get("review") or {}
        diag = str(review.get("diagnosis", "")).strip() or str(trace.get("final_reason", "")).strip()
        mode_tag = "code_only" if mode == "code_only" else f"{mode} · λ={lam:.2f} · s{start_step}"
        chain_tag = "Chain on R" + str(rnd - 1) if parent_id != "b0" else f"Round {rnd}"
        short_summary = f"{chain_tag} ({mode_tag})"

        is_win = rnd == sel_round
        branches[bid] = dict(
            id=bid,
            label=f"Round {rnd}",
            short_summary=short_summary,
            author="ai",
            parent_branch=parent_id,
            edit_step=edit_step,
            edit_sigma=sigmas[edit_step],
            reentry_step=edit_step,
            reentry_sigma=sigmas[edit_step],
            instruction=str(trace.get("instruction", "")),
            diagnosis=diag,
            code_plan=action,
            code=code_text,
            draft=rel_draft,
            draft_view=rel_draft,
            mask=rel_mask,
            mask_overlay=rel_overlay,
            diff_vs_parent=rel_diff,
            controls=dict(
                mode=mode,
                start_step=start_step,
                lam=lam,
                tar_cfg=tar_cfg,
                mask_frac=round(float(rinfo.get("mask_fraction", 0.0)), 4),
            ),
            nfe=int(rinfo.get("nfe", 0) or 0),
            seconds=round(float(rinfo.get("render_seconds", 0.0) or 0.0), 2),
            status="done",
            winner=True if is_win else None,
            frames=[
                dict(step=T, sigma=0.0, preview=rel_final, full_preview=rel_final, has_latent=False),
            ],
            final_image=rel_final,
        )
        prev_bid = bid
        if is_win:
            selected = bid

    if selected == "b0" and len(branches) > 1:
        selected = f"b{len(branches) - 1}"
        branches[selected]["winner"] = True

    tree = dict(
        version="1.0",
        task="ti2i",
        category=str(trace.get("task", "")),
        prompt=str(trace.get("instruction", "")),
        backbone=backbone,
        height=H,
        width=W,
        steps=T,
        guidance=3.5,
        seed=42,
        sigmas=sigmas,
        interactive_steps=[0, T],
        film_steps=[0, T],
        root_branch="b0",
        selected_branch=selected,
        branches=branches,
        drafts={},
        updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_tree = dst / "tree.json"
    write_json_atomic(tree, out_tree)
    return out_tree


# ---------------------------------------------------------------------------
# Standalone Self-Contained HTML Exporter (Zero-Server Offline & Blog Widget)
# ---------------------------------------------------------------------------


def _embed_single_tree(sdir: Path) -> dict:
    tree = json.loads((sdir / "tree.json").read_text())

    def _embed(rel_path: str | None) -> str | None:
        if not rel_path:
            return None
        p = sdir / rel_path
        if not p.exists():
            return None
        if rel_path in cache:
            return cache[rel_path]
        # Photos go in as JPEG (about a tenth of the PNG); masks and other non-RGB images stay lossless.
        with Image.open(p) as im:
            if im.mode == "RGB":
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=88)
                uri = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
            else:
                uri = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
        cache[rel_path] = uri
        return uri

    cache: dict[str, str] = {}
    embedded = json.loads(json.dumps(tree))
    embedded["drafts"] = {}
    for b in embedded["branches"].values():
        for k in ("draft", "draft_view", "mask", "mask_overlay", "diff_vs_parent", "final_image"):
            b[k] = _embed(b.get(k))
        for f in b.get("frames", []):
            # One size per step keeps the file small; the full-size picture is the branch's final image.
            f["preview"] = _embed(f.get("preview") or f.get("full_preview"))
            f["full_preview"] = f["preview"]
            f["has_latent"] = False
    return embedded


def export_standalone_html(session_dir: str | Path, out_html: str | Path) -> Path:
    """Bundle a single `tree.json` session OR a multi-case gallery directory into one self-contained offline HTML file."""
    sdir = Path(session_dir)
    static_dir = Path(__file__).resolve().parents[1] / "studio" / "static"
    html = (static_dir / "index.html").read_text()
    css = (static_dir / "styles.css").read_text()
    js = (static_dir / "app.js").read_text()

    if (sdir / "tree.json").exists():
        embedded = _embed_single_tree(sdir)
        boot_script = f"<script>window.__CAP_STATIC_TREE__ = {json.dumps(embedded)};</script>"
    else:
        case_dirs = sorted([d for d in sdir.iterdir() if d.is_dir() and (d / "tree.json").exists()])
        if not case_dirs:
            raise FileNotFoundError(f"No tree.json found in {sdir} or its subdirectories.")
        gallery = {d.name: _embed_single_tree(d) for d in case_dirs}
        boot_script = f"<script>window.__CAP_STATIC_GALLERY__ = {json.dumps(gallery)};</script>"

    html = html.replace('<link rel="stylesheet" href="styles.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<script src="app.js" defer></script>', f"{boot_script}\n<script>\n{js}\n</script>")

    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html)
    return out_p
