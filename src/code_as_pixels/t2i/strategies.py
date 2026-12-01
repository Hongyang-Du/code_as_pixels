"""T2I programmatic trajectory control strategies: Filmstrip Rewind (flagship), Adaptive, and Multi-Proposal."""

from __future__ import annotations

import threading
from pathlib import Path

from ..utils.io import save_png_atomic, write_json_atomic
from ..utils.viz import build_contact_sheet
from ..vlm.budget import Budget
from .engine import (
    CHECKS_PROMPT,
    EDIT_RULES_PROMPT,
    FRESH_SEED_BASE,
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
    next_anchors_for,
    query_vlm,
    reentry_anchors_for,
    run_t2i_code,
    scaled_steps,
    to_view,
)

# ---------------------------------------------------------------------------
# Shared Filmstrip Helpers (Filmstrip Rewind + Multi-Proposal)
# ---------------------------------------------------------------------------

FILM_SCHEMA_EDIT_PROPS = {
    "edit_step": {"type": "integer"},
    "reentry_step": {"type": "integer"},
    "eps_mode": {"type": "string", "enum": ["fresh", "reuse"]},
    "sde_steps": {"type": "integer"},
    "eta": {"type": "number"},
    "sde_region": {"type": "string", "enum": ["mask", "global"]},
    "code_plan": {"type": "string"},
    "code": {"type": "string"},
}

FILMSTRIP_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "action": {"type": "string", "enum": ["EDIT", "ACCEPT_AND_FINISH"]},
        **FILM_SCHEMA_EDIT_PROPS,
    },
    "required": ["diagnosis", "action", *FILM_SCHEMA_EDIT_PROPS.keys()],
    "additionalProperties": False,
}

FILMSTRIP_INTRO = """You are a precise visual trajectory controller and image retoucher inside a flow-matching text-to-image generator ({T} denoising steps).
You see a FILMSTRIP of one generation trajectory: denoised previews (x0_hat = x_t - sigma * v) at several steps, and the final image. Early previews look soft or incomplete; later ones resolve lighting and texture. You can rewind the trajectory to any cached preview step, edit that preview's pixels, and let the generator re-denoise from there."""

FILMSTRIP_CONTROL = """Judge the FINAL image (the last attachment) against the prompt.
- ACCEPT_AND_FINISH: the final image ALREADY satisfies every prompt requirement; keep it.
- EDIT: choose `edit_step` (one of {edit_steps}: the step whose preview you edit; your code receives that step's preview), `reentry_step` (0 = re-enter at edit_step, or a step from {min_re} to edit_step), the re-entry controls, and Python `def edit_image(img): ...`.
Timing guidance: earlier steps (higher sigma) are best for missing objects, wrong counts, layout and relative positions; later steps for color/attribute binding and small omissions. Pick the step whose preview gives the clearest, most fixable starting point.
Edits used so far: {edits}/{max_edits}.
When `action` is `"ACCEPT_AND_FINISH"`, set `code` and `code_plan` to `""`, `edit_step=0`, `reentry_step=0`, `eps_mode="fresh"`, `sde_steps=0`, `eta=0.0`, `sde_region="mask"`."""


def _film_text(sig: list[float], T: int, frames: list[dict]) -> str:
    lines = []
    for n, f in enumerate(frames):
        if f["step"] == T:
            lines.append(f"  image{n}.png = FINAL image (step {T}/{T}, fully denoised)")
        else:
            lines.append(
                f"  image{n}.png = preview x0_hat at step {f['step']}/{T} "
                f"(sigma={sig[f['step']]:.4f}, steps remaining={T - f['step']})"
            )
    return "Attached images, in order:\n" + "\n".join(lines)


def _resolve_branch_steps(raw: dict, edit_steps: list[int], min_re: int) -> tuple[int, int, list[str]]:
    notes: list[str] = []
    e = int(raw.get("edit_step", 0) or 0)
    if e not in edit_steps:
        e2 = min(edit_steps, key=lambda a: abs(a - e))
        notes.append(f"edit_step {e} invalid -> {e2}")
        e = e2
    r = int(raw.get("reentry_step", 0) or 0)
    if r == 0:
        r = e
    elif not (min_re <= r <= e):
        r2 = max(min_re, min(e, r))
        notes.append(f"reentry_step {r} invalid -> {r2}")
        r = r2
    return e, r, notes


def _plain_filmstrip_pass(ctx: dict, case_dir: Path, cfg: T2IConfig, gpu_lock: threading.Lock):
    bb, sig, T, vel = ctx["bb"], ctx["sig"], ctx["T"], ctx["vel"]
    fsteps = film_steps_for(T)
    with gpu_lock:
        xf, _, caps = euler_sample(bb, vel, ctx["noise"].clone(), sig, T, 0, capture=fsteps)
        final = bb.decode(xf)
        frames: list[dict] = []
        for k in fsteps:
            x_k, v_k = caps[k]
            full, view = decode_preview(bb, x_k, v_k, sig[k], view_size=cfg.view_size)
            p = case_dir / f"film_r1_step{k:02d}.png"
            save_png_atomic(view, p)
            frames.append(dict(step=k, x=x_k, v=v_k, full=full, view=view, path=p))
    fv = to_view(final, view_size=cfg.view_size)
    p = case_dir / f"film_r1_step{T:02d}.png"
    save_png_atomic(fv, p)
    frames.append(dict(step=T, x=xf, v=None, full=final, view=fv, path=p))
    return final, frames


def _execute_filmstrip_branch(
    ctx: dict,
    frame: dict,
    k_re: int,
    dec: dict,
    ed_view,
    case_dir: Path,
    tag: str,
    fresh_seed: int,
    sde_seed: int,
    gpu_lock: threading.Lock,
    capture: list[int] = (),
):
    bb, sig, T, vel = ctx["bb"], ctx["sig"], ctx["T"], ctx["vel"]
    with gpu_lock:
        x, m_lat, mpx, ed_full = apply_masked_reentry(
            bb, sig, frame["x"], frame["v"], frame["step"], k_re,
            frame["full"], frame["view"], ed_view, dec["eps_mode"], fresh_seed,
        )
        save_png_atomic(ed_full, case_dir / f"{tag}_draft.png")
        save_png_atomic(mpx * 255, case_dir / f"{tag}_mask.png")
        xf, _, caps = euler_sample(
            bb, vel, x, sig, T, k_re, sde=make_sde_tuple(dec, m_lat, sde_seed), capture=capture
        )
        final = bb.decode(xf)
    return final, xf, caps, round(float(mpx.mean()), 5)


# ---------------------------------------------------------------------------
# Strategy 1: Filmstrip Rewind Gallery (Flagship Arm B)
# ---------------------------------------------------------------------------


def run_filmstrip(
    cfg: T2IConfig,
    ctx: dict,
    case_key: str,
    prompt_idx: int,
    sample_idx: int,
    prompt_text: str,
    case_dir: Path,
    gpu_lock: threading.Lock,
    budget: Budget | None = None,
) -> tuple[dict, dict[str, object]]:
    """2-round multi-snapshot rewind gallery. Returns `(trace_dict, images_dict)`."""
    bb, sig, T = ctx["bb"], ctx["sig"], ctx["T"]
    fsteps = film_steps_for(T)
    min_re = scaled_steps(T, [10])[0]
    jo = 1_000_000 * sample_idx

    tel = dict(vlm_calls=0, vlm_sec=0.0)
    plain, frames = _plain_filmstrip_pass(ctx, case_dir, cfg, gpu_lock)
    save_png_atomic(plain, case_dir / "plain.png")

    panels = [(f"film step {f['step']}", f["view"]) for f in frames]
    history: list[dict] = []
    edits = 0
    r1 = r2 = plain

    for rnd in (1, 2):
        edit_frames = [f for f in frames if f["step"] < T]
        if rnd == 2 and (edits == 0 or not edit_frames):
            if edits and not edit_frames:
                history.append(
                    dict(round=2, action="NOT_POSSIBLE", diagnosis="no cached snapshot after the round-1 re-entry step")
                )
            break

        edit_steps = [f["step"] for f in edit_frames]
        hist_str = "\n".join(
            f"  - round {h['round']}: action={h['action']}, edit_step={h.get('applied_edit_step')}, "
            f"reentry_step={h.get('applied_reentry_step')}, code_ok={h.get('code_ok')}, diagnosis={h['diagnosis']}"
            for h in history
        )
        ctl = FILMSTRIP_CONTROL.format(
            edit_steps=", ".join(map(str, edit_steps)),
            min_re=min_re,
            edits=edits,
            max_edits=cfg.max_edits,
        )
        vlm_prompt = (
            f"{FILMSTRIP_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
            f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
            f"CURRENT STATE:\n- Target PROMPT: {prompt_text}\n"
            f"- Preview image size: {frames[0]['view'].shape[1]}x{frames[0]['view'].shape[0]} pixels\n"
            f"{_film_text(sig, T, frames)}\n- Prior rounds:\n{hist_str or '  (none yet)'}\n\n"
            "Inspect the attached images carefully and return JSON matching the schema."
        )
        raw = query_vlm(
            cfg,
            vlm_prompt,
            [f["path"] for f in frames],
            FILMSTRIP_SCHEMA,
            tel,
            budget=budget,
            stream_log_path=case_dir / f"codex_round{rnd}",
        )
        write_json_atomic(raw, case_dir / f"round{rnd}_decision.json")
        action = raw.get("action") if raw.get("action") in ("EDIT", "ACCEPT_AND_FINISH") else "ACCEPT_AND_FINISH"
        dec = dict(diagnosis=str(raw.get("diagnosis", "")).strip(), action=action, **clamp_common_controls(raw))
        rec = dict(
            round=rnd,
            code_ok=None,
            raw_edit_step=raw.get("edit_step"),
            raw_reentry_step=raw.get("reentry_step"),
            **dec,
        )
        if action == "ACCEPT_AND_FINISH":
            history.append(rec)
            print(f"[t2i:{case_key}] round {rnd} -> ACCEPT_AND_FINISH", flush=True)
            break

        e, r, notes = _resolve_branch_steps(raw, edit_steps, min_re)
        fr = next(f for f in edit_frames if f["step"] == e)
        ed_view, code, err = run_t2i_code(
            cfg,
            dec["code"],
            fr["view"],
            fr["path"],
            prompt_text,
            tel,
            budget=budget,
            stream_log_path=case_dir / f"codex_round{rnd}_codefix",
        )
        rec.update(code=code, code_ok=ed_view is not None, applied_edit_step=e, applied_reentry_step=r, clamp_notes=notes)
        if code.strip():
            (case_dir / f"round{rnd}_edit_image.py").write_text(code.rstrip() + "\n")
        if ed_view is None:
            rec["code_error"] = err
            history.append(rec)
            print(f"[t2i:{case_key}] round {rnd} -> EDIT code failed ({err[:100]}), keeping previous image", flush=True)
            break

        cap = [s for s in fsteps if s > r]
        final, xf, caps, mfrac = _execute_filmstrip_branch(
            ctx,
            fr,
            r,
            dec,
            ed_view,
            case_dir,
            f"round{rnd}",
            FRESH_SEED_BASE + 100 * prompt_idx + 10 + rnd + jo,
            SDE_SEED_BASE + 100 * prompt_idx + 10 + rnd + jo,
            gpu_lock=gpu_lock,
            capture=cap,
        )
        edits += 1
        rec.update(mask_frac=mfrac, applied_edit_sigma=round(sig[e], 5), applied_reentry_sigma=round(sig[r], 5))
        history.append(rec)
        save_png_atomic(final, case_dir / f"round{rnd}_final.png")
        panels.append((f"R{rnd} draft (edit {e}, re {r})", ed_view))
        print(
            f"[t2i:{case_key}] round {rnd} -> EDIT edit_step={e} re={r} mask={mfrac:.3f} "
            f"eps={dec['eps_mode']} sde={dec['sde_steps']}@{dec['eta']}",
            flush=True,
        )
        if rnd == 1:
            r1 = r2 = final
            frames = []
            with gpu_lock:
                for s in cap:
                    x_k, v_k = caps[s]
                    full, view = decode_preview(bb, x_k, v_k, sig[s], view_size=cfg.view_size)
                    p = case_dir / f"film_r2_step{s:02d}.png"
                    save_png_atomic(view, p)
                    frames.append(dict(step=s, x=x_k, v=v_k, full=full, view=view, path=p))
            fv = to_view(final, view_size=cfg.view_size)
            p = case_dir / f"film_r2_step{T:02d}.png"
            save_png_atomic(fv, p)
            frames.append(dict(step=T, x=xf, v=None, full=final, view=fv, path=p))
            panels.append(("Round 1 final", final))
        else:
            r2 = final
            panels.append(("Round 2 final", final))

    save_png_atomic(r2, case_dir / "final.png")
    if cfg.save_contact_sheet:
        build_contact_sheet(
            [("Plain", plain)] + panels[:9] + [(f"Final ({edits} edits)", r2)],
            f"{case_key} | {prompt_text}",
            case_dir / "contact_sheet.png",
            cell=384,
        )
    trace = dict(
        task="t2i",
        strategy="filmstrip",
        backbone=cfg.backbone,
        steps=T,
        film_steps=fsteps,
        edits=edits,
        history=history,
        tel=tel,
    )
    return trace, dict(plain=plain, round1=r1, final=r2)


# ---------------------------------------------------------------------------
# Strategy 2: Online Adaptive Multi-Stop Controller (Arm A)
# ---------------------------------------------------------------------------

ADAPTIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "action": {"type": "string", "enum": ["EDIT", "SKIP", "ACCEPT_AND_FINISH"]},
        "reentry_step": {"type": "integer"},
        "next_stop_step": {"type": "integer"},
        "eps_mode": {"type": "string", "enum": ["fresh", "reuse"]},
        "sde_steps": {"type": "integer"},
        "eta": {"type": "number"},
        "sde_region": {"type": "string", "enum": ["mask", "global"]},
        "code_plan": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": [
        "diagnosis",
        "action",
        "reentry_step",
        "next_stop_step",
        "eps_mode",
        "sde_steps",
        "eta",
        "sde_region",
        "code_plan",
        "code",
    ],
    "additionalProperties": False,
}

ADAPTIVE_INTRO = """You are a precise visual trajectory controller and image retoucher inside a flow-matching text-to-image generator ({T} denoising steps).
You are inspecting an intermediate PREVIEW (x0_hat = x_t - sigma * v) at a checkpoint along a single generation trajectory. Early previews look soft or incomplete; later checkpoints resolve lighting and texture. You decide what to do now AND when to look again."""

ADAPTIVE_CONTROL = """Choose one of three actions:
- ACCEPT_AND_FINISH: the preview ALREADY satisfies every prompt requirement reliably; finish denoising cleanly without further checkpoints.
- SKIP: do not edit now; continue denoising and look again at `next_stop_step`.
- EDIT: write Python `def edit_image(img): ...` that fixes the preview pixels now, choose `reentry_step`, and choose `next_stop_step`.

Fields:
- `reentry_step` (only used when action is EDIT): 0 = re-enter at this checkpoint's own step, or one of {allowed_re} (each <= the current step).
- `next_stop_step`: 0 = finish to step {T} after this decision, or one of {allowed_next}, strictly after the step the trajectory continues from. Checkpoints left after this one: {stops_left}; edits left: {edits_left}.

When `action` is `"SKIP"` or `"ACCEPT_AND_FINISH"`, set `code` and `code_plan` to `""`, `eps_mode="fresh"`, `reentry_step=0`, `sde_steps=0`, `eta=0.0`, `sde_region="mask"`; for ACCEPT_AND_FINISH also `next_stop_step=0`."""


def run_adaptive(
    cfg: T2IConfig,
    ctx: dict,
    case_key: str,
    prompt_idx: int,
    sample_idx: int,
    prompt_text: str,
    case_dir: Path,
    gpu_lock: threading.Lock,
    budget: Budget | None = None,
) -> tuple[dict, dict[str, object]]:
    """Online single-pass adaptive mid-trajectory controller (max 3 stops, max_edits edits)."""
    bb, sig, T, vel = ctx["bb"], ctx["sig"], ctx["T"], ctx["vel"]
    re_anchors = reentry_anchors_for(T)
    nxt_anchors = next_anchors_for(T)
    stop1 = scaled_steps(T, [18])[0]
    max_stops = 3
    jo = 1_000_000 * sample_idx

    tel = dict(vlm_calls=0, vlm_sec=0.0)
    x, cur, first_v, pending = ctx["noise"].clone(), 0, None, None
    plain = None
    history: list[dict] = []
    panels: list[tuple[str, object]] = []
    edits = stops = 0
    nxt = stop1

    while nxt and stops < max_stops and edits < cfg.max_edits:
        k = nxt
        with gpu_lock:
            x_k, v_k, _ = euler_sample(bb, vel, x, sig, T, cur, first_v=first_v, stop_at=k, sde=pending)
            full, view = decode_preview(bb, x_k, v_k, sig[k], view_size=cfg.view_size)
        if pending and pending[0] > k - cur:
            pending = (pending[0] - (k - cur),) + tuple(pending[1:])
        else:
            pending = None
        stops += 1
        vp = case_dir / f"stop{stops}_view.png"
        save_png_atomic(full, case_dir / f"stop{stops}_preview.png")
        save_png_atomic(view, vp)
        panels.append((f"Stop {stops} (step {k})", view))

        allowed_re = [a for a in re_anchors if a < k]
        allowed_next = [a for a in nxt_anchors if a > min([k] + allowed_re)]
        hist_str = (
            "\n".join(
                f"  - checkpoint at step {h['step']}: action={h['action']}, code_ok={h.get('code_ok')}, "
                f"reentry_step={h.get('applied_reentry_step')}, next_stop_step={h.get('applied_next_stop')}, "
                f"diagnosis={h['diagnosis']}"
                for h in history
            )
            or "  (none yet)"
        )
        ctl = ADAPTIVE_CONTROL.format(
            T=T,
            allowed_re=", ".join(map(str, allowed_re)) or "(none)",
            allowed_next=", ".join(map(str, allowed_next)),
            stops_left=max_stops - stops,
            edits_left=cfg.max_edits - edits,
        )
        vlm_prompt = (
            f"{ADAPTIVE_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
            f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
            f"CURRENT CHECKPOINT STATE:\n- Target PROMPT: {prompt_text}\n"
            f"- Preview image size: {view.shape[1]}x{view.shape[0]} pixels\n"
            f"- Current checkpoint: step {k}/{T}, sigma={sig[k]:.4f}, steps remaining={T - k}\n"
            f"- Edits used so far: {edits}/{cfg.max_edits}\n- Prior checkpoint history:\n{hist_str}\n\n"
            "Inspect the attached preview image carefully and return JSON matching the schema."
        )
        raw = query_vlm(
            cfg,
            vlm_prompt,
            [vp],
            ADAPTIVE_SCHEMA,
            tel,
            budget=budget,
            stream_log_path=case_dir / f"codex_stop{stops}",
        )
        write_json_atomic(raw, case_dir / f"stop{stops}_decision.json")
        action = raw.get("action") if raw.get("action") in ("EDIT", "SKIP", "ACCEPT_AND_FINISH") else "SKIP"
        dec = dict(diagnosis=str(raw.get("diagnosis", "")).strip(), action=action, **clamp_common_controls(raw))
        rec = dict(stop_idx=stops, step=k, sigma=round(sig[k], 5), code_ok=None, **dec)

        if action == "ACCEPT_AND_FINISH":
            rec.update(applied_next_stop=0)
            history.append(rec)
            x, cur, first_v = x_k, k, v_k
            print(f"[t2i:{case_key}] stop {stops} step {k} -> ACCEPT_AND_FINISH", flush=True)
            break

        ed_view = None
        if action == "EDIT":
            ed_view, code, err = run_t2i_code(
                cfg,
                dec["code"],
                view,
                vp,
                prompt_text,
                tel,
                budget=budget,
                stream_log_path=case_dir / f"codex_stop{stops}_codefix",
            )
            rec["code"] = code
            rec["code_ok"] = ed_view is not None
            if code.strip():
                (case_dir / f"stop{stops}_edit_image.py").write_text(code.rstrip() + "\n")
            if ed_view is None:
                rec["code_error"] = err

        notes: list[str] = []
        k_re = None
        if ed_view is not None:
            r_raw = int(raw.get("reentry_step", 0) or 0)
            if r_raw in (0, k):
                k_re = k
            elif r_raw in re_anchors and r_raw < k:
                k_re = r_raw
            else:
                valid = [a for a in re_anchors if a < k] + [k]
                k_re = min(valid, key=lambda a: abs(a - r_raw))
                notes.append(f"reentry_step {r_raw} invalid -> {k_re}")
        base = k_re if ed_view is not None else k
        n_raw = int(raw.get("next_stop_step", 0) or 0)
        valid_n = [a for a in nxt_anchors if a > base]
        if n_raw == 0:
            nxt = 0
        elif n_raw in valid_n:
            nxt = n_raw
        else:
            nxt = min(valid_n) if valid_n else 0
            notes.append(f"next_stop_step {n_raw} invalid -> {nxt}")
        rec.update(applied_reentry_step=k_re, applied_next_stop=nxt, clamp_notes=notes)

        if ed_view is None:
            history.append(rec)
            x, cur, first_v = x_k, k, v_k
            print(f"[t2i:{case_key}] stop {stops} step {k} -> SKIP next={nxt}", flush=True)
            continue

        with gpu_lock:
            if plain is None:
                xp, _, _ = euler_sample(bb, vel, x_k, sig, T, k, first_v=v_k)
                plain = bb.decode(xp)
            x, m_lat, mpx, ed_full = apply_masked_reentry(
                bb, sig, x_k, v_k, k, k_re, full, view, ed_view, dec["eps_mode"],
                FRESH_SEED_BASE + 100 * prompt_idx + stops + jo,
            )
        save_png_atomic(ed_full, case_dir / f"stop{stops}_draft.png")
        save_png_atomic(mpx * 255, case_dir / f"stop{stops}_mask.png")
        pending = make_sde_tuple(dec, m_lat, SDE_SEED_BASE + 100 * prompt_idx + stops + jo)
        cur, first_v = k_re, None
        edits += 1
        rec.update(mask_frac=round(float(mpx.mean()), 5), applied_reentry_sigma=round(sig[k_re], 5))
        history.append(rec)
        panels.append((f"Draft {stops} (re {k_re}, {dec['eps_mode']})", ed_view))
        print(f"[t2i:{case_key}] stop {stops} step {k} -> EDIT re={k_re} next={nxt} mask={rec['mask_frac']:.3f}", flush=True)

    with gpu_lock:
        xf, _, _ = euler_sample(bb, vel, x, sig, T, cur, first_v=first_v, sde=pending)
        final = bb.decode(xf)
    if plain is None:
        plain = final

    save_png_atomic(plain, case_dir / "plain.png")
    save_png_atomic(final, case_dir / "final.png")
    if cfg.save_contact_sheet:
        build_contact_sheet(
            [("Plain", plain)] + panels + [(f"Final ({edits} edits)", final)],
            f"{case_key} | {prompt_text}",
            case_dir / "contact_sheet.png",
            cell=384,
        )
    trace = dict(
        task="t2i",
        strategy="adaptive",
        backbone=cfg.backbone,
        steps=T,
        edits=edits,
        stops=stops,
        history=history,
        tel=tel,
    )
    return trace, dict(plain=plain, final=final)


# ---------------------------------------------------------------------------
# Strategy 3: Multi-Proposal Parallel Branching (Arm C)
# ---------------------------------------------------------------------------

PROPOSAL_ITEM = {
    "type": "object",
    "properties": {"strategy_label": {"type": "string"}, **FILM_SCHEMA_EDIT_PROPS},
    "required": ["strategy_label", *FILM_SCHEMA_EDIT_PROPS.keys()],
    "additionalProperties": False,
}

PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "action": {"type": "string", "enum": ["PROPOSE", "ACCEPT_AND_FINISH"]},
        "proposals": {"type": "array", "items": PROPOSAL_ITEM},
    },
    "required": ["diagnosis", "action", "proposals"],
    "additionalProperties": False,
}

SELECT_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "best_idx": {"type": "integer"}},
    "required": ["reason", "best_idx"],
    "additionalProperties": False,
}

PROPOSAL_CONTROL = """Judge the FINAL image (the last attachment) against the prompt.
- ACCEPT_AND_FINISH: the final image ALREADY satisfies every prompt requirement; keep it (return `proposals` = []).
- PROPOSE: return exactly 3 proposals that DIFFER meaningfully in strategy, layout, or noise budget while matching the actual error type (e.g. if adding brand-new 3D objects or fixing counts/layout, ALL proposals that draw new objects MUST re-enter at high noise `sigma >= 0.80` / `reentry_step <= 20` — vary their layout, edit step, or noise budget `step 10..20` rather than forcing late-step clipart or blurry cutouts; only use mid/late re-entry for recoloring, attribute swaps, or small clean removals). Each proposal has `strategy_label`, `edit_step` (one of {edit_steps}), `reentry_step` (0 = re-enter at edit_step, or {min_re}..edit_step), re-entry controls, `code_plan`, and Python `def edit_image(img): ...`."""

SELECT_PROMPT = """You are judging text-to-image results for the PROMPT below. {checks}

Attached images: image0.png is the unedited result; image1.png..image{n}.png are repaired candidates of the same generation.
Pick the ONE image that satisfies the most prompt requirements (objects, counts, attributes, spatial relations), and among equally faithful images the one with fewer visual artifacts. Return `best_idx` (0..{n}) and a short `reason`.

PROMPT: {prompt}"""


def run_multi_proposal(
    cfg: T2IConfig,
    ctx: dict,
    case_key: str,
    prompt_idx: int,
    sample_idx: int,
    prompt_text: str,
    case_dir: Path,
    gpu_lock: threading.Lock,
    budget: Budget | None = None,
) -> tuple[dict, dict[str, object]]:
    """Multi-proposal branching: propose 3 distinct rewind repairs from the filmstrip, render each, and pick the best."""
    sig, T = ctx["sig"], ctx["T"]
    min_re = scaled_steps(T, [10])[0]
    jo = 1_000_000 * sample_idx
    tel = dict(vlm_calls=0, vlm_sec=0.0)

    plain, frames = _plain_filmstrip_pass(ctx, case_dir, cfg, gpu_lock)
    save_png_atomic(plain, case_dir / "plain.png")
    edit_frames = frames[:-1]
    edit_steps = [f["step"] for f in edit_frames]

    ctl = PROPOSAL_CONTROL.format(edit_steps=", ".join(map(str, edit_steps)), min_re=min_re)
    vlm_prompt = (
        f"{FILMSTRIP_INTRO.format(T=T)}\n\n{CHECKS_PROMPT}\n\n{ctl}\n\n"
        f"{EDIT_RULES_PROMPT}\n{REENTRY_HELP_TEXT}\n\n{anchor_table(sig, T)}\n\n"
        f"CURRENT STATE:\n- Target PROMPT: {prompt_text}\n"
        f"- Preview image size: {frames[0]['view'].shape[1]}x{frames[0]['view'].shape[0]} pixels\n"
        f"{_film_text(sig, T, frames)}\n\nInspect the attached images carefully and return JSON matching the schema."
    )
    raw = query_vlm(
        cfg,
        vlm_prompt,
        [f["path"] for f in frames],
        PROPOSAL_SCHEMA,
        tel,
        budget=budget,
        stream_log_path=case_dir / "codex_propose",
    )
    write_json_atomic(raw, case_dir / "proposal_decision.json")
    action = raw.get("action") if raw.get("action") in ("PROPOSE", "ACCEPT_AND_FINISH") else "ACCEPT_AND_FINISH"
    props = list(raw.get("proposals") or [])[:3] if action == "PROPOSE" else []

    cands, recs = [], []
    for n, pr in enumerate(props, start=1):
        dec = dict(strategy_label=str(pr.get("strategy_label", "")), **clamp_common_controls(pr))
        e, r, notes = _resolve_branch_steps(pr, edit_steps, min_re)
        fr = next(f for f in edit_frames if f["step"] == e)
        ed_view, code, err = run_t2i_code(
            cfg,
            dec["code"],
            fr["view"],
            fr["path"],
            prompt_text,
            tel,
            budget=budget,
            stream_log_path=case_dir / f"codex_cand{n}_codefix",
        )
        rec = dict(
            cand=n,
            raw_edit_step=pr.get("edit_step"),
            raw_reentry_step=pr.get("reentry_step"),
            applied_edit_step=e,
            applied_reentry_step=r,
            clamp_notes=notes,
            code_ok=ed_view is not None,
            **dec,
        )
        rec["code"] = code
        if code.strip():
            (case_dir / f"cand{n}_edit_image.py").write_text(code.rstrip() + "\n")
        if ed_view is None:
            rec["code_error"] = err
            recs.append(rec)
            continue
        final, _, _, mfrac = _execute_filmstrip_branch(
            ctx,
            fr,
            r,
            dec,
            ed_view,
            case_dir,
            f"cand{n}",
            FRESH_SEED_BASE + 100 * prompt_idx + 20 + n + jo,
            SDE_SEED_BASE + 100 * prompt_idx + 20 + n + jo,
            gpu_lock=gpu_lock,
        )
        save_png_atomic(final, case_dir / f"cand{n}_final.png")
        rec["mask_frac"] = mfrac
        recs.append(rec)
        cands.append((n, final, ed_view))

    chosen, sel = plain, None
    if cands:
        paths = [frames[-1]["path"]]
        for n, final, _ in cands:
            p = case_dir / f"cand{n}_final_view.png"
            save_png_atomic(to_view(final, view_size=cfg.view_size), p)
            paths.append(p)
        sel_prompt = SELECT_PROMPT.format(checks=CHECKS_PROMPT, n=len(cands), prompt=prompt_text)
        sel = query_vlm(
            cfg,
            sel_prompt,
            paths,
            SELECT_SCHEMA,
            tel,
            budget=budget,
            stream_log_path=case_dir / "codex_select",
        )
        write_json_atomic(sel, case_dir / "selection_decision.json")
        b = int(sel.get("best_idx", 0) or 0)
        b = b if 0 <= b <= len(cands) else 0
        sel["applied_best_idx"] = b
        sel["applied_best_cand"] = cands[b - 1][0] if b else 0
        chosen = cands[b - 1][1] if b else plain

    save_png_atomic(chosen, case_dir / "final.png")
    if cfg.save_contact_sheet:
        panels = (
            [("Plain", plain)]
            + [(f"cand{n} draft", ev) for n, _, ev in cands]
            + [(f"cand{n}", f) for n, f, _ in cands]
            + [("Selected", chosen)]
        )
        build_contact_sheet(panels, f"{case_key} | {prompt_text}", case_dir / "contact_sheet.png", cell=384)

    trace = dict(
        task="t2i",
        strategy="multi-proposal",
        backbone=cfg.backbone,
        steps=T,
        edits=len(cands),
        action=action,
        n_proposals=len(props),
        proposals=recs,
        selection=sel,
        diagnosis=str(raw.get("diagnosis", "")),
        tel=tel,
    )
    return trace, dict(plain=plain, final=chosen)


STRATEGIES = {
    "filmstrip": run_filmstrip,
    "adaptive": run_adaptive,
    "multi-proposal": run_multi_proposal,
}
