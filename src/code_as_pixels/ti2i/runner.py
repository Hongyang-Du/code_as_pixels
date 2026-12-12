"""Single-image and batch-manifest closed-loop TI2I image editing runners."""

from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..backbones import create_backbone, encode_text_lowvram, offload_heavy_text_encoders
from ..sandbox import semantic_masks as smc
from ..sandbox.region import adaptive_edit_region, gen_size
from ..sandbox.runner import run_pixel_code
from ..utils.io import compose_multi_image, write_json_atomic
from ..utils.viz import build_contact_sheet
from ..vlm.budget import Budget, BudgetExceeded
from ..vlm.client import CodexToolUse, call_vlm
from .prompts import (
    CODE_FIX_SCHEMA,
    FINAL_SELECT_SCHEMA,
    TI2I_BACKBONE_PROFILES,
    TI2IConfig,
    active_plan_schema,
    active_review_schema,
    build_final_select_prompt,
    build_plan_prompt,
    build_review_prompt,
    build_seed_select_prompt,
    clamp_ti2i_config,
    seed_select_schema,
)
from .renderer import (
    composite_output,
    compute_edit_metrics,
    generate_style_reference,
    render_unified_4knob,
    resolve_region_state,
)


def _execute_ti2i_code(
    code: str,
    base_img: Image.Image,
    instruction: str,
    cfg: TI2IConfig,
    budget: Budget | None = None,
    orig_img: Image.Image | None = None,
    stream_log_path: Path | None = None,
) -> tuple[Image.Image | None, str, str]:
    allow_ext = cfg.profile == "v2"
    arr, err = run_pixel_code(code, base_img, orig_image=orig_img, allow_extended=allow_ext, timeout=120)
    if arr is not None:
        return Image.fromarray(arr), code, ""

    w, h = base_img.size
    orig_note = " Global `ORIG_IMG` (original source RGB PIL image) is pre-loaded." if orig_img is not None else ""
    extra = ", skimage, scipy, style_filters as sf" if allow_ext else ""
    fix_prompt = (
        f"Your Python image editing script failed inside our AST sandbox.\n"
        f"Edit instruction: {instruction}\n"
        f"Image size: width={w}, height={h} (PIL.Image RGB input; must return PIL.Image RGB of exact same size).{orig_note}\n"
        f"Allowed imports ONLY: PIL (Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps), numpy as np, cv2, math, colorsys, random{extra}.\n"
        f"No file I/O, no open/eval/exec.\n\nERROR:\n{err}\n\nBROKEN CODE:\n```python\n{code}\n```\n\n"
        f"Return JSON with `fixed_code` containing the complete working `def edit_image(img): ...` function."
    )
    try:
        fixed = call_vlm(
            fix_prompt,
            [],
            CODE_FIX_SCHEMA,
            backend=cfg.vlm_backend,
            timeout=cfg.vlm_timeout,
            model=cfg.vlm_model,
            reasoning=cfg.vlm_reasoning,
            retries=cfg.vlm_retries,
            budget=budget,
            stream_log_path=stream_log_path,
            schema_name="ti2i_code_fix",
        )
        fc = str(fixed["fixed_code"])
        arr2, err2 = run_pixel_code(fc, base_img, orig_image=orig_img, allow_extended=allow_ext, timeout=120)
        if arr2 is not None:
            return Image.fromarray(arr2), fc, f"fixed after error: {err[:160]}"
        return None, fc, f"retry failed: {err2}"
    except (BudgetExceeded, CodexToolUse):
        raise
    except Exception as e:
        return None, code, f"initial err={err}; fix err={e}"


def official_output_path(out_root: Path, benchmark: str, task: str, cid: str, model_name: str) -> Path:
    base = out_root / "official_outputs"
    if benchmark == "gedit_v1":
        return base / "gedit_v1" / model_name / "fullset" / task / "en" / f"{cid}.png"
    if benchmark == "imgedit_basic":
        return base / "imgedit_basic" / model_name / f"{cid}.png"
    if benchmark == "gedit_v2":
        return base / "gedit_v2" / model_name / f"{cid}.png"
    if benchmark == "risebench_pp":
        return base / "risebench_pp" / model_name / "images" / task / f"{cid}.png"
    return base / benchmark / model_name / f"{cid}.png"


def _run_single_case(
    cfg: TI2IConfig,
    bb,
    rec: dict,
    case_dir: Path,
    gpu_lock: threading.Lock,
    budget: Budget | None = None,
    official_dest: Path | None = None,
    force: bool = False,
) -> dict:
    t_case0 = time.time()
    key = rec["case"]
    cid = rec["cid"]
    instruction = rec["instruction"]
    case_dir.mkdir(parents=True, exist_ok=True)

    if (case_dir / "trace.json").exists() and (case_dir / "final.png").exists() and not force:
        print(f"[ti2i] SKIP_COMPLETE {key}", flush=True)
        return json.loads((case_dir / "trace.json").read_text())

    source_paths = rec.get("source_paths") or ([rec["source_path"]] if rec.get("source_path") else [])
    if not source_paths:
        raise ValueError(f"Record {key!r} has no source_path(s).")
    source_orig = compose_multi_image(source_paths)
    w_orig, h_orig = source_orig.size
    if cfg.backbone == "h3":
        H, W = gen_size(w_orig, h_orig, mult=32, area=2048 * 2048)
    else:
        H, W = gen_size(w_orig, h_orig)
    src = source_orig.resize((W, H), Image.Resampling.LANCZOS)
    src.save(case_dir / "source.png")

    # Initial code draft (optional warm start from manifest, or clean identity start)
    cur_code = rec.get("code", "")
    if cur_code.strip():
        init_draft_native, cur_code, _ = _execute_ti2i_code(
            cur_code, source_orig, instruction, cfg, budget=budget, stream_log_path=case_dir / "codex_init_fix"
        )
        if init_draft_native is None:
            init_draft_native = source_orig.copy()
    else:
        cur_code = (
            "# Identity starter — author `def edit_image(img):` from scratch if 2D code helps "
            "(set upgrade_initial_code=true).\ndef edit_image(img):\n    return img.copy()\n"
        )
        init_draft_native = source_orig.copy()

    init_draft = init_draft_native.resize((W, H), Image.Resampling.LANCZOS)
    init_draft.save(case_dir / "initial_draft.png")
    init_mask = adaptive_edit_region(source_orig, init_draft_native, H, W)
    init_mask_frac = float(init_mask.mean())

    prof = TI2I_BACKBONE_PROFILES[cfg.backbone]
    n_steps = int(cfg.steps) or int(prof["steps"])
    src_cfg_val = float(prof["src_cfg"])
    plan_schema = active_plan_schema(cfg.backbone, cfg.profile)
    review_schema = active_review_schema(cfg.backbone, cfg.profile)

    # Round-0 Visual Planner
    plan_prompt = build_plan_prompt(
        instruction, (w_orig, h_orig), cur_code, init_mask_frac, backbone=cfg.backbone, profile=cfg.profile
    )
    (case_dir / "plan_prompt.txt").write_text(plan_prompt)
    t_plan0 = time.time()
    plan = call_vlm(
        plan_prompt,
        [case_dir / "source.png", case_dir / "initial_draft.png"],
        plan_schema,
        backend=cfg.vlm_backend,
        timeout=cfg.vlm_timeout,
        model=cfg.vlm_model,
        reasoning=cfg.vlm_reasoning,
        retries=cfg.vlm_retries,
        budget=budget,
        stream_log_path=case_dir / "codex_plan",
        schema_name="ti2i_plan",
    )
    plan["vlm_seconds"] = round(time.time() - t_plan0, 2)
    write_json_atomic(plan, case_dir / "plan_response.json")

    src_prompt = plan["src_prompt"].strip() or "A realistic photograph."
    cur_cfg = clamp_ti2i_config(plan, backbone=cfg.backbone, profile=cfg.profile)
    if cfg.prompt_mode == "fixed_instruction" or not cur_cfg["tar_prompt"]:
        cur_cfg["tar_prompt"] = instruction

    print(
        f"[ti2i:{key}] PLAN ({plan['vlm_seconds']}s) bb={cfg.backbone} region={cur_cfg['region_mode']} "
        f"mode={cur_cfg['mode']} s={cur_cfg['start_step']} lam={cur_cfg['lam']} cfg={cur_cfg['tar_cfg']} "
        f"beta={cur_cfg['beta']} upgrade_code={plan['upgrade_initial_code']}",
        flush=True,
    )

    cur_draft_native = init_draft_native
    cur_action_taken = "INIT_PLAN"
    if plan.get("upgrade_initial_code") and plan.get("new_code", "").strip():
        up_native, used_code, note = _execute_ti2i_code(
            plan["new_code"], source_orig, instruction, cfg, budget=budget, stream_log_path=case_dir / "codex_init_upgrade_fix"
        )
        if up_native is not None:
            cur_code = used_code
            cur_draft_native = up_native
            cur_action_taken = "INIT_UPGRADED_CODE"
        else:
            print(f"[ti2i:{key}] WARN init code failed: {note[:140]}", flush=True)

    # Optional v2 zero-VGG Cholesky style-reference palette transfer (not used on native-ref H3)
    seed = zlib.crc32(cid.encode())
    if (
        cfg.backbone != "h3"
        and cfg.profile == "v2"
        and cfg.enable_style_ref_color
        and plan.get("use_style_ref_color")
        and plan.get("style_ref_prompt", "").strip()
        and cur_cfg["region_mode"] == "global"
    ):
        with gpu_lock:
            ref_im = generate_style_reference(bb, plan["style_ref_prompt"].strip(), H, W, seed + 991)
        ref_im.save(case_dir / "style_ref.png")
        cur_draft_native = smc.cholesky_color_transfer(cur_draft_native, ref_im, strength=0.65)

    cur_draft = cur_draft_native.resize((W, H), Image.Resampling.LANCZOS)
    with gpu_lock:
        bb.set_size(H, W)
        zsrc_orig = bb.encode(np.array(src))
        sig = bb.sigmas(n_steps)
        cond_src = None if cfg.backbone == "h3" else encode_text_lowvram(bb, src_prompt)

    cur_base_z = zsrc_orig
    rounds_trace: list[dict] = []
    panels: list[tuple[str, object]] = [("Source", src)]
    selected_round = 1
    final_verdict = "partial"
    final_reason = ""

    for r_idx in range(1, cfg.max_rounds + 1):
        r_dir = case_dir / f"round{r_idx}"
        r_dir.mkdir(parents=True, exist_ok=True)
        (r_dir / "edit_image.py").write_text(cur_code.rstrip() + "\n")
        cur_draft.save(r_dir / "draft.png")

        # Hard H3 Fix #1 guardrail: never pair global Dual-Reference (start_step=0, beta>0.05) with region_mode="global"
        if (
            cfg.backbone == "h3"
            and cur_cfg["mode"] != "code_only"
            and cur_cfg["start_step"] == 0
            and cur_cfg["beta"] > 0.05
            and cur_cfg["region_mode"] == "global"
        ):
            cand_m = adaptive_edit_region(source_orig, cur_draft_native, H, W)
            cand_frac = float(cand_m.mean())
            if 0.002 < cand_frac < 0.85:
                cur_cfg = dict(cur_cfg, region_mode="draft_mask")
                print(
                    f"[ti2i:{key}] H3_GUARD R{r_idx}: dual_ref[global] -> dual_ref[draft_mask] (frac={cand_frac:.3f})",
                    flush=True,
                )
            else:
                cur_cfg = dict(cur_cfg, beta=0.0)
                print(
                    f"[ti2i:{key}] H3_GUARD R{r_idx}: dual_ref[global] -> native_H3 beta=0.0 (frac={cand_frac:.3f})",
                    flush=True,
                )

        sr = int(getattr(bb, "spatial_ratio", 8))
        rstate = resolve_region_state(source_orig, cur_draft_native, cur_cfg, H, W, bb.device, spatial_ratio=sr)
        is_local = rstate["is_local"]
        soft_px = rstate["soft_px"]
        m_lat = rstate["m_lat"]
        Image.fromarray(np.clip(np.rint(soft_px * 255.0), 0, 255).astype(np.uint8)).save(r_dir / "mask.png")
        write_json_atomic(dict(action_taken=cur_action_taken, **cur_cfg), r_dir / "config.json")

        k_run = max(1, int(cfg.best_of_k))
        selected_seed_idx = 1
        if cur_cfg["mode"] == "code_only":
            out_img = cur_draft.copy()
            nfe = 0
            render_sec = 0.0
            k_run = 1
        else:
            with gpu_lock:
                t_ren0 = time.time()
                bb.set_size(H, W)
                z_base = (
                    bb.encode(np.array(rstate["src_for_render"]))
                    if cur_cfg["region_mode"] == "bg_only_keep_person"
                    else cur_base_z
                )
                zdraft = bb.encode(np.array(cur_draft))
                r_seed = seed + (r_idx - 1) * 7
                if cfg.backbone == "h3":
                    ref_imgs = (
                        [source_orig, cur_draft_native]
                        if (cur_cfg["start_step"] == 0 and cur_cfg["beta"] > 0.05)
                        else [source_orig]
                    )
                    cond_tar = bb.encode_edit_cond(cur_cfg["tar_prompt"], ref_imgs, seed=r_seed)
                else:
                    cond_tar = encode_text_lowvram(bb, cur_cfg["tar_prompt"])
                cands_imgs: list[Image.Image] = []
                nfe = 0
                for ki in range(k_run):
                    out_lat, nfe_i = render_unified_4knob(
                        bb,
                        z_base,
                        zdraft,
                        m_lat,
                        cond_src,
                        cond_tar,
                        sig,
                        r_seed + ki * 101,
                        cur_cfg,
                        is_local=is_local,
                        face_lam_lat=rstate["face_lam_lat"],
                        z_outside=zsrc_orig,
                        src_cfg=src_cfg_val,
                    )
                    nfe += nfe_i
                    decoded_i = Image.fromarray(bb.decode(out_lat))
                    cands_imgs.append(
                        composite_output(src, decoded_i, cur_cfg["region_mode"], soft_px, rstate["fg_alpha"])
                    )
                render_sec = round(time.time() - t_ren0, 2)

            if len(cands_imgs) == 1:
                out_img = cands_imgs[0]
            else:
                cand_paths: list[Path] = []
                for ki, cim in enumerate(cands_imgs):
                    cp = r_dir / f"cand_{ki + 1}.png"
                    cim.save(cp)
                    cand_paths.append(cp)
                try:
                    seed_sel = call_vlm(
                        build_seed_select_prompt(instruction, len(cand_paths)),
                        [case_dir / "source.png"] + cand_paths,
                        seed_select_schema(len(cand_paths)),
                        backend=cfg.vlm_backend,
                        timeout=cfg.vlm_timeout,
                        model=cfg.vlm_model,
                        reasoning="low",
                        retries=cfg.vlm_retries,
                        budget=budget,
                        stream_log_path=r_dir / "codex_seed_select",
                        schema_name="ti2i_seed_select",
                    )
                    win_idx = min(max(1, int(seed_sel["best_round"])), len(cands_imgs)) - 1
                    selected_seed_idx = win_idx + 1
                    print(
                        f"[ti2i:{key}] BEST_OF_K R{r_idx}: picked cand {selected_seed_idx}/{len(cands_imgs)} "
                        f"({str(seed_sel.get('reason', ''))[:80]})",
                        flush=True,
                    )
                except (BudgetExceeded, CodexToolUse):
                    raise
                except Exception as e:
                    print(f"[ti2i:{key}] WARN best_of_k selector failed R{r_idx}: {e}; fallback cand 1", flush=True)
                    win_idx = 0
                    selected_seed_idx = 1
                finally:
                    for cp in cand_paths:
                        try:
                            cp.unlink()
                        except Exception:
                            pass
                out_img = cands_imgs[win_idx]

        out_img.save(r_dir / "output.png")
        met = compute_edit_metrics(src, out_img, soft_px, is_local)
        write_json_atomic(dict(nfe=nfe, render_seconds=render_sec, **met), r_dir / "metrics.json")

        round_rec = dict(
            round=r_idx,
            action_taken=cur_action_taken,
            region_mode=cur_cfg["region_mode"],
            config=cur_cfg,
            nfe=nfe,
            render_seconds=render_sec,
            metrics=met,
            mask_fraction=round(float(m_lat.mean()), 4),
            best_of_k=k_run,
            selected_seed_index=selected_seed_idx,
        )
        rounds_trace.append(round_rec)
        panels.append((f"R{r_idx} Draft ({cur_action_taken[:14]})", cur_draft))
        panels.append((f"R{r_idx} Out ({cur_cfg['mode']}, s{cur_cfg['start_step']})", out_img))
        print(
            f"[ti2i:{key}] R{r_idx} ({cur_action_taken}) mode={cur_cfg['mode']} s={cur_cfg['start_step']} "
            f"lam={cur_cfg['lam']} cfg={cur_cfg['tar_cfg']} b={cur_cfg['beta']} nfe={nfe} t={render_sec:.1f}s",
            flush=True,
        )

        if r_idx < cfg.max_rounds:
            rev_prompt = build_review_prompt(
                instruction,
                src_prompt,
                r_idx,
                cfg.max_rounds,
                (w_orig, h_orig),
                float(m_lat.mean()),
                cur_cfg,
                cur_code,
                rounds_trace,
                backbone=cfg.backbone,
                profile=cfg.profile,
            )
            (r_dir / "review_prompt.txt").write_text(rev_prompt)
            t_rev0 = time.time()
            review = call_vlm(
                rev_prompt,
                [case_dir / "source.png", r_dir / "draft.png", r_dir / "output.png"],
                review_schema,
                backend=cfg.vlm_backend,
                timeout=cfg.vlm_timeout,
                model=cfg.vlm_model,
                reasoning=cfg.vlm_reasoning,
                retries=cfg.vlm_retries,
                budget=budget,
                stream_log_path=r_dir / "codex_review",
                schema_name="ti2i_review",
            )
            review["vlm_seconds"] = round(time.time() - t_rev0, 2)
            write_json_atomic(review, r_dir / "review_response.json")
            round_rec["review"] = {k: v for k, v in review.items() if k != "new_code"}
            round_rec["review"]["has_new_code"] = bool(review.get("new_code", "").strip())

            act = review["action"]
            print(
                f"[ti2i:{key}] REVIEW R{r_idx} -> {act} ({review['verdict']}, {review['vlm_seconds']}s): "
                f"{review['diagnosis'][:100]}",
                flush=True,
            )
            if act == "ACCEPT":
                selected_round = r_idx
                final_verdict = review["verdict"]
                final_reason = review["reason"]
                break

            next_cfg = clamp_ti2i_config(review, backbone=cfg.backbone, profile=cfg.profile)
            if cfg.prompt_mode == "fixed_instruction":
                next_cfg["tar_prompt"] = instruction
            elif not next_cfg["tar_prompt"]:
                next_cfg["tar_prompt"] = cur_cfg["tar_prompt"]

            if act == "REVISE_CODE_AND_RERUN" and review.get("new_code", "").strip():
                new_native, used_code, note = _execute_ti2i_code(
                    review["new_code"],
                    source_orig,
                    instruction,
                    cfg,
                    budget=budget,
                    stream_log_path=r_dir / "codex_revise_fix",
                )
                if new_native is not None:
                    cur_code = used_code
                    cur_draft_native = new_native
                    cur_draft = new_native.resize((W, H), Image.Resampling.LANCZOS)
                    cur_base_z = zsrc_orig
                    cur_action_taken = "REVISE_CODE_AND_RERUN"
                else:
                    print(f"[ti2i:{key}] WARN revise code failed: {note[:140]}", flush=True)
                    cur_action_taken = "TUNE_SAMPLER_CODE_FALLBACK"
            elif act == "CHAIN_CODE_ON_OUTPUT" and review.get("new_code", "").strip():
                prev_native = out_img.resize((w_orig, h_orig), Image.Resampling.LANCZOS)
                ch_native, used_code, note = _execute_ti2i_code(
                    review["new_code"],
                    prev_native,
                    instruction,
                    cfg,
                    budget=budget,
                    orig_img=source_orig,
                    stream_log_path=r_dir / "codex_chain_fix",
                )
                if ch_native is not None:
                    delta_native = np.array(ch_native, dtype=np.float32) - np.array(prev_native, dtype=np.float32)
                    delta_rs = cv2.resize(delta_native, (W, H), interpolation=cv2.INTER_AREA)
                    cur_draft = Image.fromarray(
                        np.clip(np.array(out_img, dtype=np.float32) + delta_rs, 0, 255).round().astype(np.uint8)
                    )
                    cur_draft_native = ch_native
                    cur_code = used_code
                    with gpu_lock:
                        bb.set_size(H, W)
                        cur_base_z = bb.encode(np.array(out_img))
                    cur_action_taken = "CHAIN_CODE_ON_OUTPUT"
                else:
                    print(f"[ti2i:{key}] WARN chain code failed: {note[:140]}", flush=True)
                    cur_action_taken = "TUNE_SAMPLER_CHAIN_FALLBACK"
            else:
                cur_action_taken = "TUNE_SAMPLER"
            cur_cfg = next_cfg
        else:
            if len(rounds_trace) == 1:
                selected_round = 1
                final_verdict = "pass"
                final_reason = "Single-round run completed."
            else:
                sel_prompt = build_final_select_prompt(instruction, cur_cfg["region_mode"], rounds_trace)
                (case_dir / "final_select_prompt.txt").write_text(sel_prompt)
                imgs = [case_dir / "source.png"] + [
                    case_dir / f"round{r['round']}/output.png" for r in rounds_trace
                ]
                t_sel0 = time.time()
                sel = call_vlm(
                    sel_prompt,
                    imgs,
                    FINAL_SELECT_SCHEMA,
                    backend=cfg.vlm_backend,
                    timeout=cfg.vlm_timeout,
                    model=cfg.vlm_model,
                    reasoning=cfg.vlm_reasoning,
                    retries=cfg.vlm_retries,
                    budget=budget,
                    stream_log_path=case_dir / "codex_select",
                    schema_name="ti2i_select",
                )
                sel["vlm_seconds"] = round(time.time() - t_sel0, 2)
                write_json_atomic(sel, case_dir / "final_selection.json")
                selected_round = min(max(1, int(sel["best_round"])), len(rounds_trace))
                final_verdict = sel["verdict"]
                final_reason = sel["reason"]

    shutil.copy2(case_dir / f"round{selected_round}/output.png", case_dir / "final.png")
    if official_dest is not None:
        official_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(case_dir / "final.png", official_dest)

    if cfg.save_contact_sheet:
        build_contact_sheet(
            panels + [(f"Selected R{selected_round}", Image.open(case_dir / "final.png").convert("RGB"))],
            f"{key} | {instruction}",
            case_dir / "contact_sheet.png",
            cell=384,
        )

    sel_region_mode = rounds_trace[selected_round - 1].get("region_mode", cur_cfg["region_mode"])
    trace = dict(
        task="ti2i",
        case=key,
        backbone=cfg.backbone,
        profile=cfg.profile,
        steps=n_steps,
        best_of_k=max(1, int(cfg.best_of_k)),
        instruction=instruction,
        region_mode=sel_region_mode,
        prompt_mode=cfg.prompt_mode,
        vlm_backend=cfg.vlm_backend,
        vlm_model=cfg.vlm_model,
        src_prompt=src_prompt,
        resolution=[W, H],
        native_size=[w_orig, h_orig],
        total_rounds=len(rounds_trace),
        selected_round=selected_round,
        final_verdict=final_verdict,
        final_reason=final_reason,
        total_seconds=round(time.time() - t_case0, 2),
        rounds=rounds_trace,
    )
    write_json_atomic(trace, case_dir / "trace.json")
    print(
        f"[ti2i:{key}] DONE rounds={len(rounds_trace)} selected=R{selected_round} "
        f"verdict={final_verdict} total={trace['total_seconds']}s -> {case_dir / 'final.png'}",
        flush=True,
    )
    return trace


def _load_ti2i_backbone(cfg: TI2IConfig):
    bb = create_backbone(cfg.backbone, device=cfg.device, model_path=cfg.model_path)
    if cfg.backbone == "flux":
        offload_heavy_text_encoders(bb)
    return bb


def run_ti2i_single(
    image: str | Path | list[str | Path],
    instruction: str,
    out_dir: str | Path,
    cfg: TI2IConfig | None = None,
    force: bool = True,
) -> dict:
    """Run closed-loop Code-as-Pixels image editing on a single image (or multi-image list)."""
    cfg = cfg or TI2IConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = [str(p) for p in image] if isinstance(image, (list, tuple)) else [str(image)]
    cid = Path(paths[0]).stem
    rec = dict(
        case=f"single/{cid}",
        task="single",
        cid=cid,
        instruction=instruction,
        source_path=paths[0],
        source_paths=paths,
        code="",
    )
    budget = (
        Budget(str(out_path / "vlm_cost.json"), cfg.budget_usd)
        if cfg.vlm_backend in ("openai", "openai_api", "anthropic", "anthropic_api")
        else None
    )
    bb = _load_ti2i_backbone(cfg)
    return _run_single_case(cfg, bb, rec, out_path, threading.Lock(), budget=budget, force=force)


def _load_manifest_records(manifest_file: Path) -> list[dict]:
    out = []
    for line in manifest_file.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = str(r.get("task_type", "default"))
        cid = str(r["key"])
        inst = r["instruction"]
        if isinstance(inst, (list, tuple)):
            inst = " ".join(f"Step {i + 1}: {s}" for i, s in enumerate(inst))
        out.append(
            dict(
                case=f"{t}/{cid}",
                task=t,
                cid=cid,
                instruction=str(inst),
                code=str(r.get("code", "")),
                source_path=r.get("source_path", ""),
                source_paths=r.get("source_paths") or ([r["source_path"]] if r.get("source_path") else []),
            )
        )
    out.sort(key=lambda x: (x["task"], x["cid"]))
    return out


def run_ti2i_batch(
    manifest: str | Path,
    out_dir: str | Path,
    cfg: TI2IConfig | None = None,
    benchmark: str = "custom",
    model_name: str = "",
    shard: int = 0,
    nshards: int = 1,
    workers: int = 1,
    cases: str = "",
    exclude_file: str | Path | None = None,
    force: bool = False,
) -> None:
    """Run sharded batch TI2I image editing over a JSONL manifest."""
    cfg = cfg or TI2IConfig()
    records = _load_manifest_records(Path(manifest))
    if cases:
        want = {c.strip() for c in cases.split(",") if c.strip()}
        records = [r for r in records if r["case"] in want or r["cid"] in want]
    if exclude_file is not None:
        excl = {
            ln.strip()
            for ln in Path(exclude_file).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        records = [r for r in records if r["case"] not in excl and r["cid"] not in excl]

    selected = [r for idx, r in enumerate(records) if idx % nshards == shard]
    if not selected:
        return

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prof = TI2I_BACKBONE_PROFILES[cfg.backbone]
    out_model = model_name or prof["default_model_name"]

    budget = (
        Budget(str(out_path / f"vlm_cost_shard{shard}.json"), cfg.budget_usd)
        if cfg.vlm_backend in ("openai", "openai_api", "anthropic", "anthropic_api")
        else None
    )
    bb = _load_ti2i_backbone(cfg)
    gpu_lock = threading.Lock()
    log_lock = threading.Lock()
    err_log = out_path / f"errors_shard{shard}.jsonl"

    def _do_one(rec: dict) -> None:
        try:
            case_dir = out_path / "cases" / rec["case"]
            off_p = official_output_path(out_path, benchmark, rec["task"], rec["cid"], out_model)
            _run_single_case(cfg, bb, rec, case_dir, gpu_lock, budget=budget, official_dest=off_p, force=force)
        except (BudgetExceeded, CodexToolUse):
            raise
        except Exception as e:
            err_rec = dict(
                case=rec["case"],
                shard=shard,
                error=str(e),
                traceback_tail=traceback.format_exc()[-1500:],
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            with log_lock:
                with err_log.open("a") as fh:
                    fh.write(json.dumps(err_rec) + "\n")
                print(f"[ti2i] CASE_ERROR {rec['case']}: {e}", flush=True)

    if workers <= 1:
        for rec in selected:
            _do_one(rec)
        return

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_do_one, rec) for rec in selected]
        for f in as_completed(futs):
            f.result()
