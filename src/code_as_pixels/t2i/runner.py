"""Single-prompt and batch-manifest T2I runners."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

from ..backbones import create_backbone, encode_text_lowvram, offload_heavy_text_encoders
from ..utils.io import save_png_atomic, write_json_atomic
from ..vlm.budget import Budget, BudgetExceeded
from ..vlm.client import CodexToolUse
from .engine import NFECounter, T2IConfig
from .strategies import STRATEGIES


def _load_cond(bb, prompt_idx: int, prompt_text: str, text_emb_dir: Path | None, gpu_lock: threading.Lock) -> dict:
    if text_emb_dir is None:
        with gpu_lock:
            return encode_text_lowvram(bb, prompt_text)
    d = torch.load(text_emb_dir / f"{prompt_idx:05d}.pt", map_location="cpu")
    assert d["prompt"] == prompt_text, (prompt_idx, d["prompt"], prompt_text)
    if bb.kind == "qwen":
        neg = torch.load(text_emb_dir / "neg.pt", map_location="cpu")
        to_dev = lambda t: None if t is None else t.to(bb.device)
        return dict(pe=to_dev(d["pe"]), pm=to_dev(d["pm"]), ne=to_dev(neg["pe"]), nm=to_dev(neg["pm"]))
    return {k: v.to(bb.device) for k, v in d["cond"].items()}


def _save_benchmark_sample(arm_dir: Path, prompt_idx: int, sample_idx: int, meta: dict, rgb) -> None:
    od = arm_dir / f"{prompt_idx:05d}"
    (od / "samples").mkdir(parents=True, exist_ok=True)
    meta_p = od / "metadata.jsonl"
    if not meta_p.exists():
        write_json_atomic(meta, meta_p, indent=None)
    save_png_atomic(rgb, od / "samples" / f"{sample_idx:05d}.png")


def _load_backbone_for_t2i(cfg: T2IConfig, has_precomputed_emb: bool):
    h, w, T, guidance = cfg.resolved_geometry()
    bb = create_backbone(
        cfg.backbone,
        device=cfg.device,
        height=h,
        width=w,
        model_path=cfg.model_path,
        load_text_encoders=not has_precomputed_emb,
        load_denoiser=True,
    )
    bb.cfg = guidance
    if not has_precomputed_emb and cfg.backbone == "flux":
        offload_heavy_text_encoders(bb)
    return bb, T


def run_t2i_single(
    prompt: str,
    out_dir: str | Path,
    cfg: T2IConfig | None = None,
) -> dict:
    """Run closed-loop Code-as-Pixels T2I generation for a single prompt."""
    cfg = cfg or T2IConfig()
    if cfg.strategy not in STRATEGIES:
        raise ValueError(f"Unknown T2I strategy {cfg.strategy!r}. Choose from {sorted(STRATEGIES)}.")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    budget = (
        Budget(str(out_path / "vlm_cost.json"), cfg.budget_usd)
        if cfg.vlm_backend in ("openai", "openai_api", "anthropic", "anthropic_api")
        else None
    )

    bb, T = _load_backbone_for_t2i(cfg, has_precomputed_emb=False)
    sig = bb.sigmas(T)
    noise_all = bb.pipeline_noise(n=cfg.samples, seed=cfg.seed)
    gpu_lock = threading.Lock()
    cond = _load_cond(bb, 0, prompt, None, gpu_lock)
    run_fn = STRATEGIES[cfg.strategy]

    results = []
    for j in range(cfg.samples):
        case_key = f"sample_{j:02d}"
        case_dir = out_path if cfg.samples == 1 else (out_path / case_key)
        case_dir.mkdir(parents=True, exist_ok=True)
        ctr = NFECounter()

        def _vel(x, s, _ctr=ctr):
            _ctr.nfe += 1
            return bb.velocity(x, s, cond)

        ctx = dict(bb=bb, sig=sig, T=T, noise=noise_all[j : j + 1], vel=_vel, ctr=ctr)
        t0 = time.time()
        trace, _ = run_fn(cfg, ctx, case_key, 0, j, prompt, case_dir, gpu_lock, budget=budget)
        trace.update(
            key=case_key,
            prompt=prompt,
            seed=cfg.seed,
            sample_idx=j,
            nfe=ctr.nfe,
            total_sec=round(time.time() - t0, 2),
        )
        write_json_atomic(trace, case_dir / "trace.json")
        print(
            f"[t2i] DONE {case_key} edits={trace.get('edits', 0)} nfe={ctr.nfe} "
            f"vlm={trace['tel']['vlm_calls']} sec={trace['total_sec']} -> {case_dir / 'final.png'}",
            flush=True,
        )
        results.append(trace)
    return results[0] if len(results) == 1 else {"samples": results}


def run_t2i_batch(
    manifest: str | Path,
    out_dir: str | Path,
    cfg: T2IConfig | None = None,
    text_emb_dir: str | Path | None = None,
    prompts_file: str | Path | None = None,
    shard: int = 0,
    nshards: int = 1,
    threads: int = 1,
    force: bool = False,
) -> None:
    """Run sharded batch T2I generation over a JSONL manifest (`{"prompt": "..."}` per line)."""
    cfg = cfg or T2IConfig()
    if cfg.strategy not in STRATEGIES:
        raise ValueError(f"Unknown T2I strategy {cfg.strategy!r}. Choose from {sorted(STRATEGIES)}.")
    run_fn = STRATEGIES[cfg.strategy]

    metas = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    if prompts_file is not None:
        base_indices = [int(x) for x in Path(prompts_file).read_text().split() if x.strip()]
    else:
        base_indices = list(range(len(metas)))
    items = [i for i in base_indices if i % nshards == shard]
    if not items:
        return

    out_path = Path(out_dir)
    for sub in ("plain", "final", "cases"):
        (out_path / sub).mkdir(parents=True, exist_ok=True)
    if cfg.strategy == "filmstrip":
        (out_path / "round1").mkdir(parents=True, exist_ok=True)

    budget = (
        Budget(str(out_path / f"vlm_cost_shard{shard}.json"), cfg.budget_usd)
        if cfg.vlm_backend in ("openai", "openai_api", "anthropic", "anthropic_api")
        else None
    )
    emb_dir = Path(text_emb_dir) if text_emb_dir else None
    bb, T = _load_backbone_for_t2i(cfg, has_precomputed_emb=emb_dir is not None)
    sig = bb.sigmas(T)
    noise_all = bb.pipeline_noise(n=cfg.samples, seed=cfg.seed)

    gpu_lock = threading.Lock()
    log_lock = threading.Lock()
    err_log = out_path / f"errors_shard{shard}.jsonl"

    def _do_item(i: int) -> None:
        meta = metas[i]
        prompt_text = meta["prompt"]
        todo = [
            j
            for j in range(cfg.samples)
            if force or not (out_path / "cases" / f"{i:05d}_{j}" / "trace.json").exists()
        ]
        if not todo:
            print(f"[t2i] SKIP_DONE {i:05d}", flush=True)
            return
        try:
            cond = _load_cond(bb, i, prompt_text, emb_dir, gpu_lock)
        except Exception as e:
            with log_lock:
                with err_log.open("a") as fh:
                    fh.write(json.dumps({"i": i, "error": repr(e), "traceback": traceback.format_exc()[-1500:]}) + "\n")
            return

        for j in todo:
            case_key = f"{i:05d}_{j}"
            case_dir = out_path / "cases" / case_key
            case_dir.mkdir(parents=True, exist_ok=True)
            try:
                ctr = NFECounter()

                def _vel(x, s, _ctr=ctr):
                    _ctr.nfe += 1
                    return bb.velocity(x, s, cond)

                ctx = dict(bb=bb, sig=sig, T=T, noise=noise_all[j : j + 1], vel=_vel, ctr=ctr)
                t0 = time.time()
                trace, imgs = run_fn(cfg, ctx, case_key, i, j, prompt_text, case_dir, gpu_lock, budget=budget)
                trace.update(
                    key=case_key,
                    i=i,
                    j=j,
                    prompt=prompt_text,
                    seed=cfg.seed,
                    nfe=ctr.nfe,
                    total_sec=round(time.time() - t0, 2),
                )
                _save_benchmark_sample(out_path / "plain", i, j, meta, imgs["plain"])
                if "round1" in imgs:
                    _save_benchmark_sample(out_path / "round1", i, j, meta, imgs["round1"])
                _save_benchmark_sample(out_path / "final", i, j, meta, imgs["final"])
                write_json_atomic(trace, case_dir / "trace.json")
                print(
                    f"[t2i] DONE {case_key} edits={trace.get('edits', 0)} nfe={ctr.nfe} "
                    f"vlm={trace['tel']['vlm_calls']} sec={trace['total_sec']}",
                    flush=True,
                )
            except (CodexToolUse, BudgetExceeded):
                raise
            except Exception as e:
                with log_lock:
                    with err_log.open("a") as fh:
                        fh.write(
                            json.dumps(
                                {"key": case_key, "i": i, "j": j, "error": repr(e), "traceback": traceback.format_exc()[-1500:]}
                            )
                            + "\n"
                        )
                    print(f"[t2i] ERROR {case_key}: {e!r}", flush=True)

    if threads <= 1:
        for i in items:
            _do_item(i)
        return

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(_do_item, i) for i in items]
        for f in as_completed(futs):
            exc = f.exception()
            if isinstance(exc, CodexToolUse):
                os._exit(3)
            if exc is not None:
                raise exc
