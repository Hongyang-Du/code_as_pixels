"""Unified CLI for Code as Pixels (`code-as-pixels`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .backbones import DEFAULT_MODEL_REPOS
from .studio import serve_studio
from .t2i import T2IConfig, export_standalone_html, import_t2i_trace_to_tree, run_t2i_batch, run_t2i_single
from .ti2i import TI2IConfig, run_ti2i_batch, run_ti2i_single


def _add_vlm_args(ap: argparse.ArgumentParser, default_budget: float = 20.0) -> None:
    ap.add_argument("--vlm-backend", choices=("openai", "anthropic", "codex"), default="openai", help="VLM agent backend")
    ap.add_argument(
        "--vlm-model",
        default=os.environ.get("CAP_VLM_MODEL", "gpt-6.2-sol"),
        help="VLM model name (or set CAP_VLM_MODEL)",
    )
    ap.add_argument("--vlm-reasoning", default="medium", help="Reasoning effort (low|medium|high|xhigh|max|none)")
    ap.add_argument("--vlm-timeout", type=int, default=240, help="Per-call VLM timeout in seconds")
    ap.add_argument("--vlm-retries", type=int, default=3, help="Retry attempts for transient VLM errors")
    ap.add_argument("--budget", type=float, default=default_budget, help="Hard USD budget cap for API backends")


def _cmd_t2i(args: argparse.Namespace) -> None:
    cfg = T2IConfig(
        backbone=args.backbone,
        strategy=args.strategy,
        model_path=args.model_path,
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        samples=args.samples,
        view_size=args.view_size,
        max_edits=args.max_edits,
        vlm_backend=args.vlm_backend,
        vlm_model=args.vlm_model,
        vlm_reasoning=args.vlm_reasoning,
        vlm_timeout=args.vlm_timeout,
        vlm_retries=args.vlm_retries,
        code_retries=args.code_retries,
        budget_usd=args.budget,
        device=args.device,
        save_contact_sheet=not args.no_contact_sheet,
    )
    if args.prompt:
        run_t2i_single(args.prompt, args.out, cfg=cfg)
    elif args.manifest:
        run_t2i_batch(
            args.manifest,
            args.out,
            cfg=cfg,
            text_emb_dir=args.text_emb_dir,
            prompts_file=args.prompts_file,
            shard=args.shard,
            nshards=args.nshards,
            threads=args.threads,
            force=args.force,
        )
    else:
        raise SystemExit("Provide either --prompt (single image) or --manifest (batch JSONL).")


def _cmd_ti2i(args: argparse.Namespace) -> None:
    cfg = TI2IConfig(
        backbone=args.backbone,
        profile=args.profile,
        model_path=args.model_path,
        steps=args.steps,
        max_rounds=args.max_rounds,
        best_of_k=max(1, args.best_of_k),
        prompt_mode=args.prompt_mode,
        enable_style_ref_color=not args.disable_style_ref_color,
        vlm_backend=args.vlm_backend,
        vlm_model=args.vlm_model,
        vlm_reasoning=args.vlm_reasoning,
        vlm_timeout=args.vlm_timeout,
        vlm_retries=args.vlm_retries,
        budget_usd=args.budget,
        device=args.device,
        save_contact_sheet=not args.no_contact_sheet,
    )
    if args.image:
        if not args.instruction:
            raise SystemExit("--instruction is required when using --image.")
        run_ti2i_single(args.image, args.instruction, args.out, cfg=cfg, force=args.force or True)
    elif args.manifest:
        run_ti2i_batch(
            args.manifest,
            args.out,
            cfg=cfg,
            benchmark=args.benchmark,
            model_name=args.model_name,
            shard=args.shard,
            nshards=args.nshards,
            workers=args.workers,
            cases=args.cases,
            exclude_file=args.exclude_file,
            force=args.force,
        )
    else:
        raise SystemExit("Provide either --image + --instruction (single edit) or --manifest (batch JSONL).")


def download_models(
    models: list[str],
    cache_dir: str | None = None,
    local_dir: str | None = None,
    token: str | None = None,
    max_workers: int = 4,
) -> dict[str, str]:
    """Download one or more frozen flow-matching backbones from HuggingFace Hub."""
    from huggingface_hub import snapshot_download

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    results: dict[str, str] = {}
    for name in models:
        repo_id = DEFAULT_MODEL_REPOS.get(name.lower(), name)
        target_local = str(Path(local_dir) / name.lower()) if local_dir else None
        ignore = ["flux1-dev.safetensors", "ae.safetensors", "*.gguf"]
        if name.lower() == "h3" or repo_id == DEFAULT_MODEL_REPOS["h3"]:
            ignore.extend(["transformer/*", "vae/*", "assets/*", "examples/*", "pdd_fused_heads.safetensors"])
        print(f"[download] Fetching {repo_id} ...", flush=True)
        path = snapshot_download(
            repo_id,
            cache_dir=cache_dir,
            local_dir=target_local,
            token=tok,
            allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.jinja"],
            ignore_patterns=ignore,
            max_workers=max_workers,
        )
        print(f"[download] Ready: {repo_id} -> {path}", flush=True)
        results[name] = path
    return results


def _cmd_download_models(args: argparse.Namespace) -> None:
    models = list(DEFAULT_MODEL_REPOS.keys()) if "all" in args.models else args.models
    download_models(
        models=models,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        token=args.token,
        max_workers=args.max_workers,
    )


def prepare_benchmarks(data_root: Path, benchmarks: list[str], token: str | None = None) -> None:
    """Download and export standardized JSONL manifests for supported TI2I benchmarks."""
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    data_root.mkdir(parents=True, exist_ok=True)

    for bench in benchmarks:
        if bench == "gedit_v1":
            from datasets import load_dataset

            out = data_root / "gedit_v1"
            man = out / "gedit_v1.jsonl"
            if man.exists():
                print(f"[prepare] SKIP gedit_v1 (already exists: {man})")
                continue
            ds = load_dataset("stepfun-ai/GEdit-Bench", split="train", token=tok)
            (out / "src").mkdir(parents=True, exist_ok=True)
            rows = []
            for row in ds:
                if str(row.get("instruction_language", "en")).lower() != "en":
                    continue
                k = str(row["key"])
                t = str(row["task_type"])
                p = out / "src" / t / f"{k}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                img = row["input_image"].convert("RGB")
                if not p.exists():
                    img.save(p, compress_level=1)
                rows.append(dict(task_type=t, key=k, instruction=row["instruction"], source_path=str(p)))
            rows.sort(key=lambda m: (m["task_type"], m["key"]))
            man.write_text("\n".join(json.dumps(m) for m in rows) + "\n")
            print(f"[prepare] READY gedit_v1: {len(rows)} cases -> {man}")

        elif bench == "imgedit_basic":
            from huggingface_hub import hf_hub_download

            out = data_root / "imgedit_bench"
            man = out / "imgedit_basic.jsonl"
            if man.exists():
                print(f"[prepare] SKIP imgedit_basic (already exists: {man})")
                continue
            out.mkdir(parents=True, exist_ok=True)
            tar_p = hf_hub_download("sysuyy/ImgEdit", "Benchmark.tar", repo_type="dataset", token=tok)
            with tarfile.open(tar_p) as tf:
                tf.extractall(out)
            st_root = out / "Benchmark" / "singleturn"
            raw = json.loads((st_root / "singleturn.json").read_text())
            meta = [
                dict(task_type=v["edit_type"], key=str(k), instruction=v["prompt"], source_path=str(st_root / v["id"]))
                for k, v in sorted(raw.items(), key=lambda kv: str(kv[0]))
            ]
            meta.sort(key=lambda m: (m["task_type"], m["key"]))
            man.write_text("\n".join(json.dumps(m) for m in meta) + "\n")
            print(f"[prepare] READY imgedit_basic: {len(meta)} cases -> {man}")

        elif bench == "risebench_pp":
            from huggingface_hub import snapshot_download

            out = data_root / "risebench_pp"
            man = out / "risebench_pp.jsonl"
            if man.exists():
                print(f"[prepare] SKIP risebench_pp (already exists: {man})")
                continue
            out.mkdir(parents=True, exist_ok=True)
            snap = Path(snapshot_download("VisionXLab/RISEBench-plusplus", repo_type="dataset", token=tok))
            raw = json.loads((snap / "overall_data.json").read_text())
            meta = []
            for item in raw:
                cat = "hybrid_reasoning" if bool(item.get("multi_turn")) else str(item["category"])
                imgs = item["image"] if isinstance(item["image"], list) else [item["image"]]
                src_paths = [str(snap / "images" / im) for im in imgs]
                meta.append(
                    dict(
                        task_type=cat,
                        key=str(item["index"]),
                        instruction=item["instruction"],
                        source_path=src_paths[0],
                        source_paths=src_paths,
                    )
                )
            meta.sort(key=lambda m: (m["task_type"], m["key"]))
            man.write_text("\n".join(json.dumps(m) for m in meta) + "\n")
            print(f"[prepare] READY risebench_pp: {len(meta)} cases -> {man}")

        elif bench == "gedit_v2":
            from datasets import load_dataset

            out = data_root / "gedit_v2"
            man = out / "gedit_v2.jsonl"
            if man.exists():
                print(f"[prepare] SKIP gedit_v2 (already exists: {man})")
                continue
            out.mkdir(parents=True, exist_ok=True)
            ds = load_dataset("GEditBench-v2/GEditBench-v2", split="train", token=tok)

            def _save(i: int) -> dict:
                r = ds[i]
                k, t = str(r["key"]), str(r["task"])
                p = out / "src" / f"{k}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                img = r["source_image"].convert("RGB")
                if not p.exists():
                    img.save(p, compress_level=1)
                return dict(task_type=t, key=k, instruction=r["instruction"], size=[img.width, img.height], source_path=str(p))

            with ThreadPoolExecutor(max_workers=8) as ex:
                meta = list(ex.map(_save, range(len(ds))))
            meta.sort(key=lambda m: (m["task_type"], m["key"]))
            man.write_text("\n".join(json.dumps(m) for m in meta) + "\n")
            print(f"[prepare] READY gedit_v2: {len(meta)} cases -> {man}")
        else:
            raise ValueError(f"Unknown benchmark {bench!r}. Choose from: gedit_v1, imgedit_basic, risebench_pp, gedit_v2.")


def _cmd_prepare_benchmarks(args: argparse.Namespace) -> None:
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    prepare_benchmarks(Path(args.data_root), benches, token=args.token)


def _cmd_check(_args: argparse.Namespace) -> None:
    import cv2
    import diffusers
    import numpy as np
    import torch

    print(f"Python:    {sys.version.split()[0]}")
    print(f"PyTorch:   {torch.__version__} (CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()})")
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            print(f"  GPU {idx}:   {props.name} ({props.total_memory / (1024**3):.1f} GB)")
    print(f"Diffusers: {diffusers.__version__}")
    print(f"OpenCV:    {cv2.__version__} | NumPy: {np.__version__}")
    print(f"OPENAI_API_KEY set:    {bool(os.environ.get('OPENAI_API_KEY'))}")
    print(f"ANTHROPIC_API_KEY set: {bool(os.environ.get('ANTHROPIC_API_KEY'))}")
    print(f"HF_TOKEN set:          {bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN'))}")
    print(f"codex CLI found:       {bool(shutil.which('codex'))}")
    print("Default model repos:")
    for k, v in DEFAULT_MODEL_REPOS.items():
        env_override = os.environ.get(f"CAP_MODEL_{k.upper()}")
        print(f"  {k:6s} -> {env_override or v}")


def _cmd_studio(args: argparse.Namespace) -> None:
    cfg = T2IConfig(
        backbone=args.backbone,
        model_path=args.model_path,
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        vlm_backend=args.vlm_backend,
        vlm_model=args.vlm_model,
        vlm_reasoning=args.vlm_reasoning,
        vlm_timeout=args.vlm_timeout,
        vlm_retries=args.vlm_retries,
        budget_usd=args.budget,
        device=args.device,
    )
    serve_studio(
        session_dir=args.dir,
        host=args.host,
        port=args.port,
        live=args.live,
        cfg=cfg,
        demo=args.demo,
    )


def _cmd_export_tree(args: argparse.Namespace) -> None:
    src = Path(args.dir)
    if not (src / "tree.json").exists() and (src / "trace.json").exists():
        import_t2i_trace_to_tree(src, src)
    out = export_standalone_html(src, args.out)
    print(f"[export-tree] Wrote self-contained interactive HTML -> {out.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="code-as-pixels",
        description="Code as Pixels: Programmatic pixel control for frozen flow-matching T2I and TI2I models.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # --- t2i ---
    p_t2i = sub.add_parser("t2i", help="Text-to-Image generation via mid-trajectory programmatic pixel control")
    p_t2i.add_argument("--prompt", default="", help="Single text prompt to generate")
    p_t2i.add_argument("--manifest", type=Path, default=None, help="Batch JSONL file with {'prompt': ...} lines")
    p_t2i.add_argument("--out", type=Path, required=True, help="Output directory")
    p_t2i.add_argument("--backbone", choices=("flux", "qwen", "longcat"), default="flux")
    p_t2i.add_argument("--strategy", choices=("filmstrip", "adaptive", "multi-proposal"), default="filmstrip")
    p_t2i.add_argument("--model-path", default=None, help="Optional local path or HF repo override for the backbone")
    p_t2i.add_argument("--height", type=int, default=0, help="Output height (0 = backbone default)")
    p_t2i.add_argument("--width", type=int, default=0, help="Output width (0 = backbone default)")
    p_t2i.add_argument("--steps", type=int, default=0, help="Denoising steps (0 = backbone default)")
    p_t2i.add_argument("--guidance", type=float, default=0.0, help="CFG / guidance scale (0 = backbone default)")
    p_t2i.add_argument("--seed", type=int, default=42, help="Initial latent noise seed")
    p_t2i.add_argument("--samples", type=int, default=1, help="Samples per prompt")
    p_t2i.add_argument("--view-size", type=int, default=512, help="Preview width shown to VLM")
    p_t2i.add_argument("--max-edits", type=int, default=2, help="Maximum pixel-code edit rounds")
    p_t2i.add_argument("--code-retries", type=int, default=1, help="Automatic VLM fix retries on code error")
    p_t2i.add_argument("--text-emb-dir", type=Path, default=None, help="Optional directory of precomputed prompt embeddings")
    p_t2i.add_argument("--prompts-file", type=Path, default=None, help="Optional subset file of prompt indices")
    p_t2i.add_argument("--shard", type=int, default=0)
    p_t2i.add_argument("--nshards", type=int, default=1)
    p_t2i.add_argument("--threads", type=int, default=1, help="Concurrent VLM threads sharing one GPU")
    p_t2i.add_argument("--device", default="cuda")
    p_t2i.add_argument("--no-contact-sheet", action="store_true")
    p_t2i.add_argument("--force", action="store_true")
    _add_vlm_args(p_t2i, default_budget=20.0)
    p_t2i.set_defaults(func=_cmd_t2i)

    # --- ti2i ---
    p_ti2i = sub.add_parser("ti2i", help="Instruction-guided image editing via closed-loop pixel code + flow rendering")
    p_ti2i.add_argument("--image", nargs="+", default=None, help="Single input image path (or multiple images for composition)")
    p_ti2i.add_argument("--instruction", default="", help="Natural-language editing instruction")
    p_ti2i.add_argument("--manifest", type=Path, default=None, help="Batch JSONL manifest")
    p_ti2i.add_argument("--benchmark", choices=("custom", "gedit_v1", "imgedit_basic", "gedit_v2", "risebench_pp"), default="custom")
    p_ti2i.add_argument("--out", type=Path, required=True, help="Output directory")
    p_ti2i.add_argument("--backbone", choices=("flux", "qwen", "longcat", "h3"), default="qwen")
    p_ti2i.add_argument("--profile", choices=("v2", "v1"), default="v2", help="v2: 5 semantic masks + NPR style filters; v1: 2-mode global/draft_mask")
    p_ti2i.add_argument("--model-path", default=None, help="Optional local path or HF repo override for the backbone")
    p_ti2i.add_argument("--model-name", default="", help="Optional output subfolder name under official_outputs/")
    p_ti2i.add_argument("--steps", type=int, default=0, help="Denoising steps (0 = 28 for flux, 40 for qwen/longcat, 6 for h3)")
    p_ti2i.add_argument("--max-rounds", type=int, default=3, help="Max closed-loop refinement rounds (1-3)")
    p_ti2i.add_argument(
        "--best-of-k",
        type=int,
        default=1,
        help="Multi-seed Best-of-K visual tournament per diffusion round (default: 1; e.g., 3 for higher visual quality)",
    )
    p_ti2i.add_argument("--prompt-mode", choices=("agent", "fixed_instruction"), default="agent")
    p_ti2i.add_argument("--disable-style-ref-color", action="store_true", help="Disable optional Cholesky palette reference transfer")
    p_ti2i.add_argument("--shard", type=int, default=0)
    p_ti2i.add_argument("--nshards", type=int, default=1)
    p_ti2i.add_argument("--workers", type=int, default=1, help="Concurrent VLM worker threads per GPU")
    p_ti2i.add_argument("--cases", default="", help="Optional comma-separated case keys to run")
    p_ti2i.add_argument("--exclude-file", type=Path, default=None, help="Optional file of case keys to exclude")
    p_ti2i.add_argument("--device", default="cuda")
    p_ti2i.add_argument("--no-contact-sheet", action="store_true")
    p_ti2i.add_argument("--force", action="store_true")
    _add_vlm_args(p_ti2i, default_budget=50.0)
    p_ti2i.set_defaults(func=_cmd_ti2i)

    # --- download-models ---
    p_dl = sub.add_parser("download-models", help="Download frozen flow-matching model weights from HuggingFace Hub")
    p_dl.add_argument(
        "models",
        nargs="+",
        help="Model aliases (flux, qwen, longcat, h3, all) or explicit HuggingFace repo IDs",
    )
    p_dl.add_argument("--cache-dir", default=None, help="Optional HuggingFace cache directory (defaults to HF_HOME)")
    p_dl.add_argument("--local-dir", default=None, help="Optional directory to materialize standalone model folders")
    p_dl.add_argument("--token", default=None, help="Optional HuggingFace token (defaults to HF_TOKEN)")
    p_dl.add_argument("--max-workers", type=int, default=4)
    p_dl.set_defaults(func=_cmd_download_models)

    # --- prepare-benchmarks ---
    p_prep = sub.add_parser("prepare-benchmarks", help="Download and format standard TI2I benchmark JSONL manifests")
    p_prep.add_argument("--data-root", type=Path, required=True)
    p_prep.add_argument("--benchmarks", default="gedit_v1,imgedit_basic,risebench_pp,gedit_v2")
    p_prep.add_argument("--token", default=None)
    p_prep.set_defaults(func=_cmd_prepare_benchmarks)

    # --- studio ---
    p_st = sub.add_parser("studio", help="Launch interactive T2I & TI2I Trajectory Tree Studio (Live GPU or Offline Explorer)")
    p_st.add_argument("--dir", type=Path, default=Path("outputs/studio_session"), help="Session folder (tree.json or trace.json)")
    p_st.add_argument("--live", action="store_true", help="Enable Live GPU T2I/TI2I generation, AI Takeover, and Human-in-the-Loop forking")
    p_st.add_argument("--demo", action="store_true", help="Populate session with the built-in interactive T2I + TI2I demo gallery")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=7860)
    p_st.add_argument("--backbone", choices=("flux", "qwen", "longcat"), default="flux")
    p_st.add_argument("--model-path", default=None)
    p_st.add_argument("--height", type=int, default=0)
    p_st.add_argument("--width", type=int, default=0)
    p_st.add_argument("--steps", type=int, default=0)
    p_st.add_argument("--guidance", type=float, default=0.0)
    p_st.add_argument("--seed", type=int, default=42)
    p_st.add_argument("--device", default="cuda")
    _add_vlm_args(p_st, default_budget=20.0)
    p_st.set_defaults(func=_cmd_studio)

    # --- export-tree ---
    p_exp = sub.add_parser("export-tree", help="Export a T2I trajectory tree or trace folder to a standalone offline HTML file")
    p_exp.add_argument("--dir", type=Path, required=True, help="Session directory containing tree.json or trace.json")
    p_exp.add_argument("--out", type=Path, required=True, help="Output standalone .html file path")
    p_exp.set_defaults(func=_cmd_export_tree)

    # --- check ---
    p_chk = sub.add_parser("check", help="Inspect Python/CUDA environment, GPU VRAM, and VLM/HF configuration")
    p_chk.set_defaults(func=_cmd_check)

    return ap


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
