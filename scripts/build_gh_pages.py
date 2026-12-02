#!/usr/bin/env python3
"""Build a lightweight, GitHub Pages-ready static showcase site from a Studio gallery directory.

Converts only the images referenced by each case's `tree.json` into compact WebP assets (skipping
`.pt` latents and unused full-res intermediate duplicates), writes `data/manifest.json` plus
per-case `data/cases/<id>/tree.json`, and copies the Studio static frontend with
`window.__CAP_STATIC_SITE__ = "./data"` injected.

Usage:
    python scripts/build_gh_pages.py --gallery outputs/real_demo_gallery --out build/gh-pages
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "src" / "code_as_pixels" / "studio" / "static"


def _save_webp(src: Path, dst: Path, max_w: int, quality: int = 80, lossless: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, max(1, round(im.height * max_w / im.width))), Image.Resampling.LANCZOS)
        if lossless:
            im.save(dst, "WEBP", lossless=True, method=4)
        else:
            im.save(dst, "WEBP", quality=quality, method=4)


def _webp_rel(rel: str) -> str:
    p = Path(rel)
    return str(p.with_suffix(".webp")).replace("\\", "/")


def build_static_site(gallery_dir: Path, out_dir: Path, default_case: str | None = None) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy frontend assets + inject static-site marker
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    marker = '<script>window.__CAP_STATIC_SITE__ = "./data";</script>\n<script src="app.js" defer></script>'
    assert '<script src="app.js" defer></script>' in html, "Expected app.js script tag in index.html"
    html = html.replace('<script src="app.js" defer></script>', marker, 1)
    # Browsers keep app.js and styles.css for ten minutes on GitHub Pages; a page that names the files by their
    # content never runs against a stale copy of either.
    for name in ("styles.css", "app.js"):
        tag = hashlib.sha1((STATIC_DIR / name).read_bytes()).hexdigest()[:10]
        assert f'"{name}"' in html, f"Expected a reference to {name} in index.html"
        html = html.replace(f'"{name}"', f'"{name}?v={tag}"', 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(STATIC_DIR / "styles.css", out_dir / "styles.css")
    shutil.copy2(STATIC_DIR / "app.js", out_dir / "app.js")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    case_dirs = sorted(d for d in gallery_dir.iterdir() if d.is_dir() and (d / "tree.json").exists())
    if not case_dirs:
        raise FileNotFoundError(f"No case folders with tree.json found in {gallery_dir}")

    manifest_cases: list[dict] = []
    total_files = 0
    total_bytes = 0

    for cdir in case_dirs:
        cid = cdir.name
        tr = json.loads((cdir / "tree.json").read_text(encoding="utf-8"))
        out_case = out_dir / "data" / "cases" / cid
        out_case.mkdir(parents=True, exist_ok=True)

        converted: dict[str, str] = {}

        def _convert(rel: str | None, max_w: int, quality: int = 80, lossless: bool = False) -> str | None:
            nonlocal total_files, total_bytes
            if not rel:
                return None
            src_p = cdir / rel
            if not src_p.exists():
                return None
            wrel = _webp_rel(rel)
            if wrel not in converted:
                dst_p = out_case / wrel
                _save_webp(src_p, dst_p, max_w=max_w, quality=quality, lossless=lossless)
                converted[wrel] = wrel
                total_files += 1
                total_bytes += dst_p.stat().st_size
            return wrel

        out_tree = json.loads(json.dumps(tr))
        out_tree["drafts"] = {}
        T = int(out_tree.get("steps") or 50)

        for bid, b in out_tree.get("branches", {}).items():
            b["final_image"] = _convert(b.get("final_image"), max_w=896, quality=80)
            b["draft"] = _convert(b.get("draft_view") or b.get("draft"), max_w=640, quality=78)
            b["draft_view"] = b["draft"]
            b["mask"] = _convert(b.get("mask"), max_w=256, quality=85)
            b["mask_overlay"] = _convert(b.get("mask_overlay"), max_w=640, quality=80)
            b["diff_vs_parent"] = _convert(b.get("diff_vs_parent"), max_w=640, quality=78)

            new_frames = []
            for f in b.get("frames") or []:
                step = int(f.get("step", 0))
                if step >= T and b.get("final_image"):
                    rel_w = b["final_image"]
                else:
                    rel_w = _convert(f.get("preview") or f.get("full_preview"), max_w=448, quality=76)
                new_frames.append(
                    dict(
                        step=step,
                        sigma=f.get("sigma", 0.0),
                        preview=rel_w,
                        full_preview=rel_w,
                        has_latent=False,
                    )
                )
            b["frames"] = new_frames

        (out_case / "tree.json").write_text(json.dumps(out_tree, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

        # Tiny 144px gallery chip thumbnail
        bs = tr.get("branches", {})
        sel = bs.get(tr.get("selected_branch")) or bs.get(tr.get("root_branch"))
        thumb_rel = ""
        if sel and sel.get("final_image") and (cdir / sel["final_image"]).exists():
            thumb_p = out_case / "thumb.webp"
            _save_webp(cdir / sel["final_image"], thumb_p, max_w=144, quality=76)
            total_files += 1
            total_bytes += thumb_p.stat().st_size
            thumb_rel = f"./data/cases/{cid}/thumb.webp"

        manifest_cases.append(
            dict(
                id=cid,
                task=tr.get("task", "t2i"),
                category=tr.get("category", ""),
                prompt=tr.get("prompt", cid),
                backbone=tr.get("backbone", "flux"),
                n_branches=len(bs),
                thumb=thumb_rel,
            )
        )

    active = default_case if (default_case and any(c["id"] == default_case for c in manifest_cases)) else manifest_cases[0]["id"]
    manifest = dict(active_case=active, cases=manifest_cases)
    (out_dir / "data" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return dict(cases=len(manifest_cases), images=total_files, image_mb=round(total_bytes / (1024 * 1024), 2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build static GitHub Pages site for Code as Pixels Studio.")
    ap.add_argument("--gallery", required=True, help="Directory containing case subfolders with tree.json")
    ap.add_argument("--out", required=True, help="Output directory for the static site")
    ap.add_argument("--default-case", default=None, help="Optional initial active case ID")
    args = ap.parse_args()
    stats = build_static_site(Path(args.gallery), Path(args.out), default_case=args.default_case)
    print(f"Built GitHub Pages site at {args.out}: {stats['cases']} cases, {stats['images']} WebP images ({stats['image_mb']} MB)")


if __name__ == "__main__":
    main()
