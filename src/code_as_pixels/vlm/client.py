"""Unified structured-output VLM client supporting OpenAI Responses API, Anthropic Messages API, and hardened Codex CLI."""

from __future__ import annotations

import base64
import io
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from .budget import Budget, BudgetExceeded

# Hardened read-only Codex flags: disables web search, shell/file/browser/app/multi-agent tools so
# the model only sees the provided prompt text and attached neutral preview images.
CODEX_HARDEN_FLAGS: list[str] = [
    "--ignore-user-config",
    "--ignore-rules",
    "-c",
    'web_search="disabled"',
] + [
    x
    for feat in (
        "shell_tool",
        "unified_exec",
        "apps",
        "plugins",
        "remote_plugin",
        "browser_use",
        "browser_use_external",
        "browser_use_full_cdp_access",
        "computer_use",
        "in_app_browser",
        "image_generation",
        "view_image",
        "skill_search",
        "skill_mcp_dependency_install",
        "memories",
        "multi_agent",
        "tool_suggest",
        "hooks",
        "in_app_local_automation",
        "workspace_dependencies",
        "plugin_sharing",
        "worktrees",
        "sleep_tool",
        "goals",
    )
    for x in ("--disable", feat)
]

CODEX_ALLOWED_EVENTS = {
    "thread.started",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "item.started",
    "item.updated",
    "item.completed",
    "error",
}
CODEX_ALLOWED_ITEMS = {"reasoning", "agent_message"}


class CodexToolUse(SystemExit):
    """Raised when a codex event stream shows an unexpected tool call (fail-closed)."""


def audit_codex_events(lines: list[str]) -> list[str]:
    """Audit a `codex exec --json` event stream; return list of violations (empty = clean)."""
    bad: list[str] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            bad.append(f"non-JSON line: {ln[:120]}")
            continue
        t = ev.get("type", "")
        if t not in CODEX_ALLOWED_EVENTS:
            bad.append(f"event type {t!r}")
        item = ev.get("item")
        if isinstance(item, dict):
            it = item.get("type", item.get("item_type", ""))
            # Allow Codex's own WebSocket->HTTPS transport fallback notice (not a tool call).
            if it == "error" and str(item.get("message", "")).startswith(
                "Falling back from WebSockets to HTTPS transport"
            ):
                continue
            if it not in CODEX_ALLOWED_ITEMS:
                bad.append(f"item type {it!r}")
    return bad


def _png_data_url(path: Path) -> str:
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def call_codex(
    prompt: str,
    images: list[Path],
    schema: dict,
    timeout: int = 240,
    model: str = "gpt-6.2-sol",
    reasoning: str = "medium",
    retries: int = 3,
    stream_log_path: Path | None = None,
) -> dict:
    """Invoke hardened read-only `codex exec` with JSON schema output and fail-closed event auditing."""
    last_err = ""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as chome:
            tdp = Path(td)
            sp = tdp / "schema.json"
            op = tdp / "out.json"
            empty = tdp / "cwd"
            empty.mkdir()
            sp.write_text(json.dumps(schema))

            auth_src = Path.home() / ".codex" / "auth.json"
            if auth_src.exists():
                shutil.copy2(auth_src, Path(chome) / "auth.json")

            env = dict(os.environ)
            env["CODEX_HOME"] = chome

            cmd = [
                "codex",
                "exec",
                "--ephemeral",
                "-s",
                "read-only",
                "--skip-git-repo-check",
                *CODEX_HARDEN_FLAGS,
                "-C",
                str(empty),
                "--json",
                "--output-schema",
                str(sp),
                "-o",
                str(op),
            ]
            if model:
                cmd.extend(["-m", model])
            if reasoning:
                cmd.extend(["-c", f"model_reasoning_effort={reasoning}"])
            cmd.append("-")  # prompt via stdin (placed before --image flags)
            for idx, im in enumerate(images):
                neutral = tdp / f"image{idx}.png"
                with Image.open(im) as pil_im:
                    pil_im.convert("RGB").save(neutral, format="PNG")
                cmd.append(f"--image={neutral}")

            try:
                res = subprocess.run(
                    cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=str(empty), env=env
                )
                stdout = res.stdout
            except subprocess.TimeoutExpired as e:
                res = None
                stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
                last_err = f"timeout after {timeout}s"

            if stream_log_path is not None:
                stream_log_path.parent.mkdir(parents=True, exist_ok=True)
                suff = f".try{attempt}.jsonl" if attempt > 0 else ".jsonl"
                stream_log_path.with_suffix(suff).write_text(stdout)

            bad = audit_codex_events(stdout.splitlines())
            if bad:
                raise CodexToolUse(f"codex tool event violation: {bad[:5]}")

            if res is not None:
                try:
                    if res.returncode == 0 and op.exists():
                        return json.loads(op.read_text())
                    last_err = f"rc={res.returncode}: {(res.stderr or res.stdout)[-1000:]}"
                except json.JSONDecodeError as e:
                    last_err = f"invalid output JSON: {e}"

        if attempt + 1 < attempts:
            wait_s = round(10 * (2**attempt) + random.uniform(0.0, 5.0), 1)
            print(f"[vlm:codex] retry {attempt + 1}/{attempts} err={last_err[:160]} sleep={wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"codex exec failed after {attempts} attempt(s): {last_err}")


def call_openai_vlm(
    prompt: str,
    images: list[Path],
    schema: dict,
    timeout: int = 240,
    model: str = "gpt-6.2-sol",
    reasoning: str = "medium",
    retries: int = 3,
    budget: Budget | None = None,
    schema_name: str = "code_as_pixels_vlm",
    max_output_tokens: int = 12000,
) -> dict:
    """Invoke the OpenAI Responses API with strict JSON schema output and optional USD budget guard."""
    from openai import OpenAI

    base_url = os.environ.get("OPENAI_BASE_URL") or None
    client = OpenAI(timeout=timeout, base_url=base_url)

    content: list[dict] = [{"type": "input_text", "text": prompt}]
    for im in images:
        content.append({"type": "input_image", "image_url": _png_data_url(im), "detail": "high"})

    last_err = ""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        if budget is not None:
            budget.reserve(
                model,
                est_input_tokens=5000 + 2500 * len(images),
                max_output_tokens=max_output_tokens,
            )
        try:
            kwargs: dict = dict(
                model=model,
                input=[{"role": "user", "content": content}],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": schema,
                        "strict": True,
                    }
                },
                max_output_tokens=max_output_tokens,
            )
            if reasoning and reasoning.lower() not in ("none", "off"):
                kwargs["reasoning"] = {"effort": reasoning}
            r = client.responses.create(**kwargs)
            if budget is not None and getattr(r, "usage", None) is not None:
                budget.charge(model, r.usage.input_tokens, r.usage.output_tokens)
            elif budget is not None:
                budget.release()
            return json.loads(r.output_text)
        except BudgetExceeded:
            raise
        except Exception as e:
            if budget is not None:
                budget.release()
            last_err = str(e)
        if attempt + 1 < attempts:
            wait_s = round(10 * (2**attempt) + random.uniform(0.0, 5.0), 1)
            print(f"[vlm:openai] retry {attempt + 1}/{attempts} err={last_err[:160]} sleep={wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"OpenAI VLM failed after {attempts} attempt(s): {last_err}")


def _encode_anthropic_image(path: Path, max_edge: int = 1568, max_bytes: int = 3_500_000) -> tuple[str, str]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_edge:
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        raw = buf.getvalue()
        if len(raw) <= max_bytes:
            return "image/png", base64.b64encode(raw).decode("ascii")
        for q in (92, 85, 75):
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=q, optimize=True)
            raw = buf.getvalue()
            if len(raw) <= max_bytes:
                return "image/jpeg", base64.b64encode(raw).decode("ascii")
        return "image/jpeg", base64.b64encode(raw).decode("ascii")


def call_anthropic_vlm(
    prompt: str,
    images: list[Path],
    schema: dict,
    timeout: int = 240,
    model: str = "claude-fable-5-2",
    reasoning: str = "medium",
    retries: int = 3,
    budget: Budget | None = None,
    stream_log_path: Path | None = None,
    max_output_tokens: int = 16384,
) -> dict:
    """Invoke the Anthropic Messages API with structured JSON schema output and optional USD budget guard."""
    import urllib.error
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for --vlm-backend=anthropic")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    url = f"{base_url}/v1/messages"

    content: list[dict] = []
    for im in images:
        media_type, b64 = _encode_anthropic_image(Path(im))
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        })
    content.append({"type": "text", "text": prompt})

    eff = (reasoning or "").strip().lower()
    if eff == "xhigh":
        eff = "max"
    output_cfg: dict = {"format": {"type": "json_schema", "schema": schema}}
    if eff in ("low", "medium", "high", "max"):
        output_cfg["effort"] = eff

    max_tokens = int(max_output_tokens)
    last_err = ""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        if budget is not None:
            budget.reserve(
                model,
                est_input_tokens=5000 + 2500 * len(images),
                max_output_tokens=max_tokens,
            )
        payload: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "output_config": output_cfg,
            "messages": [{"role": "user", "content": content}],
        }
        if eff not in ("none", "off", "0"):
            payload["thinking"] = {"type": "adaptive"}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        retry_after = 0.0
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8")
            elapsed = round(time.time() - t0, 2)
            data = json.loads(raw_body)
            usage = data.get("usage") if isinstance(data, dict) else None
            if budget is not None and isinstance(usage, dict):
                budget.charge(
                    model,
                    int(usage.get("input_tokens", 0)),
                    int(usage.get("output_tokens", 0)),
                )
            elif budget is not None:
                budget.release()
            if stream_log_path is not None:
                stream_log_path.parent.mkdir(parents=True, exist_ok=True)
                suff = f".try{attempt}.jsonl" if attempt > 0 else ".jsonl"
                rec = {
                    "backend": "anthropic",
                    "id": data.get("id"),
                    "model": data.get("model"),
                    "stop_reason": data.get("stop_reason"),
                    "usage": usage,
                    "elapsed_s": elapsed,
                }
                stream_log_path.with_suffix(suff).write_text(json.dumps(rec) + "\n")
            if data.get("stop_reason") == "max_tokens":
                max_tokens = min(32768, max_tokens + 8192)
                last_err = f"stop_reason=max_tokens (bumping max_tokens to {max_tokens})"
            else:
                text_parts = [
                    b.get("text", "")
                    for b in (data.get("content") or [])
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                raw_text = "".join(text_parts).strip()
                if not raw_text:
                    last_err = f"empty text content (stop_reason={data.get('stop_reason')})"
                else:
                    return json.loads(raw_text)
        except BudgetExceeded:
            raise
        except urllib.error.HTTPError as e:
            if budget is not None:
                budget.release()
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                pass
            if e.code in (400, 401, 403, 404):
                raise RuntimeError(f"Anthropic VLM fatal HTTP {e.code}: {body}")
            ra = e.headers.get("retry-after") if e.headers else None
            if ra:
                try:
                    retry_after = float(ra)
                except ValueError:
                    retry_after = 0.0
            last_err = f"HTTP {e.code}: {body}"
        except Exception as e:
            if budget is not None:
                budget.release()
            last_err = str(e)

        if attempt + 1 < attempts:
            base_wait = max(retry_after, min(90.0, 5.0 * (2**attempt)))
            wait_s = round(base_wait + random.uniform(0.5, 3.5), 1)
            print(f"[vlm:anthropic] retry {attempt + 1}/{attempts} err={last_err[:160]} sleep={wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Anthropic VLM failed after {attempts} attempt(s): {last_err}")


def call_vlm(
    prompt: str,
    images: list[Path],
    schema: dict,
    backend: str = "openai",
    timeout: int = 240,
    model: str = "gpt-6.2-sol",
    reasoning: str = "medium",
    retries: int = 3,
    budget: Budget | None = None,
    stream_log_path: Path | None = None,
    schema_name: str = "code_as_pixels_vlm",
) -> dict:
    """Unified VLM entry point (`backend`: 'openai' / 'openai_api', 'anthropic' / 'anthropic_api', or 'codex')."""
    if backend in ("openai", "openai_api"):
        max_out = 16000 if (reasoning or "").strip().lower() in ("high", "xhigh") else 12000
        return call_openai_vlm(
            prompt,
            images,
            schema,
            timeout=timeout,
            model=model,
            reasoning=reasoning,
            retries=retries,
            budget=budget,
            schema_name=schema_name,
            max_output_tokens=max_out,
        )
    if backend in ("anthropic", "anthropic_api"):
        return call_anthropic_vlm(
            prompt,
            images,
            schema,
            timeout=timeout,
            model=model,
            reasoning=reasoning,
            retries=retries,
            budget=budget,
            stream_log_path=stream_log_path,
        )
    if backend == "codex":
        return call_codex(
            prompt,
            images,
            schema,
            timeout=timeout,
            model=model,
            reasoning=reasoning,
            retries=retries,
            stream_log_path=stream_log_path,
        )
    raise ValueError(f"Unknown VLM backend: {backend!r}. Choose 'openai', 'anthropic', or 'codex'.")
