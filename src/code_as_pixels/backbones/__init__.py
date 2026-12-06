"""Frozen white-box flow-matching backbone factory."""

from __future__ import annotations

from .flow import (
    DEFAULT_MODEL_REPOS,
    FlowBackbone,
    Hook,
    LongCatImageBackbone,
    MiniMaxH3ImageBackbone,
    QwenImageBackbone,
    ReinjectPolicy,
    TrajectoryState,
    downsample_mask,
    encode_text_lowvram,
    offload_heavy_text_encoders,
    resolve_model_source,
    vel_cfg,
)


def create_backbone(kind: str, **kwargs):
    """Instantiate a frozen white-box flow backbone (`flux`, `qwen`, `longcat`, or `h3`)."""
    kind = kind.lower()
    if kind == "qwen":
        return QwenImageBackbone(**kwargs)
    if kind == "longcat":
        return LongCatImageBackbone(**kwargs)
    if kind == "h3":
        return MiniMaxH3ImageBackbone(**kwargs)
    if kind == "flux":
        return FlowBackbone("flux", **kwargs)
    raise ValueError(f"Unsupported backbone {kind!r}. Choose from: flux, qwen, longcat, h3.")


__all__ = [
    "DEFAULT_MODEL_REPOS",
    "FlowBackbone",
    "Hook",
    "LongCatImageBackbone",
    "MiniMaxH3ImageBackbone",
    "QwenImageBackbone",
    "ReinjectPolicy",
    "TrajectoryState",
    "create_backbone",
    "downsample_mask",
    "encode_text_lowvram",
    "offload_heavy_text_encoders",
    "resolve_model_source",
    "vel_cfg",
]
