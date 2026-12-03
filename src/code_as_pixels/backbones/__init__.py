"""Frozen white-box flow-matching backbone factory."""

from __future__ import annotations

from .flow import (
    DEFAULT_MODEL_REPOS,
    FlowBackbone,
    Hook,
    LongCatImageBackbone,
    QwenImageBackbone,
    ReinjectPolicy,
    TrajectoryState,
    downsample_mask,
    encode_text_lowvram,
    offload_heavy_text_encoders,
    resolve_model_source,
    vel_cfg,
)
from .flux2 import FLUX2_SETTINGS, Flux2Backbone


def create_backbone(kind: str, **kwargs):
    """Instantiate a frozen white-box flow backbone (`flux`, `qwen`, `longcat`, `sd35`, or `flux2`)."""
    kind = kind.lower()
    if kind == "qwen":
        return QwenImageBackbone(**kwargs)
    if kind == "longcat":
        return LongCatImageBackbone(**kwargs)
    if kind == "flux2":
        return Flux2Backbone(**kwargs)
    if kind in ("flux", "sd35"):
        return FlowBackbone(kind, **kwargs)
    raise ValueError(f"Unsupported backbone {kind!r}. Choose from: flux, qwen, longcat, sd35, flux2.")


__all__ = [
    "DEFAULT_MODEL_REPOS",
    "FLUX2_SETTINGS",
    "FlowBackbone",
    "Flux2Backbone",
    "Hook",
    "LongCatImageBackbone",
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
