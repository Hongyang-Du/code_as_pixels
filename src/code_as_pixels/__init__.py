"""Code as Pixels: Programmatic pixel control for frozen flow-matching T2I and TI2I models."""

from __future__ import annotations

__version__ = "0.1.0"

from .backbones import (
    DEFAULT_MODEL_REPOS,
    FlowBackbone,
    LongCatImageBackbone,
    MiniMaxH3ImageBackbone,
    QwenImageBackbone,
    create_backbone,
)
from .sandbox import run_pixel_code
from .vlm import Budget, BudgetExceeded, call_vlm

__all__ = [
    "__version__",
    "Budget",
    "BudgetExceeded",
    "DEFAULT_MODEL_REPOS",
    "FlowBackbone",
    "LongCatImageBackbone",
    "MiniMaxH3ImageBackbone",
    "QwenImageBackbone",
    "call_vlm",
    "create_backbone",
    "run_pixel_code",
]
