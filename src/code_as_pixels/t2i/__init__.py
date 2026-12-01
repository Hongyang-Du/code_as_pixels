"""Text-to-Image (T2I) closed-loop programmatic pixel control."""

from .engine import T2I_BACKBONE_DEFAULTS, T2IConfig
from .runner import run_t2i_batch, run_t2i_single
from .strategies import STRATEGIES, run_adaptive, run_filmstrip, run_multi_proposal

__all__ = [
    "STRATEGIES",
    "T2IConfig",
    "T2I_BACKBONE_DEFAULTS",
    "run_adaptive",
    "run_filmstrip",
    "run_multi_proposal",
    "run_t2i_batch",
    "run_t2i_single",
]
