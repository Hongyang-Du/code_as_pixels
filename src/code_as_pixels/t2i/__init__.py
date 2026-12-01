"""Text-to-Image (T2I) closed-loop programmatic pixel control."""

from .engine import T2I_BACKBONE_DEFAULTS, T2IConfig
from .runner import run_t2i_batch, run_t2i_single
from .strategies import STRATEGIES, run_adaptive, run_filmstrip, run_multi_proposal
from .tree import TrajectoryTreeSession, export_standalone_html, import_t2i_trace_to_tree

__all__ = [
    "STRATEGIES",
    "T2IConfig",
    "T2I_BACKBONE_DEFAULTS",
    "TrajectoryTreeSession",
    "export_standalone_html",
    "import_t2i_trace_to_tree",
    "run_adaptive",
    "run_filmstrip",
    "run_multi_proposal",
    "run_t2i_batch",
    "run_t2i_single",
]
