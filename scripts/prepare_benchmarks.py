#!/usr/bin/env python3
"""Download and export standardized JSONL manifests for TI2I benchmarks.

Usage:
    python scripts/prepare_benchmarks.py --data-root ./data --benchmarks gedit_v1,imgedit_basic,risebench_pp,gedit_v2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_as_pixels.cli import main

if __name__ == "__main__":
    main(["prepare-benchmarks", *sys.argv[1:]])
