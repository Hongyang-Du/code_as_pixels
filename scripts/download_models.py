#!/usr/bin/env python3
"""Download frozen flow-matching backbones from HuggingFace Hub.

Usage:
    python scripts/download_models.py flux qwen
    python scripts/download_models.py all --local-dir ./models
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_as_pixels.cli import main

if __name__ == "__main__":
    main(["download-models", *sys.argv[1:]])
