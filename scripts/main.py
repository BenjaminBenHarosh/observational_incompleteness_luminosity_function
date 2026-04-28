"""Script entrypoint for running the incompleteness CLI from repo root."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CACHE = ROOT / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE.resolve()))

# Keep script-based runs working without editable install.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from incompleteness.cli import main


if __name__ == "__main__":
    main()

