#!/usr/bin/env python3
"""Run Marginalia PostgreSQL migrations from the project root.

Usage:
    python scripts/migrate.py
    python scripts/migrate.py --check
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.migrate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
