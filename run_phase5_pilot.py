"""CLI entrypoint for Phase 5 controlled 10-asset staging pilot (STOP after 10 assets)."""

from __future__ import annotations

import asyncio
import logging
from logging.handlers import RotatingFileHandler
import sys

from src.config import LOG_FILE, ensure_directories
from src.curation.stage5_pipeline import run_phase5_pilot


def _setup_logging() -> None:
    ensure_directories()
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for h in (
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"),
    ):
        h.setLevel(logging.INFO)
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> None:
    _setup_logging()
    report = asyncio.run(run_phase5_pilot())
    print("\n" + "=" * 88)
    print("PHASE 5 CONTROLLED 10-ASSET PILOT REPORT (STAGING ONLY)")
    print("=" * 88)
    for k in (
        "staging_directory",
        "blender_version",
        "download_status_counts",
        "technical_status_counts",
        "total_staged_mb",
        "previews_generated_count",
        "elapsed_seconds",
    ):
        print(f"  {k:<36}: {report.get(k)}")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
