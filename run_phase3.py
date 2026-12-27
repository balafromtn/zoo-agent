"""CLI entrypoint for Phase 3 multi-source 3D discovery (DISCOVERY ONLY)."""

from __future__ import annotations

import argparse
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import sys

from src.config import LOG_FILE, ensure_directories
from src.curation.discovery_pipeline import run_phase3_discovery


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
    parser = argparse.ArgumentParser(description="Phase 3: Multi-source 3D model discovery (DISCOVERY ONLY)")
    parser.add_argument("--refresh", action="store_true", help="Re-search all eligible references.")
    parser.add_argument("--retry-429", action="store_true", help="Clear and re-search references that hit HTTP 429.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of references.")
    args = parser.parse_args()

    report = asyncio.run(run_phase3_discovery(refresh=args.refresh, retry_429=args.retry_429, limit=args.limit))
    print("\n" + "=" * 88)
    print("PHASE 3 MULTI-SOURCE DISCOVERY REPORT (DISCOVERY ONLY)")
    print("=" * 88)
    for key in (
        "total_eligible_references",
        "references_searched",
        "references_with_candidates",
        "references_with_retained_candidates",
        "references_with_no_candidates",
        "total_candidates_stored",
        "duplicates_collapsed",
        "candidates_per_source",
        "candidate_status_counts",
        "downloadable_status_counts",
        "preliminary_classification_counts",
        "missing_metadata_stats",
        "api_errors_total",
        "rate_limit_429_count",
        "references_requiring_manual_attention_count",
        "elapsed_seconds",
    ):
        print(f"  {key:<42}: {report.get(key)}")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
