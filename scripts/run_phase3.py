"""CLI entrypoint for Phase 3 multi-source 3D discovery (DISCOVERY ONLY)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.discovery_pipeline import run_phase3_discovery


def main() -> None:
    configure_logging(include_file=True)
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
