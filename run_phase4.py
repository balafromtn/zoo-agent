"""CLI entrypoint for Phase 4 semantic + visual 3D candidate verification (NO binary downloads)."""

from __future__ import annotations

import argparse
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import sys

import httpx

from src.config import LOG_FILE, ensure_directories
from src.curation.verification_pipeline import (
    BENCHMARK_REFERENCE_IDS,
    regenerate_phase4_exports_from_store,
    run_phase4_verification,
)
from src.llm_client import check_ollama_health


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


async def _verify_ollama() -> bool:
    async with httpx.AsyncClient(timeout=10.0) as client:
        return await check_ollama_health(client)


def main() -> None:
    _setup_logging()
    parser = argparse.ArgumentParser(
        description="Phase 4: Semantic & Visual verification of Phase 3 candidates (NO 3D downloads)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", action="store_true", help="Run curated 36-reference diverse benchmark.")
    group.add_argument("--all", action="store_true", help="Run full verification across all 362 references.")
    group.add_argument("--limit", type=int, help="Run first N eligible references.")
    group.add_argument("--refs", type=str, help="Comma-separated Reference IDs (e.g. MUS-309,MUS-349).")
    group.add_argument(
        "--export-from-sqlite",
        action="store_true",
        help="Regenerate Phase 4 JSON exports and duplicate groups directly from SQLite without Ollama.",
    )
    parser.add_argument("--refresh", action="store_true", help="Re-run even if already verified.")
    parser.add_argument("--max-semantic", type=int, default=5, help="Max Stage B candidates per reference.")
    parser.add_argument("--max-vision", type=int, default=3, help="Max Stage C vision previews per reference.")
    args = parser.parse_args()

    if args.export_from_sqlite:
        report = regenerate_phase4_exports_from_store()
    else:
        if not asyncio.run(_verify_ollama()):
            raise SystemExit("Ollama is not reachable or qwen3.5:4b is unavailable. Start 'ollama serve' first.")

        ref_ids = None
        limit = None
        benchmark_mode = False
        if args.benchmark:
            ref_ids = BENCHMARK_REFERENCE_IDS
            benchmark_mode = True
        elif args.refs:
            ref_ids = [r.strip() for r in args.refs.split(",") if r.strip()]
        elif args.limit is not None:
            limit = args.limit

        report = asyncio.run(
            run_phase4_verification(
                reference_ids=ref_ids,
                limit=limit,
                max_semantic_per_ref=args.max_semantic,
                max_vision_per_ref=args.max_vision,
                refresh=args.refresh,
                benchmark_mode=benchmark_mode,
            )
        )

    print("\n" + "=" * 88)
    print(f"PHASE 4 VERIFICATION REPORT (MODE={report.get('mode')})")
    print("=" * 88)
    for k in (
        "references_targeted",
        "candidates_examined",
        "candidates_semantically_verified",
        "candidates_visually_verified",
        "candidates_unavailable_previews",
        "preview_cache_entries",
        "screening_tier_counts",
        "scientific_match_class_counts",
        "verification_status_counts",
        "license_classification_counts",
        "duplicate_groups_count",
        "duplicate_status_counts",
        "references_with_verified_relevant",
        "references_with_no_promising_candidates_count",
        "error_count",
        "elapsed_seconds",
    ):
        print(f"  {k:<46}: {report.get(k)}")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
