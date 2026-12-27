"""CLI entrypoint for Phase 6.1 museum-grade reassessment of Batch 001 (no downloads)."""

from __future__ import annotations

import argparse
import asyncio
import logging

from src.curation.stage6_1_pipeline import run_phase6_1_reassessment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6.1 quality reassessment on existing Batch 001 assets.")
    parser.add_argument("--batch-id", default="batch_001")
    parser.add_argument("--force-rerender", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    report = asyncio.run(
        run_phase6_1_reassessment(batch_id=args.batch_id, force_rerender=args.force_rerender)
    )
    print("PHASE6_1_REASSESSMENT_COMPLETE")
    print(f"Assessed: {report['assets_assessed']}")
    print(f"Visual: {report['visual_quality_counts']}")
    print(f"Geometry: {report['geometry_quality_counts']}")
    print(f"Labels: {report['label_readiness_counts']}")
    print(f"Suitability: {report['curator_suitability_counts']}")


if __name__ == "__main__":
    main()
