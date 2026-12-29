"""CLI entrypoint for Phase 6.2 calibration reassessment & Batch 002 readiness audit (no downloads)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.stage6_2_pipeline import run_phase6_2_calibration


def main() -> None:
    configure_logging(include_file=False)
    report = asyncio.run(run_phase6_2_calibration(batch_id="batch_001"))
    print("PHASE6_2_CALIBRATION_COMPLETE")
    print(f"Reassessed: {report['assets_reassessed']} | Changed: {report['reclassified_count']}")
    print(f"Visual: {report['visual_quality_counts']}")
    print(f"Geometry: {report['geometry_quality_counts']}")
    print(f"Labels: {report['label_readiness_counts']}")
    print(f"Suitability: {report['curator_suitability_counts']}")
    print(f"Ready for Batch 002: {report['ready_for_batch_002']} (proposed={report['batch002_readiness']['proposed_count']}, alts={report['batch002_readiness']['alternatives_count']})")


if __name__ == "__main__":
    main()
