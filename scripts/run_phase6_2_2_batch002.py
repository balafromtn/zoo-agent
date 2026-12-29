"""CLI entrypoint for Phase 6.2.2 Controlled Batch 002 Acquisition & Quality Assessment."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.stage6_2_2_acquisition import run_phase6_2_2_batch002


def main() -> None:
    configure_logging(include_file=False)
    report = asyncio.run(run_phase6_2_2_batch002())
    print("PHASE6_2_2_BATCH002_COMPLETE")
    print(f"Acquired: {report['acquired_count']}/{report['approved_target_count']} | Failed/Rejected: {report['failed_or_rejected_count']}")
    print(f"Downloads: {report['download_status_counts']}")
    print(f"Technical: {report['technical_status_counts']}")
    print(f"Geometry: {report['geometry_quality_counts']}")
    print(f"Visual: {report['visual_quality_counts']}")
    print(f"Anatomical Integrity: {report['anatomical_integrity_counts']}")
    print(f"Labels: {report['label_readiness_counts']}")
    print(f"Suitability: {report['suitability_counts']}")
    print(f"Disk MB: {report['disk_usage']}")


if __name__ == "__main__":
    main()
