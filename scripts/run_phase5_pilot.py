"""CLI entrypoint for Phase 5 controlled 10-asset staging pilot (STOP after 10 assets)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.stage5_pipeline import run_phase5_pilot


def main() -> None:
    configure_logging(include_file=True)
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
