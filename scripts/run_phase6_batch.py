"""CLI entrypoint for Phase 6 controlled batch expansion (default: Batch 1, 25 assets only)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.stage6_pipeline import run_phase6_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Phase 6 expansion batch.")
    parser.add_argument("--batch-id", default="batch_001", help="Staging batch identifier (default: batch_001)")
    parser.add_argument("--batch-size", type=int, default=25, help="Max assets in this batch (default: 25)")
    args = parser.parse_args()

    configure_logging(include_file=False)
    report = asyncio.run(run_phase6_batch(batch_id=args.batch_id, batch_size=args.batch_size))
    print(f"PHASE6_{args.batch_id.upper()}_COMPLETE")
    print(f"Selected: {report['selected_count']}")
    print(f"Downloads: {report['download_status_counts']}")
    print(f"Technical: {report['technical_status_counts']}")
    print(f"Scientific: {report['scientific_match_class_counts']}")
    print(f"Disk MB: {report['disk_usage']}")


if __name__ == "__main__":
    main()
