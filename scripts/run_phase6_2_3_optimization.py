"""CLI entrypoint for Phase 6.2.3 Non-Destructive Museum Presentation Optimization."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import configure_logging
from src.curation.stage6_2_3_optimization import run_phase6_2_3_optimization


def main() -> None:
    configure_logging(include_file=False)
    report = asyncio.run(run_phase6_2_3_optimization())
    print("PHASE6_2_3_OPTIMIZATION_COMPLETE")
    print(f"Targets: {report['targets_processed']} | Originals Untouched: {report['original_sources_untouched']}")
    print(f"Failed/Withheld: {report['failed_optimizations_count']}")
    print(f"Updated All-11 Suitability: {report['updated_all11_suitability_counts']}")
    print(f"Dispositions: {report['disposition_counts']}")


if __name__ == "__main__":
    main()
