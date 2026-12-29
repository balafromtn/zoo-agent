"""Run Phase 6.2.1 Batch 002 Scientific Shortlist Correction (Zero Downloads)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CACHE_DIR, EXPORTS_DIR
from src.curation.stage6_2_1_shortlist import (
    build_phase6_2_1_corrected_shortlist,
    export_phase6_2_1_deliverables,
)
from src.curation.store import CurationStore


def main() -> int:
    store = CurationStore(CACHE_DIR / "agent_cache.sqlite")
    try:
        payload = build_phase6_2_1_corrected_shortlist(store)
        paths = export_phase6_2_1_deliverables(payload, EXPORTS_DIR)
        print(
            json.dumps(
                {
                    "summary": payload["summary"],
                    "exports": {k: str(v) for k, v in paths.items()},
                },
                indent=2,
            )
        )
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
