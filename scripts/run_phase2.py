"""Phase 2 runner: Ingest Museum_Ready_to_Scrape_Reference.xlsx and resolve identities."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import sys
import time

import httpx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import EXPORTS_DIR, USER_AGENT, configure_logging, ensure_directories
from src.curation.excel_ingest import DEFAULT_REFERENCE_XLSX, IngestionReport, ingest_reference_excel
from src.curation.identity import GBIFStats, resolve_excel_row
from src.curation.models import NormalizedSpecimenRecord
from src.curation.store import CurationStore

configure_logging(include_file=False)
logger = logging.getLogger("phase2_resolve")


async def run_phase2(
    xlsx_path: Path = DEFAULT_REFERENCE_XLSX,
    store: CurationStore | None = None,
) -> tuple[list[NormalizedSpecimenRecord], IngestionReport, GBIFStats]:
    ensure_directories()
    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        rows, ingest_report = ingest_reference_excel(xlsx_path)
        logger.info(
            "Ingested %d rows (%d unique Reference_IDs) | Routing: %s",
            ingest_report.total_rows,
            ingest_report.unique_reference_ids,
            ingest_report.routing_counts,
        )

        stats = GBIFStats()
        sem = asyncio.Semaphore(5)

        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=20.0) as client:
            async def _bounded(row):
                async with sem:
                    return await resolve_excel_row(row, client, active_store, stats)

            resolved = await asyncio.gather(*[_bounded(r) for r in rows])

        active_store.upsert_identities(resolved)

        out_json = EXPORTS_DIR / "phase2_normalized_identities.json"
        out_json.write_text(
            json.dumps([r.model_dump(by_alias=True) for r in resolved], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - t0
        logger.info(
            "Phase 2 complete in %.1fs | Saved %d records to SQLite & %s",
            elapsed,
            len(resolved),
            out_json,
        )
        return resolved, ingest_report, stats
    finally:
        if own_store:
            active_store.close()


if __name__ == "__main__":
    records, rep, gstats = asyncio.run(run_phase2())
    from collections import Counter
    print("\n=== PHASE 2 SUMMARY ===")
    print("Rows ingested:", rep.total_rows, "| Unique IDs:", rep.unique_reference_ids)
    print("Routing:", rep.routing_counts)
    print("Resolution status:", dict(Counter(r.resolution_status for r in records)))
    print("Identity type:", dict(Counter(r.identity_type for r in records)))
    print("Asset class:", dict(Counter(r.asset_class for r in records)))
    print(
        f"GBIF live_requests={gstats.live_requests} cache_hits={gstats.cache_hits} "
        f"matches={gstats.matches} synonyms={gstats.synonyms_resolved} errors={gstats.errors}"
    )
