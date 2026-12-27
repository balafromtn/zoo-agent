"""Phase 3 orchestrator: multi-source 3D discovery without downloading model binaries."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import httpx

from src.config import EXPORTS_DIR, USER_AGENT, ensure_directories
from src.curation.discovery_filter import apply_initial_filter, compute_metadata_completeness
from src.curation.discovery_models import (
    DiscoveredCandidate,
    SourceSearchError,
    make_candidate_id,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.sources import (
    MorphoMuseuMAdapter,
    MorphoSourceAdapter,
    SketchfabAdapter,
    Smithsonian3DAdapter,
    SourceAdapter,
)
from src.curation.store import CurationStore

logger = logging.getLogger("phase3_discovery")

DEFAULT_PHASE2_JSON = EXPORTS_DIR / "phase2_normalized_identities.json"


def load_eligible_identities(phase2_json: Path = DEFAULT_PHASE2_JSON) -> tuple[list[NormalizedSpecimenRecord], int]:
    """Load Phase 2 normalized records and return (362 eligible 3D candidates, total_phase2_count)."""
    raw = json.loads(Path(phase2_json).read_text(encoding="utf-8"))
    all_records = [NormalizedSpecimenRecord.model_validate(item) for item in raw]
    eligible = [r for r in all_records if r.routing_action == "identity_resolution"]
    return eligible, len(all_records)


def deduplicate_candidates(
    candidates: list[DiscoveredCandidate],
) -> tuple[list[DiscoveredCandidate], int]:
    """Deduplicate by (source_name, source_model_id) and canonical normalized URL.

    Never deduplicates distinct models merely because titles are similar.
    """
    seen_source_keys: set[tuple[str, str]] = set()
    seen_urls: set[str] = set()
    unique: list[DiscoveredCandidate] = []
    dup_count = 0

    for cand in candidates:
        skey = (cand.source_name, cand.source_model_id.lower().strip())
        norm_url = cand.model_url.rstrip("/").lower().strip()
        if skey in seen_source_keys or (norm_url and norm_url in seen_urls):
            dup_count += 1
            continue
        seen_source_keys.add(skey)
        if norm_url:
            seen_urls.add(norm_url)
        unique.append(cand)

    return unique, dup_count


def _identity_signature(identity: NormalizedSpecimenRecord) -> tuple[str, ...]:
    return (
        identity.identity_type,
        (identity.normalized_common_name or "").lower(),
        (identity.accepted_scientific_name or "").lower(),
        (identity.anatomical_target or "").lower(),
        identity.original_name.lower().strip(),
    )


def _clone_candidates_for_reference(
    template_cands: list[DiscoveredCandidate],
    identity: NormalizedSpecimenRecord,
) -> list[DiscoveredCandidate]:
    cloned: list[DiscoveredCandidate] = []
    for c in template_cands:
        cloned.append(
            c.model_copy(
                update={
                    "candidate_id": make_candidate_id(
                        identity.reference_id, c.source_name, c.source_model_id
                    ),
                    "reference_id": identity.reference_id,
                }
            )
        )
    return cloned


async def discover_for_identity(
    client: httpx.AsyncClient,
    identity: NormalizedSpecimenRecord,
    adapters: list[SourceAdapter],
) -> tuple[list[DiscoveredCandidate], list[SourceSearchError], int]:
    """Search all adapters concurrently for one Phase 2 identity (no file downloads)."""
    results = await asyncio.gather(*[adapter.discover(client, identity) for adapter in adapters])

    raw_candidates: list[DiscoveredCandidate] = []
    all_errors: list[SourceSearchError] = []
    for cands, errs in results:
        raw_candidates.extend(cands)
        all_errors.extend(errs)

    deduped, dup_count = deduplicate_candidates(raw_candidates)

    enriched: list[DiscoveredCandidate] = []
    for cand in deduped:
        completeness = compute_metadata_completeness(cand)
        status, signals = apply_initial_filter(identity, cand)
        merged_signals = {**cand.initial_match_signals, **signals}
        enriched.append(
            cand.model_copy(
                update={
                    "metadata_completeness": completeness,
                    "candidate_status": status,
                    "initial_match_signals": merged_signals,
                }
            )
        )

    return enriched, all_errors, dup_count


def build_discovery_report(
    eligible: list[NormalizedSpecimenRecord],
    searched_ids: set[str],
    all_candidates: list[DiscoveredCandidate],
    all_errors: list[dict[str, Any]],
    total_duplicates_removed: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    by_ref: dict[str, list[DiscoveredCandidate]] = {r.reference_id: [] for r in eligible}
    for c in all_candidates:
        if c.reference_id in by_ref:
            by_ref[c.reference_id].append(c)

    refs_with_cands = sum(1 for v in by_ref.values() if v)
    refs_with_retained = sum(
        1 for v in by_ref.values() if any(c.candidate_status == "RETAINED_FOR_VERIFICATION" for c in v)
    )
    refs_no_cands = [r.reference_id for r in eligible if not by_ref[r.reference_id]]

    source_counts = dict(Counter(c.source_name for c in all_candidates))
    status_counts = dict(Counter(c.candidate_status for c in all_candidates))
    dl_counts = dict(Counter(c.downloadable_status for c in all_candidates))
    prelim_counts = dict(
        Counter(str(c.initial_match_signals.get("preliminary_classification") or "UNKNOWN") for c in all_candidates)
    )

    total_c = len(all_candidates) or 1
    missing_meta = {
        "missing_description": sum(1 for c in all_candidates if not (c.model_description or "").strip()),
        "missing_creator": sum(1 for c in all_candidates if not (c.creator or "").strip()),
        "missing_preview_image": sum(1 for c in all_candidates if not (c.preview_image_url or "").strip()),
        "missing_license": sum(1 for c in all_candidates if not (c.license or "").strip()),
        "missing_tags": sum(1 for c in all_candidates if not c.source_tags),
        "avg_metadata_completeness": round(
            sum(c.metadata_completeness for c in all_candidates) / total_c, 3
        ) if all_candidates else 0.0,
    }

    license_counts = dict(Counter((c.license or "UNSPECIFIED") for c in all_candidates).most_common(15))
    err_by_source = dict(Counter(str(e.get("source_name")) for e in all_errors))
    err_by_type = dict(Counter(str(e.get("error_type")) for e in all_errors))
    rate_limits = sum(1 for e in all_errors if e.get("status_code") == 429)

    manual_attention_refs = [
        {
            "reference_id": r.reference_id,
            "original_name": r.original_name,
            "resolution_status": r.resolution_status,
            "reason": (
                "no_candidates_discovered"
                if not by_ref[r.reference_id]
                else "all_candidates_filtered_initial"
            ),
        }
        for r in eligible
        if not any(c.candidate_status == "RETAINED_FOR_VERIFICATION" for c in by_ref[r.reference_id])
    ]

    per_ref_counts = {
        ref_id: {
            "total": len(cands),
            "retained": sum(1 for c in cands if c.candidate_status == "RETAINED_FOR_VERIFICATION"),
            "filtered_initial": sum(1 for c in cands if c.candidate_status == "FILTERED_OUT_INITIAL"),
            "sources": sorted({c.source_name for c in cands}),
        }
        for ref_id, cands in by_ref.items()
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "total_eligible_references": len(eligible),
        "references_searched": len(searched_ids & {r.reference_id for r in eligible}),
        "references_with_candidates": refs_with_cands,
        "references_with_retained_candidates": refs_with_retained,
        "references_with_no_candidates": len(refs_no_cands),
        "total_candidates_stored": len(all_candidates),
        "duplicates_collapsed": total_duplicates_removed,
        "candidates_per_source": source_counts,
        "candidate_status_counts": status_counts,
        "downloadable_status_counts": dl_counts,
        "preliminary_classification_counts": prelim_counts,
        "missing_metadata_stats": missing_meta,
        "top_licenses": license_counts,
        "api_errors_total": len(all_errors),
        "rate_limit_429_count": rate_limits,
        "errors_by_source": err_by_source,
        "errors_by_type": err_by_type,
        "references_requiring_manual_attention_count": len(manual_attention_refs),
        "references_requiring_manual_attention": manual_attention_refs,
        "per_reference_counts": per_ref_counts,
        "excluded_unverified_sources": {
            "nih_3d": "Excluded: no public search REST API documented (/api/* and /explore return HTTP 404).",
            "digimorph": "Excluded: no public API and web directory returns HTTP 403 Forbidden.",
        },
    }


async def run_phase3_discovery(
    phase2_json: Path = DEFAULT_PHASE2_JSON,
    store: CurationStore | None = None,
    adapters: list[SourceAdapter] | None = None,
    refresh: bool = False,
    retry_429: bool = False,
    limit: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run Phase 3 multi-source discovery across eligible references (DISCOVERY ONLY)."""
    ensure_directories()
    own_store = store is None
    active_store = store or CurationStore()
    active_adapters = adapters or [
        SketchfabAdapter(),
        MorphoSourceAdapter(),
        Smithsonian3DAdapter(),
        MorphoMuseuMAdapter(),
    ]
    source_names = [a.source_name for a in active_adapters]
    t0 = time.perf_counter()

    try:
        eligible, total_p2 = load_eligible_identities(phase2_json)
        if limit is not None:
            eligible = eligible[:limit]
        if retry_429 and not refresh:
            err_refs = active_store.references_with_429_errors()
            if err_refs:
                logger.info("Clearing %d references with 429 errors for retry: %s", len(err_refs), err_refs)
                active_store.clear_discovery_for_references(err_refs)
        already_searched = set() if refresh else active_store.searched_reference_ids()
        logger.info(
            "Phase 3 Discovery | Phase2 total=%d | Eligible=%d | Already searched=%d | Sources=%s",
            total_p2,
            len(eligible),
            len(already_searched & {r.reference_id for r in eligible}),
            source_names,
        )

        # In-memory reuse across identical normalized names inside the same run
        # (e.g., 4x SPONGE rows get individual candidate rows without hammering APIs 4x)
        sig_cache: dict[tuple[str, ...], list[DiscoveredCandidate]] = {}
        total_dups = 0

        client_kwargs: dict[str, Any] = {
            "headers": {"User-Agent": USER_AGENT},
            "timeout": 25.0,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            for idx, identity in enumerate(eligible, start=1):
                if identity.reference_id in already_searched:
                    continue

                sig = _identity_signature(identity)
                if sig in sig_cache:
                    cands = _clone_candidates_for_reference(sig_cache[sig], identity)
                    errs: list[SourceSearchError] = []
                    dups = 0
                else:
                    cands, errs, dups = await discover_for_identity(client, identity, active_adapters)
                    if not errs:
                        sig_cache[sig] = cands
                total_dups += dups

                active_store.save_discovery_batch(identity.reference_id, source_names, cands, errs)
                if idx % 25 == 0 or idx == len(eligible):
                    logger.info(
                        "Progress %d/%d | %s (%s) -> %d candidates (%d retained, %d errs)",
                        idx,
                        len(eligible),
                        identity.reference_id,
                        identity.original_name,
                        len(cands),
                        sum(1 for c in cands if c.candidate_status == "RETAINED_FOR_VERIFICATION"),
                        len(errs),
                    )

        all_cands = active_store.all_candidates()
        eligible_ids = {r.reference_id for r in eligible}
        eligible_cands = [c for c in all_cands if c.reference_id in eligible_ids]
        all_errs = [e for e in active_store.all_discovery_errors() if e.get("reference_id") in eligible_ids]
        searched_ids = active_store.searched_reference_ids()

        report = build_discovery_report(
            eligible=eligible,
            searched_ids=searched_ids,
            all_candidates=eligible_cands,
            all_errors=all_errs,
            total_duplicates_removed=total_dups,
            elapsed_seconds=time.perf_counter() - t0,
        )

        # Write machine-readable JSON outputs only when running full/normal export
        if limit is None:
            report_path = EXPORTS_DIR / "phase3_discovery_report.json"
            cands_path = EXPORTS_DIR / "phase3_candidates.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            cands_path.write_text(
                json.dumps([c.model_dump() for c in eligible_cands], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Wrote %s and %s", report_path.name, cands_path.name)

        return report
    finally:
        if own_store:
            active_store.close()
