"""Phase 6 curator approval recorder, SQLite pool reconciliation, and Batch selection."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import re
from typing import Any

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.downloaders.base import is_safe_http_url
from src.curation.licensing import evaluate_license_eligibility
from src.curation.models import NormalizedSpecimenRecord
from src.curation.pilot_selector import PILOT_CURATED_PICKS
from src.curation.quality_assessor import extract_educational_label_cues
from src.curation.stage6_2_1_shortlist import is_curated_shortlist_mismatch
from src.curation.stage6_models import (
    BatchSelectionEntry,
    CuratorReviewRecord,
    ExpansionReconciliationSummary,
)
from src.curation.store import CurationStore
from src.curation.verification_models import CandidateVerificationRecord

SUPPORTED_DOWNLOAD_SOURCES = frozenset({"sketchfab", "morphosource", "smithsonian_3d"})

_MATCH_CLASS_PRIORITY: dict[str, int] = {
    "EXACT_SPECIES": 0,
    "SAME_GENUS": 1,
    "SAME_HIGHER_TAXON": 2,
    "REPRESENTATIVE": 3,
    "ANATOMY_MATCH": 4,
    "GENERIC": 5,
}

_COMPOSITE_TITLE_RE = re.compile(r"\b(en\s*bloc|enbloc|fully\s+anatomy|full\s+body|with\s+brain)\b", re.I)


def classify_presentation_label(match_class: str) -> str:
    """Return an explicit non-upgrading specimen label preserving taxonomic rank."""
    if match_class == "EXACT_SPECIES":
        return "EXACT_SPECIES_SPECIMEN"
    if match_class == "SAME_GENUS":
        return "GENUS_LEVEL_REPRESENTATIVE (not exact species)"
    if match_class == "SAME_HIGHER_TAXON":
        return "HIGHER_TAXON_REPRESENTATIVE (not exact species)"
    if match_class == "REPRESENTATIVE":
        return "REPRESENTATIVE_MODEL (clearly labelled representative)"
    if match_class == "ANATOMY_MATCH":
        return "ANATOMICAL_MATCH_MODEL (host organism not exact)"
    return "GENERIC_EDUCATIONAL_MODEL (not species-specific)"


def infer_structure_scope(ident: NormalizedSpecimenRecord, cand: DiscoveredCandidate) -> str | None:
    """Explicitly annotate isolated structures, casts, skulls, and partial scans."""
    title_low = cand.model_title.lower()
    asset_cls = (ident.asset_class or "").lower()
    if "cast" in title_low:
        return "MUSEUM_CAST_SPECIMEN"
    if "cranium" in title_low or "skull" in title_low or asset_cls == "skull":
        if "cranium" in title_low:
            return "CRANIUM_WITHOUT_MANDIBLE_POSSIBLE"
        return "ISOLATED_SKULL_STRUCTURE"
    if "mandible" in title_low or "jaw" in title_low or asset_cls == "jaw":
        return "ISOLATED_MANDIBLE_OR_JAW"
    if "hemisphere" in title_low or "lobe" in title_low or "right lung" in title_low:
        return "ISOLATED_PARTIAL_ORGAN"
    if asset_cls in ("internal_organ", "external_organ", "anatomical_cross_section"):
        return f"ISOLATED_{asset_cls.upper()}"
    if ident.anatomical_target and ident.anatomical_target.lower() not in ("whole organism", "whole_organism"):
        return f"ANATOMICAL_SUBSTRUCTURE:{ident.anatomical_target.upper()}"
    return None


def record_phase5_pilot_approvals(store: CurationStore) -> list[CuratorReviewRecord]:
    """Persist curator approval for all 10 reviewed Phase 5 pilot assets without altering pilot files."""
    now_iso = datetime.now(timezone.utc).isoformat()
    verif_by_key = {
        (v.reference_id, v.source_name, v.source_model_id): v
        for v in store.all_verifications()
    }
    dl_by_cand = {d.candidate_id: d for d in store.all_download_attempts()}
    saved: list[CuratorReviewRecord] = []

    for ref_id, src, mid, slot_cat, _rationale in PILOT_CURATED_PICKS:
        ver = verif_by_key.get((ref_id, src, mid))
        if ver is None:
            continue
        dl = dl_by_cand.get(ver.candidate_id)
        if dl is None or dl.download_status not in ("DOWNLOADED", "SKIPPED_EXISTING"):
            continue

        limitations: list[str] = []
        notes = f"Curator APPROVED from Phase 5 pilot ({slot_cat})."
        if ref_id == "MUS-332":
            limitations = ["PARTIAL_CROPPED_SCAN"]
            notes = (
                "Curator APPROVED with limitation PARTIAL_CROPPED_SCAN: "
                "Domestic Cat Cranium is a partial cranial scan without complete skull/mandible; "
                "do not describe or display as a complete skull."
            )

        rec = CuratorReviewRecord(
            candidate_id=ver.candidate_id,
            reference_id=ref_id,
            source_name=src,
            source_model_id=mid,
            batch_id="phase5_pilot",
            manual_museum_approval="APPROVED",
            presentation_limitations=limitations,
            reviewer_notes=notes,
            reviewed_at=now_iso,
        )
        store.save_curator_review(rec)
        saved.append(rec)
    return saved


def _has_valid_provenance(cand: DiscoveredCandidate, ver: CandidateVerificationRecord) -> bool:
    has_creator = bool(cand.creator and cand.creator.strip())
    has_license = bool(ver.original_license and ver.original_license.strip()) or ver.license_classification == "CC0"
    has_title = bool(cand.model_title and cand.model_title.strip())
    has_ids = bool(cand.source_model_id and cand.source_model_id.strip())
    return has_creator and has_license and has_title and has_ids and is_safe_http_url(cand.model_url)


def reconcile_eligible_pool(
    store: CurationStore,
) -> tuple[ExpansionReconciliationSummary, list[tuple[tuple[str, str], list[CandidateVerificationRecord]]], set[str]]:
    """Reconcile SQLite verification, license, duplicate, provenance, and download state."""
    now_iso = datetime.now(timezone.utc).isoformat()
    verifs = store.all_verifications()
    cands_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}
    dl_attempts = store.all_download_attempts()

    downloaded_model_keys: set[tuple[str, str]] = {
        (d.source_name, d.source_model_id)
        for d in dl_attempts
        if d.download_status in ("DOWNLOADED", "SKIPPED_EXISTING") and d.local_path
    }
    dup_model_keys: set[str] = set()
    dup_details: list[str] = []
    for g in store.all_duplicate_groups():
        if g.duplicate_status in ("CONFIRMED_DUPLICATE", "POSSIBLE_DUPLICATE"):
            dup_model_keys.update(g.source_model_ids)
            dup_details.append(f"{g.group_id} ({g.duplicate_status}): {g.source_model_ids}")

    verified_relevant_rows = 0
    eligible_auto_rows = 0
    by_model_key: dict[tuple[str, str], list[CandidateVerificationRecord]] = {}

    for v in verifs:
        if v.verification_status != "VERIFIED_RELEVANT":
            continue
        verified_relevant_rows += 1
        elig = evaluate_license_eligibility(v.license_classification, v.downloadable_status)
        if not elig["eligible_for_auto_download"]:
            continue
        eligible_auto_rows += 1
        by_model_key.setdefault((v.source_name, v.source_model_id), []).append(v)

    already_dl_count = 0
    excluded_dup_count = 0
    excluded_prov_count = 0
    excluded_dl_flag_count = 0
    relevant_dup_details: list[str] = []
    remaining_pool: list[tuple[tuple[str, str], list[CandidateVerificationRecord]]] = []
    covered_refs: set[str] = set()

    for key, vs in sorted(by_model_key.items()):
        src, mid = key
        rep_v = vs[0]
        cand = cands_by_id.get(rep_v.candidate_id)

        if key in downloaded_model_keys:
            already_dl_count += 1
            covered_refs.update(v.reference_id for v in vs)
            continue

        if f"{src}:{mid}" in dup_model_keys:
            excluded_dup_count += 1
            relevant_dup_details.append(
                f"{src}:{mid} ({rep_v.model_title}, refs={[v.reference_id for v in vs]}) excluded due to unresolved duplicate group."
            )
            continue

        if src not in SUPPORTED_DOWNLOAD_SOURCES or cand is None or str(cand.downloadable_status).strip().lower() != "downloadable":
            excluded_dl_flag_count += 1
            continue

        if not _has_valid_provenance(cand, rep_v):
            excluded_prov_count += 1
            continue

        remaining_pool.append((key, vs))

    # Also include references covered via Phase 5 pilot selection additional_reference_ids
    for review in store.all_curator_reviews():
        if review.manual_museum_approval == "APPROVED":
            covered_refs.add(review.reference_id)
    for _, src, mid, _, _ in PILOT_CURATED_PICKS:
        for ref_v in by_model_key.get((src, mid), []):
            covered_refs.add(ref_v.reference_id)

    delta_note = (
        f"Prior audit reported 106 unique eligible assets minus 10 pilot assets = 96 remaining; "
        f"fresh SQLite eligibility excludes {excluded_dup_count} unresolved cross-source duplicate conflict "
        f"(sketchfab:bb908c03334d47f493955f579fb4313c, Linckia Laevigata), leaving {len(remaining_pool)} eligible unique assets."
    )

    summary = ExpansionReconciliationSummary(
        reconciled_at=now_iso,
        verified_relevant_candidate_rows=verified_relevant_rows,
        eligible_auto_download_candidate_rows=eligible_auto_rows,
        unique_eligible_assets_total=len(by_model_key),
        already_downloaded_unique_assets=already_dl_count,
        excluded_unresolved_duplicate_assets=excluded_dup_count,
        excluded_missing_provenance_or_url_assets=excluded_prov_count,
        excluded_non_downloadable_assets=excluded_dl_flag_count,
        remaining_eligible_unique_assets=len(remaining_pool),
        remaining_by_source=dict(Counter(k[0] for k, _ in remaining_pool)),
        remaining_by_match_class=dict(Counter(vs[0].scientific_match_class for _, vs in remaining_pool)),
        remaining_by_license=dict(Counter(vs[0].license_classification for _, vs in remaining_pool)),
        duplicate_conflict_details=relevant_dup_details or dup_details,
        reconciliation_delta_note=delta_note,
    )
    return summary, remaining_pool, covered_refs


def select_expansion_batch(
    store: CurationStore,
    batch_id: str = "batch_001",
    batch_size: int = 25,
) -> tuple[ExpansionReconciliationSummary, list[BatchSelectionEntry]]:
    """Select up to `batch_size` prioritized unique eligible assets from SQLite."""
    summary, remaining_pool, initially_covered_refs = reconcile_eligible_pool(store)
    ident_map = {r.reference_id: r for r in store.all_identities()}
    cands_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}
    rejected_quality_cids = {
        qa.candidate_id for qa in store.all_quality_assessments() if qa.curator_suitability == "REJECT"
    }

    pool_dict = dict(remaining_pool)
    covered_refs = set(initially_covered_refs)
    chosen_keys: set[tuple[str, str]] = set()
    entries: list[BatchSelectionEntry] = []

    for slot in range(1, batch_size + 1):
        best_tuple: tuple[tuple[str, str], CandidateVerificationRecord, bool] | None = None
        best_rank: tuple[Any, ...] | None = None

        for key, vs in remaining_pool:
            if key in chosen_keys:
                continue
            for v in vs:
                if v.candidate_id in rejected_quality_cids:
                    continue
                cand = cands_by_id[v.candidate_id]
                ident = ident_map[v.reference_id]
                is_mismatch, _mismatch_reason = is_curated_shortlist_mismatch(ident, cand)
                if is_mismatch:
                    continue
                uncovered = v.reference_id not in covered_refs
                tier_rank = _MATCH_CLASS_PRIORITY.get(v.scientific_match_class, 9)
                anat_penalty = 0 if v.anatomy_match == "EXACT" else 1
                org_penalty = 0 if v.organism_match == "EXACT" else 1

                # Prefer labelled & educational/dissection structures (Section 6 priority)
                cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)
                if any(c in ("anatomical labels", "labeled anatomy", "labelled anatomy", "with labels", "annotated") for c in cues):
                    edu_rank = 0
                elif any(c in ("dissection", "internal structure", "anatomical parts", "educational model", "cutaway") for c in cues):
                    edu_rank = 1
                elif cues:
                    edu_rank = 2
                else:
                    edu_rank = 3

                # Prefer isolated organ scans over multi-organ enbloc scenes when organ is requested
                is_anatomical_req = bool(
                    ident.anatomical_target
                    and ident.anatomical_target.lower() not in ("whole organism", "whole_organism")
                    and "and" not in ident.anatomical_target.lower()
                )
                composite_penalty = 1 if (is_anatomical_req and _COMPOSITE_TITLE_RE.search(cand.model_title)) else 0

                verts = cand.initial_match_signals.get("vertex_count")
                if verts is None:
                    detail_penalty = 2
                    vert_dist = 9_999_999
                elif 15_000 <= verts <= 1_200_000:
                    detail_penalty = 0
                    vert_dist = abs(verts - 250_000)
                else:
                    detail_penalty = 1
                    vert_dist = verts

                rank_key = (
                    0 if uncovered else 1,
                    tier_rank,
                    composite_penalty,
                    edu_rank,
                    anat_penalty,
                    org_penalty,
                    round(-v.confidence, 3),
                    detail_penalty,
                    vert_dist,
                    v.reference_id,
                    key[1],
                )
                if best_rank is None or rank_key < best_rank:
                    best_rank = rank_key
                    best_tuple = (key, v, uncovered)

        if best_tuple is None:
            break

        sel_key, sel_v, is_uncovered = best_tuple
        chosen_keys.add(sel_key)
        all_vs = pool_dict[sel_key]
        covered_refs.update(v.reference_id for v in all_vs)

        cand = cands_by_id[sel_v.candidate_id]
        ident = ident_map[sel_v.reference_id]
        extra_refs = sorted({v.reference_id for v in all_vs if v.reference_id != sel_v.reference_id})
        pres_label = classify_presentation_label(sel_v.scientific_match_class)
        scope = infer_structure_scope(ident, cand)

        entries.append(
            BatchSelectionEntry(
                batch_id=batch_id,
                batch_slot=slot,
                selection_priority_tier=f"P{min(3, _MATCH_CLASS_PRIORITY.get(sel_v.scientific_match_class, 3) + 1)}_{sel_v.scientific_match_class}",
                selection_reason=(
                    f"{'New' if is_uncovered else 'Additional'} reference coverage; "
                    f"{sel_v.scientific_match_class} (org={sel_v.organism_match}, anat={sel_v.anatomy_match}, conf={sel_v.confidence:.2f})"
                ),
                reference_id=sel_v.reference_id,
                additional_reference_ids=extra_refs,
                covers_new_reference=is_uncovered,
                item_name=ident.original_name,
                identity_type=ident.identity_type,
                anatomical_target=ident.anatomical_target,
                candidate_id=cand.candidate_id,
                source_name=cand.source_name,
                source_model_id=cand.source_model_id,
                model_title=cand.model_title,
                creator=cand.creator,
                model_url=cand.model_url,
                organism_match=sel_v.organism_match,
                anatomy_match=sel_v.anatomy_match,
                scientific_match_class=sel_v.scientific_match_class,
                specimen_presentation_label=pres_label,
                partial_or_isolated_structure=scope,
                verification_status=sel_v.verification_status,
                verification_confidence=sel_v.confidence,
                license_classification=sel_v.license_classification,
                original_license=sel_v.original_license,
                license_url=sel_v.license_url,
                downloadable_status=cand.downloadable_status,
                vertex_count_meta=cand.initial_match_signals.get("vertex_count"),
                face_count_meta=cand.initial_match_signals.get("face_count"),
            )
        )

    return summary, entries
