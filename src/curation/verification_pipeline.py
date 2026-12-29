"""Phase 4 orchestrator: staged semantic + visual verification, licensing, and duplicate detection."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

import httpx

from src.config import EXPORTS_DIR, OLLAMA_MODEL, USER_AGENT, ensure_directories, get_effective_ollama_model_version
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.duplicate_detector import detect_cross_source_duplicates
from src.curation.licensing import classify_license
from src.curation.metadata_screener import assign_shortlists, screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.preview_cache import PREVIEWS_CACHE_DIR, fetch_or_get_cached_preview
from src.curation.semantic_verifier import SEMANTIC_PROMPT_VERSION, verify_candidate_semantics
from src.curation.store import CurationStore
from src.curation.text_utils import identity_signature
from src.curation.verification_models import (
    CandidateVerificationRecord,
    DuplicateGroupRecord,
    MatchDecision,
    MetadataScreeningResult,
    ScientificMatchClass,
    SemanticVerificationResult,
    VerificationStatus,
    VisualVerificationResult,
)
from src.curation.visual_verifier import VISION_PROMPT_VERSION, verify_candidate_visual


def _semantic_checkpoint_fingerprint(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> str:
    """Stable input fingerprint for Stage B semantic checkpoint invalidation."""
    material = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "model_version": get_effective_ollama_model_version(),
            "prompt_version": SEMANTIC_PROMPT_VERSION,
            "id_sig": list(identity_signature(identity, include_asset_class=True)),
            "source": candidate.source_name,
            "mid": candidate.source_model_id,
            "title": candidate.model_title,
            "desc": (candidate.model_description or "").strip()[:700],
            "tags": candidate.source_tags[:20],
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _visual_checkpoint_fingerprint(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    image_sha256: str | None,
) -> str:
    """Stable input fingerprint for Stage C visual checkpoint invalidation."""
    material = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "model_version": get_effective_ollama_model_version(),
            "prompt_version": VISION_PROMPT_VERSION,
            "id_sig": list(identity_signature(identity, include_asset_class=True)),
            "source": candidate.source_name,
            "mid": candidate.source_model_id,
            "title": candidate.model_title,
            "image_sha256": image_sha256 or "",
            "preview_url": candidate.preview_image_url or "",
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()

logger = logging.getLogger("phase4_verification")

DEFAULT_PHASE2_JSON = EXPORTS_DIR / "phase2_normalized_identities.json"
DEFAULT_PHASE3_CANDIDATES_JSON = EXPORTS_DIR / "phase3_candidates.json"

# Curated 32-reference diverse benchmark covering all required categories (Section 9)
BENCHMARK_REFERENCE_IDS: list[str] = [
    # Whole animals & resolved genera/species
    "MUS-009",  # AURELIA
    "MUS-049",  # LIMULUS
    "MUS-103",  # PEARL OYSTER
    "MUS-171",  # TIGER SHARK
    "MUS-258",  # PARROT
    "MUS-361",  # DUCK
    # Broad taxonomic groups & ambiguous names
    "MUS-003",  # SPONGE (PHYLUM)
    "MUS-017",  # TAPEWORM
    "MUS-024",  # EARTHWORM
    "MUS-033",  # BUTTERFLY
    "MUS-034",  # BUTTERFLY (LIFE CYCLE)
    "MUS-065",  # THELYPHONIDA (fuzzy GBIF)
    "MUS-326",  # MONGOOSE
    "MUS-327",  # RABBIT
    "MUS-357",  # DIFFERENT TYPES OF DINOSAROUS
    # Human anatomy (must stay human & organ-specific; reject cyberpunk/skull/phalanx)
    "MUS-280",  # HUMAN EMBRYO
    "MUS-296",  # HUMAN SKELETON MALE
    "MUS-304",  # HUMAN DIGESTIVE SYSTEM
    "MUS-305",  # HUMAN EAR
    "MUS-309",  # HUMAN EYE
    "MUS-313",  # HUMAN HEART WITH VALVES
    "MUS-314",  # HUMAN JAW
    "MUS-328",  # HUMAN SKULL
    # Animal internal organs & anatomy (must separate organ vs whole animal / decorative heart)
    "MUS-278",  # EYE BALL OF RABBIT
    "MUS-284",  # RABBIT HEART
    "MUS-294",  # URINOGENITAL SYSTEM OF RABBIT
    "MUS-300",  # FISH HEART - VENTRAL (unresolved broad fish organ)
    "MUS-301",  # FROG HEART
    "MUS-325",  # MAMMAL HEART
    "MUS-349",  # BIRD HEART
    "MUS-350",  # BIRD HEART CHAMBER
    "MUS-351",  # BRAIN OF FROG
    # Skulls & skeletons
    "MUS-298",  # SKELETON OF MONKEY
    "MUS-333",  # SKULL OF CROCODILE
    "MUS-336",  # SKULL OF FISH
    "MUS-345",  # SKULL OF TIGER
]


def _should_run_vision(
    identity: NormalizedSpecimenRecord,
    screen: MetadataScreeningResult,
    sem: SemanticVerificationResult,
) -> bool:
    """Decide whether a candidate proceeds to Stage C Qwen Vision inspection."""
    if screen.screening_tier in ("EXTERNAL_RESEARCH_REFERENCE", "OBVIOUS_MISMATCH"):
        return False
    if not sem.executed:
        return False
    if sem.is_decorative_or_entertainment or not sem.is_genuine_3d_anatomical_model:
        return False
    if sem.organism_match == "MISMATCH" or sem.anatomy_match == "MISMATCH":
        return False
    if identity.anatomical_target and sem.is_whole_organism_for_organ_request:
        return False
    return True


def synthesize_verification(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    screen: MetadataScreeningResult,
    sem: SemanticVerificationResult,
    vis: VisualVerificationResult,
    now_iso: str,
) -> CandidateVerificationRecord:
    """Combine Stage A, B, C conservatively; NEVER claim VERIFIED_RELEVANT when vision skipped."""
    lic_class, orig_lic, lic_url = classify_license(candidate)
    errors: list[str] = []
    if sem.error:
        errors.append(f"semantic:{sem.error}")
    if vis.error:
        errors.append(f"visual:{vis.error}")

    evidence = list(screen.matched_terms) + list(sem.evidence) + list(vis.evidence)
    concerns = list(screen.mismatch_flags) + list(sem.concerns) + list(vis.concerns)

    # 1. MorphoMuseuM external research reference
    if screen.screening_tier == "EXTERNAL_RESEARCH_REFERENCE":
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match="UNKNOWN",
            anatomy_match="UNKNOWN",
            scientific_match_class="UNVERIFIED",
            evidence=evidence,
            concerns=concerns,
            confidence=0.0,
            verification_status="EXTERNAL_RESEARCH_REFERENCE",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # 2. Deterministic obvious mismatch
    if screen.screening_tier == "OBVIOUS_MISMATCH":
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=screen.organism_signal,
            anatomy_match=screen.anatomy_signal,
            scientific_match_class="WRONG_IDENTITY",
            evidence=evidence,
            concerns=concerns,
            confidence=0.9,
            verification_status="REJECTED_MISMATCH",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # 3. Stage B error
    if sem.error and not sem.executed:
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=screen.organism_signal,
            anatomy_match=screen.anatomy_signal,
            scientific_match_class="UNVERIFIED",
            evidence=evidence,
            concerns=concerns,
            confidence=0.0,
            verification_status="VERIFICATION_ERROR",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # 4. Not shortlisted for Stage B/C (outside shortlist budget) -> unverified & never silently verified
    if not sem.executed:
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=screen.organism_signal,
            anatomy_match=screen.anatomy_signal,
            scientific_match_class="UNVERIFIED",
            evidence=evidence,
            concerns=concerns + ["not_shortlisted_for_llm"],
            confidence=round(screen.deterministic_score * 0.5, 3),
            verification_status="UNVERIFIED_NO_PREVIEW" if not candidate.preview_image_url else "NEEDS_MANUAL_REVIEW",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # Whole organism requested for specific organ/bone (exclude embryo / full-body concepts)
    # Also guard against Stage B mis-flagging an explicitly isolated organ/skull/jaw as a whole organism.
    organ_target_low = (identity.anatomical_target or "").lower().strip()
    explicitly_isolated_part = (
        screen.anatomy_signal == "EXACT" and sem.anatomy_match == "EXACT"
    )
    is_organ_mismatch = (
        bool(organ_target_low)
        and organ_target_low not in ("embryo", "full body anatomy")
        and identity.asset_class not in ("whole_organism", "educational_model")
        and sem.is_whole_organism_for_organ_request
        and not explicitly_isolated_part
    )

    # 5. Stage B or Stage C hard rejection rules
    sem_reject = (
        sem.is_decorative_or_entertainment
        or not sem.is_genuine_3d_anatomical_model
        or sem.organism_match == "MISMATCH"
        or sem.anatomy_match == "MISMATCH"
        or sem.taxonomic_specificity == "WRONG"
        or is_organ_mismatch
    )
    if sem_reject:
        if is_organ_mismatch:
            concerns.append("whole_organism_returned_for_organ_request")
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=sem.organism_match,
            anatomy_match=sem.anatomy_match,
            scientific_match_class="WRONG_IDENTITY",
            evidence=evidence,
            concerns=sorted(set(concerns)),
            confidence=sem.confidence,
            verification_status="REJECTED_MISMATCH",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # Stage C rejection (visual inspection proved mismatch / decorative / game / 2D slide)
    # Note: is_actual_3d_preview == False on a genuine specimen photo without slide/poster/mismatch
    # downgrades to NEEDS_MANUAL_REVIEW below rather than misclassifying real photogrammetry as WRONG_IDENTITY.
    vis_reject = vis.executed and (
        vis.is_biological_asset is False
        or vis.is_decorative_or_game_asset is True
        or vis.is_slide_poster_or_2d is True
        or vis.matches_requested_organism is False
        or vis.matches_requested_anatomy is False
    )
    if vis_reject:
        org_out: MatchDecision = "MISMATCH" if vis.matches_requested_organism is False else sem.organism_match
        anat_out: MatchDecision = "MISMATCH" if vis.matches_requested_anatomy is False else sem.anatomy_match
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=org_out,
            anatomy_match=anat_out,
            scientific_match_class="WRONG_IDENTITY",
            evidence=evidence,
            concerns=sorted(set(concerns)),
            confidence=vis.confidence,
            verification_status="REJECTED_MISMATCH",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # 6. Vision errors or missing/skipped previews -> NEVER silently verified!
    if vis.preview_status == "VISION_ERROR":
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=sem.organism_match,
            anatomy_match=sem.anatomy_match,
            scientific_match_class="UNVERIFIED",
            evidence=evidence,
            concerns=sorted(set(concerns)),
            confidence=round(sem.confidence * 0.5, 3),
            verification_status="VERIFICATION_ERROR",
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    if not vis.executed or vis.preview_status != "VERIFIED":
        return CandidateVerificationRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            model_title=candidate.model_title,
            model_url=candidate.model_url,
            downloadable_status=candidate.downloadable_status,
            metadata_screening=screen,
            metadata_verification=sem,
            visual_verification=vis,
            organism_match=sem.organism_match,
            anatomy_match=sem.anatomy_match,
            scientific_match_class="UNVERIFIED",
            evidence=evidence,
            concerns=sorted(set(concerns + [f"vision_not_completed:{vis.preview_status}"])),
            confidence=round(sem.confidence * 0.65, 3),
            verification_status=(
                "UNVERIFIED_NO_PREVIEW"
                if vis.preview_status in ("UNAVAILABLE", "FETCH_FAILED", "UNSUPPORTED_FORMAT")
                else "NEEDS_MANUAL_REVIEW"
            ),
            license_classification=lic_class,
            original_license=orig_lic,
            license_url=lic_url,
            verification_timestamp=now_iso,
            model_name=OLLAMA_MODEL,
            errors=errors,
        )

    # 7. Both Stage B & Stage C executed cleanly without rejection!
    final_org: MatchDecision = (
        "EXACT"
        if (sem.organism_match == "EXACT" and vis.matches_requested_organism is True)
        else (
            "RELATED"
            if (sem.organism_match in ("EXACT", "RELATED") or vis.matches_requested_organism is True)
            else sem.organism_match
        )
    )
    final_anat: MatchDecision = (
        "EXACT"
        if (sem.anatomy_match == "EXACT" and vis.matches_requested_anatomy is True)
        else (
            "RELATED"
            if (sem.anatomy_match in ("EXACT", "RELATED") or vis.matches_requested_anatomy is True)
            else sem.anatomy_match
        )
    )

    # Conservative ScientificMatchClass mapping respecting higher-taxon vs exact-species boundary
    is_species_level_req = (
        identity.identity_type == "human_anatomy"
        or (identity.taxonomic_rank or "").upper() in ("SPECIES", "SUBSPECIES")
    )
    match_class: ScientificMatchClass
    if sem.taxonomic_specificity == "EXACT_SPECIES" and final_org == "EXACT":
        if is_species_level_req and identity.identity_type != "zoological_higher_taxon":
            match_class = "EXACT_SPECIES"
        else:
            match_class = "REPRESENTATIVE"
    elif identity.identity_type == "human_anatomy" and final_org == "EXACT" and final_anat in ("EXACT", "RELATED"):
        match_class = "EXACT_SPECIES"
    elif sem.taxonomic_specificity == "SAME_GENUS" and is_species_level_req:
        match_class = "SAME_GENUS"
    elif sem.taxonomic_specificity == "SAME_HIGHER_TAXON":
        match_class = "SAME_HIGHER_TAXON"
    elif sem.taxonomic_specificity in ("REPRESENTATIVE", "SAME_GENUS", "EXACT_SPECIES") and final_org in (
        "EXACT",
        "RELATED",
    ):
        match_class = "REPRESENTATIVE" if not is_species_level_req or identity.identity_type == "zoological_higher_taxon" else "SAME_HIGHER_TAXON"
    elif final_anat in ("EXACT", "RELATED") and final_org in ("UNKNOWN", "GENERIC"):
        match_class = "ANATOMY_MATCH"
    elif sem.taxonomic_specificity == "GENERIC" or final_org == "GENERIC":
        match_class = "GENERIC"
    else:
        match_class = "UNVERIFIED"

    combined_conf = round(0.45 * sem.confidence + 0.55 * vis.confidence, 3)
    can_mark_relevant = (
        vis.preview_sufficient_evidence
        and vis.is_actual_3d_preview is not False
        and vis.matches_requested_organism is True
        and vis.matches_requested_anatomy is True
        and final_org in ("EXACT", "RELATED")
        and final_anat in ("EXACT", "RELATED")
        and combined_conf >= 0.65
        and not sem.has_misleading_metadata
    )
    status: VerificationStatus = "VERIFIED_RELEVANT" if can_mark_relevant else "NEEDS_MANUAL_REVIEW"
    if not vis.preview_sufficient_evidence:
        concerns.append("preview_insufficient_evidence")
    if vis.is_actual_3d_preview is False:
        concerns.append("preview_appears_flat_or_2d_photo")

    return CandidateVerificationRecord(
        candidate_id=candidate.candidate_id,
        reference_id=candidate.reference_id,
        source_name=candidate.source_name,
        source_model_id=candidate.source_model_id,
        model_title=candidate.model_title,
        model_url=candidate.model_url,
        downloadable_status=candidate.downloadable_status,
        metadata_screening=screen,
        metadata_verification=sem,
        visual_verification=vis,
        organism_match=final_org,
        anatomy_match=final_anat,
        scientific_match_class=match_class,
        evidence=sorted(set(evidence)),
        concerns=sorted(set(concerns)),
        confidence=combined_conf,
        verification_status=status,
        license_classification=lic_class,
        original_license=orig_lic,
        license_url=lic_url,
        verification_timestamp=now_iso,
        model_name=OLLAMA_MODEL,
        errors=errors,
    )


def build_phase4_report(
    eligible: list[NormalizedSpecimenRecord],
    verifications: list[CandidateVerificationRecord],
    duplicate_groups: list[DuplicateGroupRecord],
    elapsed_seconds: float,
    preview_cache_count: int,
    benchmark_mode: bool = False,
) -> dict[str, Any]:
    """Build structured Phase 4 completion/benchmark report separating machine tiers & review queues."""
    by_ref: dict[str, list[CandidateVerificationRecord]] = {r.reference_id: [] for r in eligible}
    for v in verifications:
        if v.reference_id in by_ref:
            by_ref[v.reference_id].append(v)

    refs_no_promising = [
        {
            "reference_id": r.reference_id,
            "original_name": r.original_name,
            "resolution_status": r.resolution_status,
            "total_candidates": len(by_ref[r.reference_id]),
        }
        for r in eligible
        if not any(
            v.verification_status in ("VERIFIED_RELEVANT", "NEEDS_MANUAL_REVIEW", "UNVERIFIED_NO_PREVIEW")
            for v in by_ref[r.reference_id]
        )
    ]

    sem_executed = sum(1 for v in verifications if v.metadata_verification.executed)
    vis_executed = sum(1 for v in verifications if v.visual_verification.executed)
    unavail_previews = sum(
        1
        for v in verifications
        if v.visual_verification.preview_status in ("UNAVAILABLE", "FETCH_FAILED", "UNSUPPORTED_FORMAT")
    )
    all_errors = [err for v in verifications for err in v.errors]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "benchmark" if benchmark_mode else "full",
        "elapsed_seconds": round(elapsed_seconds, 2),
        "model_name": OLLAMA_MODEL,
        "references_targeted": len(eligible),
        "candidates_examined": len(verifications),
        "candidates_metadata_screened": len(verifications),
        "candidates_semantically_verified": sem_executed,
        "candidates_visually_verified": vis_executed,
        "candidates_unavailable_previews": unavail_previews,
        "preview_cache_entries": preview_cache_count,
        "screening_tier_counts": dict(Counter(v.metadata_screening.screening_tier for v in verifications)),
        "scientific_match_class_counts": dict(Counter(v.scientific_match_class for v in verifications)),
        "verification_status_counts": dict(Counter(v.verification_status for v in verifications)),
        "license_classification_counts": dict(Counter(v.license_classification for v in verifications)),
        "duplicate_groups_count": len(duplicate_groups),
        "duplicate_status_counts": dict(Counter(g.duplicate_status for g in duplicate_groups)),
        "references_with_verified_relevant": sum(
            1 for cs in by_ref.values() if any(v.verification_status == "VERIFIED_RELEVANT" for v in cs)
        ),
        "references_with_manual_review_candidates": sum(
            1
            for cs in by_ref.values()
            if any(v.verification_status in ("NEEDS_MANUAL_REVIEW", "UNVERIFIED_NO_PREVIEW") for v in cs)
        ),
        "references_with_no_promising_candidates_count": len(refs_no_promising),
        "references_with_no_promising_candidates": refs_no_promising,
        "error_count": len(all_errors),
        "errors_sample": all_errors[:25],
    }


async def run_phase4_verification(
    phase2_json: Path = DEFAULT_PHASE2_JSON,
    phase3_candidates_json: Path = DEFAULT_PHASE3_CANDIDATES_JSON,
    store: CurationStore | None = None,
    reference_ids: list[str] | None = None,
    limit: int | None = None,
    max_semantic_per_ref: int = 5,
    max_vision_per_ref: int = 3,
    refresh: bool = False,
    benchmark_mode: bool = False,
    exports_dir: Path | None = None,
    preview_cache_dir: Path | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run staged Phase 4 verification without downloading any 3D models or touching Phase 2/3 data."""
    ensure_directories()
    target_exports_dir = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports_dir.mkdir(parents=True, exist_ok=True)
    target_preview_dir = Path(preview_cache_dir) if preview_cache_dir is not None else PREVIEWS_CACHE_DIR
    target_preview_dir.mkdir(parents=True, exist_ok=True)
    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        all_p2 = [
            NormalizedSpecimenRecord.model_validate(item)
            for item in json.loads(Path(phase2_json).read_text(encoding="utf-8"))
        ]
        eligible = [r for r in all_p2 if r.routing_action == "identity_resolution"]

        if reference_ids:
            ref_set = set(reference_ids)
            eligible = [r for r in eligible if r.reference_id in ref_set]
        if limit is not None:
            eligible = eligible[:limit]

        target_ids = {r.reference_id for r in eligible}

        # Load Phase 3 candidates strictly read-only
        raw_cands = json.loads(Path(phase3_candidates_json).read_text(encoding="utf-8"))
        by_ref: dict[str, list[DiscoveredCandidate]] = defaultdict(list)
        all_phase3_cands: list[DiscoveredCandidate] = []
        for item in raw_cands:
            c = DiscoveredCandidate.model_validate(item)
            all_phase3_cands.append(c)
            if c.reference_id in target_ids:
                by_ref[c.reference_id].append(c)

        already_verified = set() if refresh else active_store.verified_reference_ids()
        if refresh and target_ids:
            active_store.clear_candidate_checkpoints(sorted(target_ids))

        checkpoint_stats = {"stage_b_reused": 0, "stage_c_reused": 0, "stage_b_saved": 0, "stage_c_saved": 0}
        llm_cache_stats = {"hits": 0, "misses": 0}
        logger.info(
            "Phase 4 Verification | Targeted refs=%d | Already verified=%d | MaxSem=%d | MaxVis=%d",
            len(eligible),
            len(already_verified & target_ids),
            max_semantic_per_ref,
            max_vision_per_ref,
        )

        # In-memory reuse caches seeded from prior SQLite runs + identical signatures
        # so repeated organisms/assets across catalogue rows never repeat GPU work!
        id_by_ref = {r.reference_id: identity_signature(r, include_asset_class=True) for r in all_p2}
        sem_memo: dict[tuple[str, str, tuple[str, ...]], SemanticVerificationResult] = {}
        vis_memo: dict[tuple[str, tuple[str, ...]], VisualVerificationResult] = {}
        for prev_v in active_store.all_verifications():
            if prev_v.reference_id not in already_verified:
                continue
            prev_sig = id_by_ref.get(prev_v.reference_id)
            if prev_sig is None:
                continue
            if prev_v.metadata_verification.executed:
                sem_memo[(prev_v.source_name, prev_v.source_model_id, prev_sig)] = prev_v.metadata_verification
            if prev_v.visual_verification.executed and prev_v.visual_verification.image_sha256:
                vis_memo[(prev_v.visual_verification.image_sha256, prev_sig)] = prev_v.visual_verification

        http_kwargs: dict[str, Any] = {"headers": {"User-Agent": USER_AGENT}, "timeout": 20.0}
        if http_transport is not None:
            http_kwargs["transport"] = http_transport
        ollama_kwargs: dict[str, Any] = {"timeout": 120.0}
        if ollama_transport is not None:
            ollama_kwargs["transport"] = ollama_transport

        async with (
            httpx.AsyncClient(**http_kwargs) as http_client,
            httpx.AsyncClient(**ollama_kwargs) as ollama_client,
        ):
            for idx, identity in enumerate(eligible, start=1):
                if identity.reference_id in already_verified:
                    continue

                id_sig = identity_signature(identity, include_asset_class=True)
                cands = by_ref.get(identity.reference_id, [])
                ref_ckpts = active_store.get_checkpoints_for_reference(identity.reference_id)

                # Stage A: Deterministic screening across ALL candidates of this reference
                screened = [(c, screen_candidate_metadata(identity, c)) for c in cands]
                ordered = assign_shortlists(screened, max_semantic=max_semantic_per_ref)

                # Stage B: Semantic verification for shortlisted items with per-candidate checkpointing
                sem_results: list[tuple[DiscoveredCandidate, MetadataScreeningResult, SemanticVerificationResult]] = []
                for cand, screen in ordered:
                    if not screen.shortlisted_for_semantic:
                        sem_results.append((cand, screen, SemanticVerificationResult(executed=False)))
                        continue
                    sem_fp = _semantic_checkpoint_fingerprint(identity, cand)
                    ckpt_b = ref_ckpts.get((cand.candidate_id, "stage_b_semantic"))
                    if ckpt_b and ckpt_b.get("status") == "COMPLETED" and ckpt_b.get("input_fingerprint") == sem_fp:
                        sem = SemanticVerificationResult.model_validate(ckpt_b["payload"])
                        checkpoint_stats["stage_b_reused"] += 1
                    else:
                        s_key = (cand.source_name, cand.source_model_id, id_sig)
                        if s_key in sem_memo:
                            sem = sem_memo[s_key]
                        else:
                            sem = await verify_candidate_semantics(
                                ollama_client,
                                identity,
                                cand,
                                store=active_store,
                                cache_stats=llm_cache_stats,
                                bypass_cache=refresh,
                            )
                            if sem.executed:
                                sem_memo[s_key] = sem
                        active_store.save_candidate_checkpoint(
                            cand.candidate_id,
                            stage="stage_b_semantic",
                            reference_id=identity.reference_id,
                            status=("COMPLETED" if sem.executed else "FAILED"),
                            input_fingerprint=sem_fp,
                            payload=sem.model_dump(),
                            error_message=sem.error,
                        )
                        checkpoint_stats["stage_b_saved"] += 1
                    sem_results.append((cand, screen, sem))

                # Stage C: Visual verification for top semantically viable candidates with previews
                vision_budget = max_vision_per_ref
                ref_records: list[CandidateVerificationRecord] = []
                now_iso = datetime.now(timezone.utc).isoformat()

                for cand, screen, sem in sem_results:
                    if not _should_run_vision(identity, screen, sem):
                        vis = VisualVerificationResult(
                            executed=False,
                            preview_available=bool(cand.preview_image_url),
                            preview_status="SKIPPED_NOT_SHORTLISTED",
                            preview_url=cand.preview_image_url,
                        )
                    elif not cand.preview_image_url:
                        vis = VisualVerificationResult(
                            executed=False,
                            preview_available=False,
                            preview_status="UNAVAILABLE",
                            concerns=["no_preview_url"],
                            reasoning="Source repository provided no preview image URL.",
                        )
                    elif vision_budget <= 0:
                        vis = VisualVerificationResult(
                            executed=False,
                            preview_available=True,
                            preview_status="SKIPPED_NOT_SHORTLISTED",
                            preview_url=cand.preview_image_url,
                            concerns=["vision_shortlist_cap_reached"],
                        )
                    else:
                        screen.shortlisted_for_vision = True
                        vision_budget -= 1
                        entry = await fetch_or_get_cached_preview(
                            http_client, active_store, cand.preview_image_url, cache_dir=target_preview_dir
                        )
                        vis_fp = _visual_checkpoint_fingerprint(identity, cand, entry.image_sha256)
                        ckpt_c = ref_ckpts.get((cand.candidate_id, "stage_c_visual"))
                        if ckpt_c and ckpt_c.get("status") == "COMPLETED" and ckpt_c.get("input_fingerprint") == vis_fp:
                            vis = VisualVerificationResult.model_validate(ckpt_c["payload"])
                            checkpoint_stats["stage_c_reused"] += 1
                        else:
                            if entry.fetch_status == "OK" and entry.image_sha256:
                                v_key = (entry.image_sha256, id_sig)
                                if v_key in vis_memo:
                                    vis = vis_memo[v_key].model_copy(update={"preview_url": entry.preview_url})
                                else:
                                    vis = await verify_candidate_visual(
                                        http_client,
                                        ollama_client,
                                        active_store,
                                        identity,
                                        cand,
                                        preview_entry=entry,
                                        cache_stats=llm_cache_stats,
                                        bypass_cache=refresh,
                                    )
                                    if vis.executed:
                                        vis_memo[v_key] = vis
                            else:
                                vis = await verify_candidate_visual(
                                    http_client,
                                    ollama_client,
                                    active_store,
                                    identity,
                                    cand,
                                    preview_entry=entry,
                                    cache_stats=llm_cache_stats,
                                    bypass_cache=refresh,
                                )
                            ckpt_status = (
                                "COMPLETED"
                                if vis.executed
                                else (
                                    "UNAVAILABLE"
                                    if vis.preview_status in ("UNAVAILABLE", "FETCH_FAILED", "UNSUPPORTED_FORMAT")
                                    else "FAILED"
                                )
                            )
                            active_store.save_candidate_checkpoint(
                                cand.candidate_id,
                                stage="stage_c_visual",
                                reference_id=identity.reference_id,
                                status=ckpt_status,
                                input_fingerprint=vis_fp,
                                payload=vis.model_dump(),
                                error_message=vis.error,
                            )
                            checkpoint_stats["stage_c_saved"] += 1

                    ref_records.append(
                        synthesize_verification(identity, cand, screen, sem, vis, now_iso)
                    )

                # Reference completion gating: NEVER mark complete while any required Stage B/C op FAILED
                has_failed_required = any(
                    (
                        screen.shortlisted_for_semantic and not sem.executed
                    )
                    or (
                        screen.shortlisted_for_vision
                        and bool(cand.preview_image_url)
                        and vis.preview_status == "VISION_ERROR"
                    )
                    for (cand, screen, _sem_unused), rec in zip(sem_results, ref_records)
                    for sem, vis in [(rec.metadata_verification, rec.visual_verification)]
                )
                active_store.save_verification_batch(
                    identity.reference_id,
                    ref_records,
                    mark_complete=not has_failed_required,
                )
                if idx % 10 == 0 or idx == len(eligible):
                    logger.info(
                        "Phase 4 Progress %d/%d | %s (%s) | total=%d sem=%d vis=%d verified=%d rej=%d",
                        idx,
                        len(eligible),
                        identity.reference_id,
                        identity.original_name,
                        len(ref_records),
                        sum(1 for r in ref_records if r.metadata_verification.executed),
                        sum(1 for r in ref_records if r.visual_verification.executed),
                        sum(1 for r in ref_records if r.verification_status == "VERIFIED_RELEVANT"),
                        sum(1 for r in ref_records if r.verification_status == "REJECTED_MISMATCH"),
                    )

        # Cross-source duplicate detection across candidates + cached preview hashes
        preview_map = {e.preview_url: e for e in active_store.all_preview_cache_entries()}
        relevant_phase3 = [c for c in all_phase3_cands if c.reference_id in target_ids]
        dup_groups = detect_cross_source_duplicates(relevant_phase3, preview_entries=preview_map)
        active_store.save_duplicate_groups(dup_groups)

        all_verifs = [v for v in active_store.all_verifications() if v.reference_id in target_ids]
        report = build_phase4_report(
            eligible=eligible,
            verifications=all_verifs,
            duplicate_groups=dup_groups,
            elapsed_seconds=time.perf_counter() - t0,
            preview_cache_count=len(preview_map),
            benchmark_mode=benchmark_mode,
        )
        report["llm_cache_stats"] = llm_cache_stats
        report["checkpoint_stats"] = checkpoint_stats

        # Write outputs
        if benchmark_mode:
            report_path = target_exports_dir / "phase4_benchmark_report.json"
            verifs_path = target_exports_dir / "phase4_benchmark_verifications.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            verifs_path.write_text(
                json.dumps([v.model_dump() for v in all_verifs], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Wrote %s and %s", report_path.name, verifs_path.name)
        elif limit is None and not reference_ids:
            report_path = target_exports_dir / "phase4_verification_report.json"
            verifs_path = target_exports_dir / "phase4_candidate_verifications.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            verifs_path.write_text(
                json.dumps([v.model_dump() for v in all_verifs], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Wrote %s and %s", report_path.name, verifs_path.name)

        return report
    finally:
        if own_store:
            active_store.close()


def regenerate_phase4_exports_from_store(
    phase2_json: Path = DEFAULT_PHASE2_JSON,
    phase3_candidates_json: Path = DEFAULT_PHASE3_CANDIDATES_JSON,
    store: CurationStore | None = None,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Regenerate authoritative Phase 4 JSON exports and recompute duplicate groups from SQLite."""
    ensure_directories()
    target_exports_dir = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports_dir.mkdir(parents=True, exist_ok=True)
    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        all_p2 = [
            NormalizedSpecimenRecord.model_validate(item)
            for item in json.loads(Path(phase2_json).read_text(encoding="utf-8"))
        ]
        eligible = [r for r in all_p2 if r.routing_action == "identity_resolution"]
        target_ids = {r.reference_id for r in eligible}

        raw_cands = json.loads(Path(phase3_candidates_json).read_text(encoding="utf-8"))
        relevant_phase3 = [
            c for item in raw_cands if (c := DiscoveredCandidate.model_validate(item)).reference_id in target_ids
        ]
        preview_map = {e.preview_url: e for e in active_store.all_preview_cache_entries()}
        dup_groups = detect_cross_source_duplicates(relevant_phase3, preview_entries=preview_map)
        active_store.save_duplicate_groups(dup_groups)

        all_verifs = [v for v in active_store.all_verifications() if v.reference_id in target_ids]
        report = build_phase4_report(
            eligible=eligible,
            verifications=all_verifs,
            duplicate_groups=dup_groups,
            elapsed_seconds=time.perf_counter() - t0,
            preview_cache_count=len(preview_map),
            benchmark_mode=False,
        )

        report_path = target_exports_dir / "phase4_verification_report.json"
        verifs_path = target_exports_dir / "phase4_candidate_verifications.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        verifs_path.write_text(
            json.dumps([v.model_dump() for v in all_verifs], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return report
    finally:
        if own_store:
            active_store.close()
