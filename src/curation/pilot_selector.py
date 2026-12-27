"""Stage A: Curated 10-asset pilot selection verified against Phase 4.1 SQLite and policy gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import EXPORTS_DIR
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.licensing import evaluate_license_eligibility
from src.curation.models import NormalizedSpecimenRecord
from src.curation.stage5_models import PilotSelectionEntry
from src.curation.store import CurationStore
from src.curation.verification_models import CandidateVerificationRecord

DEFAULT_PHASE2_JSON = EXPORTS_DIR / "phase2_normalized_identities.json"
DEFAULT_PHASE3_JSON = EXPORTS_DIR / "phase3_candidates.json"

# 10 manually selected diverse unique pilot candidates:
# - Exact-species zoological models (2)
# - Representative / higher-taxon zoological models (2)
# - Human anatomy structures (2)
# - Internal organs (2)
# - Skull models (2)
PILOT_CURATED_PICKS: list[tuple[str, str, str, str, str]] = [
    # (reference_id, source_name, source_model_id, pilot_category, rationale)
    (
        "MUS-171",
        "sketchfab",
        "9e50430cc59348bbbe74331ce5c37a38",
        "exact_species_whole_organism",
        "DigitalLife3D photogrammetry mesh of Galeocerdo cuvier (Tiger Shark); CC_BY_NC; 75.7k verts.",
    ),
    (
        "MUS-137",
        "sketchfab",
        "afc10d4e6be9440b81576699b26d08e3",
        "exact_species_whole_organism",
        "University biological collection specimen of Caranx caninus; CC_BY; 509k verts.",
    ),
    (
        "MUS-034",
        "sketchfab",
        "d6e76ef4fa134c1ba04e935997c27693",
        "representative_higher_taxon",
        "ffish.asia CC0 Old World Swallowtail (P. machaon) pupa life-cycle representative; 179.7k verts.",
    ),
    (
        "MUS-093",
        "sketchfab",
        "4ba2c975e7ee4719bcfddf5fdcc27679",
        "representative_higher_taxon",
        "The Watt Institution Freshwater Pearl Mussel museum scan; CC_BY; SAME_HIGHER_TAXON; 48.6k verts.",
    ),
    (
        "MUS-309",
        "sketchfab",
        "2183957b3c3d493da716eb471ab6b517",
        "human_anatomy",
        "Medulla educational human eye & orbital muscles model (vs cybersecurity failure mode); CC_BY.",
    ),
    (
        "MUS-306",
        "sketchfab",
        "9b3adc3cdb264b2f9af9c941fd1ce4b0",
        "human_anatomy",
        "Human inner ear anatomical labyrinth model; CC_BY_NC_SA; 11.4k verts.",
    ),
    (
        "MUS-284",
        "sketchfab",
        "24ab555c6b3d4b66a906f17572f15773",
        "internal_organ",
        "ZooLearn zoological internal organ model (Rabbit Heart); EXACT_SPECIES CC_BY; 999k verts.",
    ),
    (
        "MUS-323",
        "sketchfab",
        "3c11f6ede0384de3838bc2ffc723e5fe",
        "internal_organ",
        "VisibleHeartLabs plastinated human heart cutaway specimen; EXACT_SPECIES CC_BY_NC; 199.8k verts.",
    ),
    (
        "MUS-328",
        "sketchfab",
        "3fead05225b84e7e89fbe8ec2bbca6d3",
        "skull_skeleton",
        "Human Medical Skull Model from real CT scan data; EXACT_SPECIES CC_BY; 24.5k verts.",
    ),
    (
        "MUS-332",
        "sketchfab",
        "5f84fe6188f440e3ba82ada5bc0b7526",
        "skull_skeleton",
        "Domestic Cat Cranium museum specimen; EXACT_SPECIES CC_BY_SA; 125k verts.",
    ),
]


def select_pilot_assets(
    store: CurationStore,
    phase2_json: Path = DEFAULT_PHASE2_JSON,
    phase3_json: Path = DEFAULT_PHASE3_JSON,
    picks: list[tuple[str, str, str, str, str]] | None = None,
) -> tuple[list[PilotSelectionEntry], dict[str, Any]]:
    """Build and verify the 10-asset pilot selection manifest strictly against Phase 4.1 data."""
    chosen = picks or PILOT_CURATED_PICKS

    p2_map = {
        r.reference_id: r
        for r in (
            NormalizedSpecimenRecord.model_validate(item)
            for item in json.loads(Path(phase2_json).read_text(encoding="utf-8"))
        )
    }
    p3_list = [
        DiscoveredCandidate.model_validate(item)
        for item in json.loads(Path(phase3_json).read_text(encoding="utf-8"))
    ]
    p3_by_id = {c.candidate_id: c for c in p3_list}

    verifs = store.all_verifications()
    verif_by_key: dict[tuple[str, str, str], CandidateVerificationRecord] = {
        (v.reference_id, v.source_name, v.source_model_id): v for v in verifs
    }
    asset_to_refs: dict[tuple[str, str], list[str]] = {}
    for v in verifs:
        if v.verification_status == "VERIFIED_RELEVANT":
            asset_to_refs.setdefault((v.source_name, v.source_model_id), []).append(v.reference_id)

    dup_models: set[str] = set()
    for g in store.all_duplicate_groups():
        dup_models.update(g.source_model_ids)

    entries: list[PilotSelectionEntry] = []
    seen_assets: set[tuple[str, str]] = set()
    limitations: list[str] = [
        "MorphoSource contributed 0 pilot assets because all 30 VERIFIED_RELEVANT MorphoSource items lack rights_statement (license_classification=UNKNOWN) and are held per Rule 3.",
        "Smithsonian 3D contributed 0 pilot assets because Phase 3 API metadata lacked preview URLs, leaving all 547 CC0 GLBs in UNVERIFIED_NO_PREVIEW (not VERIFIED_RELEVANT per Rule 4).",
        "No non-cranial whole vertebrate skeleton candidate cleared Stage C as VERIFIED_RELEVANT with an eligible CC license; Skull models represent the skull_skeleton slot.",
    ]

    for slot_idx, (ref_id, src, mid, category, rationale) in enumerate(chosen, start=1):
        key = (src, mid)
        if key in seen_assets:
            raise ValueError(f"Duplicate asset selected in pilot manifest: {key}")
        seen_assets.add(key)

        if f"{src}:{mid}" in dup_models:
            raise ValueError(f"Selected asset belongs to a duplicate group: {src}:{mid}")

        ver = verif_by_key.get((ref_id, src, mid))
        if ver is None:
            raise ValueError(f"Verification record missing for {(ref_id, src, mid)}")
        if ver.verification_status != "VERIFIED_RELEVANT":
            raise ValueError(f"Candidate {(ref_id, src, mid)} is not VERIFIED_RELEVANT ({ver.verification_status})")

        elig = evaluate_license_eligibility(ver.license_classification, ver.downloadable_status)
        if not elig["eligible_for_auto_download"]:
            raise ValueError(
                f"Candidate {(ref_id, src, mid)} failed license eligibility: {ver.license_classification} / {ver.downloadable_status}"
            )

        cand = p3_by_id.get(ver.candidate_id)
        ident = p2_map.get(ref_id)
        if cand is None or ident is None:
            raise ValueError(f"Missing Phase 2/3 metadata for {(ref_id, src, mid)}")

        extra_refs = [r for r in sorted(set(asset_to_refs.get(key, []))) if r != ref_id]
        entries.append(
            PilotSelectionEntry(
                pilot_slot=slot_idx,
                pilot_category=category,
                reference_id=ref_id,
                additional_reference_ids=extra_refs,
                item_name=ident.original_name,
                identity_type=ident.identity_type,
                anatomical_target=ident.anatomical_target,
                candidate_id=cand.candidate_id,
                source_name=cand.source_name,
                source_model_id=cand.source_model_id,
                model_title=cand.model_title,
                creator=cand.creator,
                model_url=cand.model_url,
                scientific_match_class=ver.scientific_match_class,
                verification_status=ver.verification_status,
                verification_confidence=ver.confidence,
                license_classification=ver.license_classification,
                original_license=ver.original_license,
                license_url=ver.license_url,
                downloadable_status=cand.downloadable_status,
                vertex_count_meta=cand.initial_match_signals.get("vertex_count"),
                face_count_meta=cand.initial_match_signals.get("face_count"),
                selection_rationale=rationale,
            )
        )

    summary = {
        "pilot_count": len(entries),
        "categories": {c: sum(1 for e in entries if e.pilot_category == c) for c in dict.fromkeys(e.pilot_category for e in entries)},
        "licenses": {l: sum(1 for e in entries if e.license_classification == l) for l in dict.fromkeys(e.license_classification for e in entries)},
        "sources": {s: sum(1 for e in entries if e.source_name == s) for s in dict.fromkeys(e.source_name for e in entries)},
        "limitations": limitations,
    }
    return entries, summary
