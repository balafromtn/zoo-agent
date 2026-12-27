"""Phase 6.2.1 regression tests for Batch 002 shortlist mismatches & calibration."""

from __future__ import annotations

from pathlib import Path

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.batch_selector import select_expansion_batch
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.stage5_models import TechnicalValidationResult
from src.curation.stage6_2_1_shortlist import (
    build_phase6_2_1_corrected_shortlist,
    evaluate_toad_identity_claim,
    export_phase6_2_1_deliverables,
    is_curated_shortlist_mismatch,
    search_candidate_db_for_antenna,
    search_candidate_db_for_comparative_dentition,
)
from src.curation.stage6_2_pipeline import build_batch002_readiness_plan
from src.curation.stage6_models import CuratorReviewRecord
from src.curation.store import CurationStore
from src.curation.verification_models import (
    CandidateVerificationRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)


def _ident(
    ref: str,
    name: str,
    itype: str = "zoological_species",
    anat: str | None = None,
    acls: str = "whole_organism",
    sci: str | None = None,
) -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref,
        original_name=name,
        original_category="ZOOLOGY",
        scientific_name=sci,
        accepted_scientific_name=sci,
        taxonomic_rank="GENUS" if sci else None,
        identity_type=itype,  # type: ignore[arg-type]
        anatomical_target=anat,
        asset_class=acls,  # type: ignore[arg-type]
        resolution_status="RESOLVED",
    )


def _cand(
    ref: str,
    mid: str,
    title: str,
    desc: str = "",
    creator: str = "MuseumCreator",
    verts: int = 100000,
    tags: list[str] | None = None,
) -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref, "sketchfab", mid),
        reference_id=ref,
        source_name="sketchfab",
        source_model_id=mid,
        model_title=title,
        model_description=desc,
        creator=creator,
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url="https://cdn.example/prev.jpg",
        license="CC Attribution",
        downloadable_status="downloadable",
        source_tags=tags or [],
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used=title.lower(),
        discovery_timestamp="2026-12-27T00:00:00+00:00",
        initial_match_signals={"vertex_count": verts, "face_count": verts * 2},
    )


def _verif(
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
    status: str = "VERIFIED_RELEVANT",
    mclass: str = "REPRESENTATIVE",
) -> CandidateVerificationRecord:
    return CandidateVerificationRecord(
        candidate_id=cand.candidate_id,
        reference_id=cand.reference_id,
        source_name=cand.source_name,
        source_model_id=cand.source_model_id,
        model_title=cand.model_title,
        model_url=cand.model_url,
        downloadable_status=cand.downloadable_status,
        metadata_screening=screen_candidate_metadata(ident, cand),
        metadata_verification=SemanticVerificationResult(executed=True, confidence=0.95),
        visual_verification=VisualVerificationResult(
            executed=True, is_actual_3d_preview=True, preview_available=True, confidence=0.95
        ),
        organism_match="EXACT",
        anatomy_match="RELATED" if status == "VERIFIED_RELEVANT" else "MISMATCH",
        scientific_match_class=mclass,  # type: ignore[arg-type]
        confidence=0.95,
        verification_status=status,  # type: ignore[arg-type]
        license_classification="CC_BY",
        original_license="CC Attribution",
        verification_timestamp="2026-12-27T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


def test_mus134_frogfish_myosepta_rejected_and_antenna_search_unresolved() -> None:
    ident = _ident("MUS-134", "ANTENNA RIUS", itype="human_anatomy", sci="Antennarius", acls="whole_organism")
    frogfish = _cand(
        "MUS-134",
        "b141920cc70e44a9884d7b7d647b7a65",
        "Frogfish myosepta",
        "3D models of the connective tissue sheets (myosepta) in Antennarius sanguineus.",
        creator="Ariel Camp",
    )
    mech = _cand(
        "MUS-134",
        "a23c1bec600841a499245eb3611dc7b6",
        "Antenna Test Rig in a Lab",
        "Radio antenna tower test setup",
    )
    butterfly = _cand(
        "MUS-033",
        "a2afe9e9bad344e4b5c94c50b5bb3b2f",
        "Butterfly, Pseudacraea eurytus",
        "Whole butterfly specimen with intact wings and antennae",
    )
    blocked, reason = is_curated_shortlist_mismatch(ident, frogfish)
    assert blocked is True
    assert reason == "mus134_frogfish_not_antenna_mismatch"

    verifs = {
        frogfish.candidate_id: _verif(ident, frogfish, status="VERIFIED_RELEVANT"),
        mech.candidate_id: _verif(ident, mech, status="NEEDS_MANUAL_REVIEW"),
        butterfly.candidate_id: _verif(_ident("MUS-033", "BUTTERFLY"), butterfly, status="NEEDS_MANUAL_REVIEW"),
    }
    audit = search_candidate_db_for_antenna([frogfish, mech, butterfly], verifs)
    assert audit["resolved_for_mus134"] is False
    assert audit["resolution_status"] == "UNRESOLVED"
    assert audit["frogfish_antennarius_hits"] == 1
    assert audit["non_biological_or_mechanical_hits"] == 1
    assert audit["verified_isolated_biological_antenna_models"] == []


def test_mus134_blocked_from_batch_selector_and_readiness_plan(tmp_path: Path) -> None:
    store = CurationStore(tmp_path / "db.sqlite")
    try:
        id_134 = _ident("MUS-134", "ANTENNA RIUS", itype="zoological_species", sci="Antennarius")
        id_335 = _ident("MUS-335", "SKULL OF DUCK", itype="zoological_anatomy", anat="skull", acls="skull", sci="Anatidae")
        store.upsert_identities([id_134, id_335])

        frogfish = _cand("MUS-134", "b141920cc70e44a9884d7b7d647b7a65", "Frogfish myosepta", "Antennarius sanguineus")
        duck = _cand("MUS-335", "ea49d0dd500647cbb4b61ad5ca9e659a", "Mallard duck skull joints", "duck skull")
        store.save_discovery_batch("MUS-134", ["sketchfab"], [frogfish], [])
        store.save_discovery_batch("MUS-335", ["sketchfab"], [duck], [])
        store.save_verification_batch("MUS-134", [_verif(id_134, frogfish)])
        store.save_verification_batch("MUS-335", [_verif(id_335, duck)])

        _summary, batch = select_expansion_batch(store, batch_id="batch_002", batch_size=5)
        assert [b.reference_id for b in batch] == ["MUS-335"]

        plan = build_batch002_readiness_plan(store, target_count=5, alt_count=2)
        assert [p["reference_id"] for p in plan["proposed_candidates"]] == ["MUS-335"]
    finally:
        store.close()


def test_mus355_comparative_tooth_study_single_taxon_scope() -> None:
    ident = _ident("MUS-355", "COMPARATIVE TOOTH STUDY MODEL", itype="educational_concept", anat="comparative dentition", acls="educational_model")
    varanus = _cand(
        "MUS-355",
        "0274e6ce2188494cb8e9dc3e8955dc51",
        "Reptile - dentition Varanus beccarii",
        "Varanus beccarii comparative-anatomy dentition",
        creator="Secteur Sciences et Technologies – AMU",
    )
    mouse = _cand(
        "MUS-355",
        "6e0f585601094dc3b08c06e636b0be05",
        "Mammifère - dentition Mus musculus",
        "Mus musculus comparative-anatomy dentition",
        creator="Secteur Sciences et Technologies – AMU",
    )
    verifs = {
        varanus.candidate_id: _verif(ident, varanus),
        mouse.candidate_id: _verif(ident, mouse),
    }
    audit = search_candidate_db_for_comparative_dentition([varanus, mouse], verifs)
    assert audit["single_model_satisfies_full_comparative_study"] is False
    assert audit["amu_comparative_series_count"] == 2
    assert len(audit["verified_relevant_mus355_candidates"]) == 2


def test_mus215_golden_toad_never_infers_incilius_periglenes_without_voucher() -> None:
    ident = _ident("MUS-215", "TOAD", sci="Bufonidae")
    golden = _cand(
        "MUS-215",
        "67c42dbbe9774c629238a1c3b5d0e52b",
        "Golden toad",
        "The golden toad (Incilius periglenes) is an extinct species of true toad from Monteverde.",
        creator="Curatorium",
        verts=759175,
    )
    ver = _verif(ident, golden)
    ver.visual_verification.concerns = ["Unrealistically bright orange coloration"]

    res = evaluate_toad_identity_claim(golden, ver)
    assert res["exact_species_established"] is False
    assert res["scientific_match_classification"] == "RELATED"
    assert res["recommendation"] == "DEMOTE_TO_MANUAL_REVIEW"


def test_isolated_phase6_2_1_exports_and_staged_comparison(tmp_path: Path) -> None:
    prod_json = EXPORTS_DIR / "phase6_2_1_candidate_correction.json"
    before_prod = prod_json.read_bytes() if prod_json.exists() else None
    before_models_cnt = sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    store = CurationStore(tmp_path / "iso.sqlite")
    try:
        id_332 = _ident("MUS-332", "SKULL OF CAT", itype="zoological_anatomy", anat="skull", acls="skull", sci="Felis catus")
        id_323 = _ident("MUS-323", "INTERNAL STRUCTURE OF HUMAN HEART", itype="human_anatomy", anat="heart internal structure", acls="anatomical_cross_section", sci="Homo sapiens")
        store.upsert_identities([id_332, id_323])

        cat_partial = _cand("MUS-332", "5f84fe6188f440e3ba82ada5bc0b7526", "Domestic Cat Cranium", "photogrammetry", creator="DocCopemys")
        cat_full = _cand("MUS-332", "42f9f5f91f1844688bf717a59586da40", "Domestic Cat Skull (full)", "Complete Felis catus skull", creator="RISD Nature Lab", verts=553208)
        heart_ext = _cand("MUS-323", "8199e0e5b5c74104b69324d846f10278", "Human Heart Donation #277", "Fixed donor heart", creator="VisibleHeartLabs", verts=149966)

        store.save_discovery_batch("MUS-332", ["sketchfab"], [cat_partial, cat_full], [])
        store.save_discovery_batch("MUS-323", ["sketchfab"], [heart_ext], [])
        store.save_verification_batch("MUS-332", [_verif(id_332, cat_partial, mclass="EXACT_SPECIES"), _verif(id_332, cat_full, mclass="EXACT_SPECIES")])
        store.save_verification_batch("MUS-323", [_verif(id_323, heart_ext, mclass="EXACT_SPECIES")])

        store.save_curator_review(
            CuratorReviewRecord(
                candidate_id=cat_partial.candidate_id,
                reference_id="MUS-332",
                source_name="sketchfab",
                source_model_id=cat_partial.source_model_id,
                batch_id="phase5_pilot",
                manual_museum_approval="APPROVED",
                presentation_limitations=["PARTIAL_CROPPED_SCAN"],
                reviewer_notes="Partial scan",
                reviewed_at="2026-12-26T00:00:00+00:00",
            )
        )
        store.save_technical_validation(
            TechnicalValidationResult(
                candidate_id=cat_partial.candidate_id,
                reference_id="MUS-332",
                staged_file_path=str(tmp_path / "cat_cranium.glb"),
                technical_status="TECHNICAL_PASS",
                triangle_count=249970,
                validated_at="2026-12-26T00:00:00+00:00",
            )
        )

        payload = build_phase6_2_1_corrected_shortlist(store)
        paths = export_phase6_2_1_deliverables(payload, tmp_path / "exports")
        assert all(p.is_file() for p in paths.values())
        eval_by_ref = {e["reference_id"]: e for e in payload["exact_species_alternatives_evaluation"]}
        assert eval_by_ref["MUS-332"]["evaluation_verdict"] == "RECOMMENDED_UPGRADE_FOR_PARTIAL_SCAN"
        assert eval_by_ref["MUS-323"]["evaluation_verdict"] == "DO_NOT_REPLACE_STAGED"
        if before_prod is not None:
            assert prod_json.read_bytes() == before_prod
        assert sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file()) == before_models_cnt
    finally:
        store.close()
