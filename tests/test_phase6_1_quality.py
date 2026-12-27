"""Phase 6.1 regression tests for museum-grade 3D quality, geometry defects, render visibility, and labelling."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import pytest
import trimesh

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.batch_selector import select_expansion_batch
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.metadata_screener import assign_shortlists, screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import (
    extract_educational_label_cues,
    synthesize_quality_classifications,
)
from src.curation.quality_models import MultimodalQualityLLMResult
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_models import BatchSelectionEntry
from src.curation.stage6_1_pipeline import run_phase6_1_reassessment
from src.curation.store import CurationStore
from src.curation.verification_models import (
    CandidateVerificationRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)


def _ident(ref: str, name: str, itype: str = "human_anatomy", anat: str | None = None, acls: str = "internal_organ") -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref,
        original_name=name,
        original_category="CHORDATA",
        scientific_name="Homo sapiens" if itype == "human_anatomy" else name.title(),
        accepted_scientific_name="Homo sapiens" if itype == "human_anatomy" else name.title(),
        taxonomic_rank="SPECIES",
        identity_type=itype,
        anatomical_target=anat,
        asset_class=acls,
        resolution_status="RESOLVED",
    )


def _cand(ref: str, mid: str, title: str, desc: str = "", verts: int = 40000) -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref, "sketchfab", mid),
        reference_id=ref,
        source_name="sketchfab",
        source_model_id=mid,
        model_title=title,
        model_description=desc,
        creator="AnatomyLab",
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url="https://cdn.example/prev.jpg",
        license="CC Attribution",
        downloadable_status="downloadable",
        identity_type="human_anatomy",
        asset_class="internal_organ",
        query_used=title.lower(),
        discovery_timestamp="2026-12-26T00:00:00+00:00",
        initial_match_signals={"vertex_count": verts, "face_count": verts * 2},
    )


def _verif(ident: NormalizedSpecimenRecord, cand: DiscoveredCandidate, mclass: str = "EXACT_SPECIES") -> CandidateVerificationRecord:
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
        visual_verification=VisualVerificationResult(executed=True, confidence=0.95),
        organism_match="EXACT",
        anatomy_match="EXACT",
        scientific_match_class=mclass,  # type: ignore[arg-type]
        confidence=0.95,
        verification_status="VERIFIED_RELEVANT",
        license_classification="CC_BY",
        original_license="CC Attribution",
        verification_timestamp="2026-12-26T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


def test_flat_2d_illustration_glb_detected_and_rejected(tmp_path: Path) -> None:
    flat_box = trimesh.creation.box(extents=(10.0, 8.0, 0.12))
    glb = tmp_path / "flat_liver_card.glb"
    flat_box.export(glb, file_type="glb")

    geom = inspect_geometry_quality(
        glb, item_name="HUMAN LIVER", anatomical_target="liver", asset_class="internal_organ", model_title="3d Model Liver"
    )
    assert geom.thin_or_flat_suspected is True
    assert geom.geometry_quality == "THIN_OR_FLAT"

    ident = _ident("MUS-319", "HUMAN LIVER", anat="liver")
    cand = _cand("MUS-319", "flat_liver", "3d Model Liver")
    verif = _verif(ident, cand)
    tech = TechnicalValidationResult(
        candidate_id=cand.candidate_id, reference_id="MUS-319", triangle_count=12000, technical_status="TECHNICAL_PASS", validated_at="now"
    )
    vis = analyze_render_visibility({})
    llm = MultimodalQualityLLMResult(
        executed=True, visible_object="flat red card", is_recognizable=True, is_genuinely_3d=False,
        consistent_with_requested_specimen=True, suggested_visual_rating="POOR", confidence=0.9,
    )
    res = synthesize_quality_classifications(ident, cand, verif, tech, geom, vis, llm, [])
    assert res.geometry_quality == "THIN_OR_FLAT"
    assert res.visual_quality == "POOR"
    assert res.curator_suitability == "REJECT"


def test_genuine_volumetric_model_passes_as_museum_ready(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    glb = tmp_path / "heart_volume.glb"
    sphere.export(glb, file_type="glb")

    geom = inspect_geometry_quality(
        glb, item_name="HUMAN HEART", anatomical_target="heart", asset_class="internal_organ",
        model_title="Human Heart", material_count=2, texture_count=2,
    )
    assert geom.thin_or_flat_suspected is False
    assert geom.geometry_quality == "GENUINE_3D"
    assert geom.opening_assessment == "NONE_OR_WATERTIGHT"

    # Good bright studio preview PNG with foreground contrast
    p_png = tmp_path / "tq.png"
    arr = np.full((128, 128, 3), (51, 56, 64), dtype=np.uint8)
    arr[24:104, 24:104] = (180, 70, 65)
    arr[40:88, 40:88] = (230, 120, 110)
    Image.fromarray(arr).save(p_png, format="PNG")
    vis = analyze_render_visibility({"three_quarter": p_png})
    assert vis.low_visibility_suspected is False

    ident = _ident("MUS-313", "HUMAN HEART", anat="heart")
    cand = _cand("MUS-313", "vol_heart", "Anatomical Heart")
    verif = _verif(ident, cand)
    tech = TechnicalValidationResult(
        candidate_id=cand.candidate_id, reference_id="MUS-313", triangle_count=60000,
        material_count=2, texture_count=2, technical_status="TECHNICAL_PASS", validated_at="now",
    )
    llm = MultimodalQualityLLMResult(
        executed=True, visible_object="human heart", is_recognizable=True, is_genuinely_3d=True,
        consistent_with_requested_specimen=True, anatomical_parts_distinguishable=True,
        suitable_for_educational_exploration=True, labels_already_present=False,
        organism_match="EXACT", anatomy_match="EXACT", suggested_visual_rating="EXCELLENT", confidence=0.95,
    )
    res = synthesize_quality_classifications(ident, cand, verif, tech, geom, vis, llm, [])
    assert res.visual_quality == "EXCELLENT"
    assert res.geometry_quality == "GENUINE_3D"
    assert res.label_readiness == "ANNOTATION_READY"
    assert res.curator_suitability == "MUSEUM_READY_CANDIDATE"


def test_intentional_anatomical_openings_not_misclassified_as_defects(tmp_path: Path) -> None:
    # Hollow anatomical structure with intentional aperture/foramen (subdivided skull/larynx cavity)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    keep = sph.triangles_center[:, 2] < 0.70  # remove top foramen cap -> intentional opening
    open_cavity = trimesh.Trimesh(vertices=sph.vertices, faces=sph.faces[keep], process=True)
    glb = tmp_path / "open_larynx_tube.glb"
    open_cavity.export(glb, file_type="glb")

    geom = inspect_geometry_quality(
        glb, item_name="HUMAN LARYNX", anatomical_target="larynx", asset_class="internal_organ", model_title="Larynx"
    )
    assert geom.open_boundary_edge_ratio > 0.0
    assert geom.opening_assessment == "ANATOMICALLY_EXPECTED_OPENINGS"
    assert geom.geometry_quality == "GENUINE_3D"


def test_accidental_geometry_defects_and_degenerate_faces_flagged(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    # Inject degenerate zero-area triangles (> 10% of faces)
    bad_faces = np.tile(np.array([[0, 0, 1]]), (40, 1))
    mixed_faces = np.vstack([sphere.faces, bad_faces])
    broken = trimesh.Trimesh(vertices=sphere.vertices, faces=mixed_faces, process=False)
    glb = tmp_path / "broken_mesh.glb"
    broken.export(glb, file_type="glb")

    geom = inspect_geometry_quality(glb, item_name="FISH", asset_class="whole_organism", model_title="Damaged Mesh")
    assert geom.degenerate_face_ratio > 0.05
    assert geom.geometry_quality == "POSSIBLE_DEFECT"
    assert geom.opening_assessment == "POSSIBLE_SCAN_DEFECT"


def test_floating_labels_detected_distinctly(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    core = trimesh.creation.box(extents=(2.0, 2.0, 0.25))
    sc.add_geometry(core, geom_name="Liver_Body", node_name="Liver_Body")
    for idx in range(4):
        lbl = trimesh.creation.box(extents=(0.2, 0.06, 0.005))
        lbl.apply_translation([2.5, idx * 0.4, 0.0])
        sc.add_geometry(lbl, geom_name=f"Label_Text_{idx}", node_name=f"Label_Text_{idx}")
    glb = tmp_path / "floating_labels.glb"
    sc.export(glb, file_type="glb")

    geom = inspect_geometry_quality(glb, item_name="HUMAN LIVER", anatomical_target="liver", model_title="Liver Card")
    assert geom.floating_label_suspected is True
    assert geom.thin_or_flat_suspected is True
    assert geom.geometry_quality == "THIN_OR_FLAT"


def test_low_visibility_dark_materials_detected(tmp_path: Path) -> None:
    p_dark = tmp_path / "dark.png"
    arr = np.full((128, 128, 3), (51, 56, 64), dtype=np.uint8)
    # Very dark low-contrast foreground patch
    arr[30:90, 30:90] = (14, 15, 16)
    Image.fromarray(arr).save(p_dark, format="PNG")

    vis = analyze_render_visibility({"three_quarter": p_dark, "side": p_dark})
    assert vis.low_visibility_suspected is True
    assert any("very_dark_surface" in f or "low_tonal_contrast" in f for f in vis.visibility_flags)


def test_labelled_vs_unlabelled_annotation_ready_classification_and_ranking(tmp_path: Path) -> None:
    # 1. Existing labelled multi-part specimen
    sc = trimesh.Scene()
    for pname, off in (("Right_Ventricle", 0.0), ("Aortic_Arch", 1.2)):
        m = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        m.apply_translation([off, 0.0, 0.0])
        sc.add_geometry(m, geom_name=pname, node_name=pname)
    glb_lbl = tmp_path / "labelled_heart.glb"
    sc.export(glb_lbl, file_type="glb")

    geom_lbl = inspect_geometry_quality(glb_lbl, item_name="HUMAN HEART", anatomical_target="heart", model_title="Heart Anatomy (Labeled)")
    assert geom_lbl.has_semantic_part_names is True

    ident = _ident("MUS-313", "HUMAN HEART", anat="heart")
    cand_lbl = _cand("MUS-313", "m_lbl", "Human Heart Anatomical Labels Dissection", desc="Labeled anatomy with anatomical parts")
    cand_unlbl = _cand("MUS-313", "m_unlbl", "Human Heart Scan")
    verif_lbl = _verif(ident, cand_lbl)
    verif_unlbl = _verif(ident, cand_unlbl)

    # Ranking must prefer labelled model first cleanly
    ranked = assign_shortlists([
        (cand_unlbl, verif_unlbl.metadata_screening),
        (cand_lbl, verif_lbl.metadata_screening),
    ])
    assert ranked[0][0].source_model_id == "m_lbl"
    assert verif_lbl.metadata_screening.label_priority_tier == 1

    # Batch selector also places labelled before bare unlabelled
    store = CurationStore(db_path=tmp_path / "rank.sqlite")
    try:
        store.upsert_identities([ident])
        store.save_discovery_batch("MUS-313", ["sketchfab"], [cand_unlbl, cand_lbl], [])
        store.save_verification_batch("MUS-313", [verif_unlbl, verif_lbl])
        _rec, batch = select_expansion_batch(store, batch_id="batch_test", batch_size=2)
        assert batch[0].source_model_id == "m_lbl"
    finally:
        store.close()

    # Unlabelled good volumetric model MUST remain eligible as ANNOTATION_READY
    p_png = tmp_path / "good.png"
    arr = np.full((64, 64, 3), (51, 56, 64), dtype=np.uint8)
    arr[12:52, 12:52] = (170, 90, 80)
    arr[20:44, 20:44] = (210, 140, 120)
    Image.fromarray(arr).save(p_png, format="PNG")
    vis = analyze_render_visibility({"three_quarter": p_png})
    tech = TechnicalValidationResult(
        candidate_id=cand_unlbl.candidate_id, reference_id="MUS-313", triangle_count=40000,
        material_count=1, texture_count=1, technical_status="TECHNICAL_PASS", validated_at="now",
    )
    geom_unlbl = inspect_geometry_quality(glb_lbl, item_name="HUMAN HEART", anatomical_target="heart", model_title="Heart")
    geom_unlbl = geom_unlbl.model_copy(update={"has_semantic_part_names": False, "semantic_node_names": []})
    llm_unlbl = MultimodalQualityLLMResult(
        executed=True, visible_object="heart", is_recognizable=True, is_genuinely_3d=True,
        consistent_with_requested_specimen=True, anatomical_parts_distinguishable=True,
        suitable_for_educational_exploration=True, labels_already_present=False,
        organism_match="EXACT", anatomy_match="EXACT", suggested_visual_rating="GOOD", confidence=0.92,
    )
    res_unlbl = synthesize_quality_classifications(ident, cand_unlbl, verif_unlbl, tech, geom_unlbl, vis, llm_unlbl, [])
    assert res_unlbl.label_readiness == "ANNOTATION_READY"
    assert res_unlbl.curator_suitability == "MUSEUM_READY_CANDIDATE"


@pytest.mark.asyncio
async def test_phase6_1_reassessment_isolated_from_production(tmp_path: Path) -> None:
    before_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    prod_audit = EXPORTS_DIR / "phase6_1_quality_audit.json"
    before_prod = prod_audit.read_bytes() if prod_audit.exists() else None

    staging = tmp_path / "batch_001"
    exports = tmp_path / "exports"
    staging.mkdir(parents=True)
    ident = _ident("MUS-313", "HUMAN HEART", anat="heart")
    cand = _cand("MUS-313", "m1", "Human Heart Specimen")
    verif = _verif(ident, cand)

    glb = staging / "heart.glb"
    trimesh.creation.icosphere(subdivisions=2, radius=1.0).export(glb, file_type="glb")

    mv_dir = staging / "multiviews" / "MUS-313_m1"
    mv_dir.mkdir(parents=True)
    for v in ("three_quarter", "front", "side", "rear", "close_up"):
        arr = np.full((64, 64, 3), (51, 56, 64), dtype=np.uint8)
        arr[12:52, 12:52] = (165, 55, 55)
        arr[20:44, 20:44] = (225, 115, 105)
        Image.fromarray(arr).save(mv_dir / f"{v}.png", format="PNG")

    sel_manifest = {
        "batch_id": "batch_001",
        "assets": [
            BatchSelectionEntry(
                batch_id="batch_001", batch_slot=1, selection_priority_tier="P1_EXACT_SPECIES",
                selection_reason="test", reference_id="MUS-313", item_name="HUMAN HEART",
                identity_type="human_anatomy", anatomical_target="heart", candidate_id=cand.candidate_id,
                source_name="sketchfab", source_model_id="m1", model_title=cand.model_title,
                creator="AnatomyLab", model_url=cand.model_url, organism_match="EXACT",
                anatomy_match="EXACT", scientific_match_class="EXACT_SPECIES",
                specimen_presentation_label="EXACT_SPECIES_SPECIMEN", verification_status="VERIFIED_RELEVANT",
                verification_confidence=0.95, license_classification="CC_BY",
                downloadable_status="downloadable",
            ).model_dump()
        ],
    }
    (staging / "phase6_batch_001_selection_manifest.json").write_text(json.dumps(sel_manifest), encoding="utf-8")

    store = CurationStore(db_path=tmp_path / "p61.sqlite")
    store.upsert_identities([ident])
    store.save_discovery_batch("MUS-313", ["sketchfab"], [cand], [])
    store.save_verification_batch("MUS-313", [verif])
    store.save_download_attempt(
        DownloadAttemptRecord(
            candidate_id=cand.candidate_id, reference_id="MUS-313", source_name="sketchfab",
            source_model_id="m1", download_status="DOWNLOADED", local_path=str(glb),
            extracted_mesh_path=str(glb), downloaded_at="now",
        )
    )
    store.save_technical_validation(
        TechnicalValidationResult(
            candidate_id=cand.candidate_id, reference_id="MUS-313", triangle_count=50000,
            material_count=1, texture_count=1, technical_status="TECHNICAL_PASS",
            blender_version="5.3.1", validated_at="now",
        )
    )

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "visible_object": "human heart anatomical model",
                            "is_recognizable": True,
                            "is_genuinely_3d": True,
                            "consistent_with_requested_specimen": True,
                            "anatomical_parts_distinguishable": True,
                            "suitable_for_educational_exploration": True,
                            "visual_defects": [],
                            "labels_already_present": False,
                            "organism_match": "EXACT",
                            "anatomy_match": "EXACT",
                            "suggested_visual_rating": "GOOD",
                            "confidence": 0.92,
                            "evidence": ["Clear 3D heart mass across side and rear views"],
                            "reasons": ["Educational volumetric heart"],
                        }
                    )
                }
            },
        )

    try:
        rep = await run_phase6_1_reassessment(
            batch_id="batch_001",
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            ollama_transport=httpx.MockTransport(ollama_handler),
            skip_blender_in_test=True,
        )
        assert rep["assets_assessed"] == 1
        assert rep["curator_suitability_counts"] == {"MUSEUM_READY_CANDIDATE": 1}
        assert (exports / "phase6_1_quality_audit.json").is_file()
        assert (exports / "phase6_1_asset_assessment.csv").is_file()
        assert (exports / "phase6_1_visual_contact_sheet.png").is_file()
        assert (exports / "phase6_1_quality_review.md").is_file()
        assert len(store.all_quality_assessments("batch_001")) == 1
    finally:
        store.close()

    after_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    assert before_models == after_models
    if before_prod is not None:
        assert prod_audit.read_bytes() == before_prod
