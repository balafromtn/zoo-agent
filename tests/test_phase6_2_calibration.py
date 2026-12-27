"""Phase 6.2 regression tests: specimen isolation, dual presentation, consistency & preservation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import pytest
import trimesh

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import synthesize_phase6_2_assessment
from src.curation.quality_models import MultimodalQualityLLMResult
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_models import BatchSelectionEntry
from src.curation.stage6_2_pipeline import build_batch002_readiness_plan, run_phase6_2_calibration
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
        creator="MuseumCreator",
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url="https://cdn.example/prev.jpg",
        license="CC Attribution",
        downloadable_status="downloadable",
        identity_type="human_anatomy",
        asset_class="internal_organ",
        query_used=title.lower(),
        discovery_timestamp="2026-12-27T00:00:00+00:00",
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
        visual_verification=VisualVerificationResult(executed=True, is_actual_3d_preview=True, preview_available=True, confidence=0.95),
        organism_match="EXACT",
        anatomy_match="EXACT",
        scientific_match_class=mclass,  # type: ignore[arg-type]
        confidence=0.95,
        verification_status="VERIFIED_RELEVANT",
        license_classification="CC_BY",
        original_license="CC Attribution",
        verification_timestamp="2026-12-27T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


def _bright_contrast_png(path: Path) -> None:
    arr = np.full((64, 64, 3), (140, 145, 152), dtype=np.uint8)
    arr[12:52, 12:52] = (180, 75, 65)
    arr[20:44, 20:44] = (235, 130, 115)
    Image.fromarray(arr).save(path, format="PNG")


def _dark_low_contrast_png(path: Path) -> None:
    arr = np.full((64, 64, 3), (45, 45, 48), dtype=np.uint8)
    arr[18:46, 18:46] = (28, 28, 30)
    Image.fromarray(arr).save(path, format="PNG")


# 1. Flat liver-like illustration with floating labels -> consistent THIN_OR_FLAT + REJECT
def test_1_flat_liver_with_floating_labels_consistent_reject(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    flat_slab = trimesh.creation.box(extents=(2.0, 1.5, 0.08)).subdivide().subdivide()  # 192 faces, ratio = 0.04
    sc.add_geometry(flat_slab, geom_name="Liver_Slab", node_name="Liver_Slab")
    for idx in range(3):
        lbl = trimesh.creation.box(extents=(0.25, 0.05, 0.01))
        lbl.apply_translation([2.5, idx * 0.3, 0.0])
        sc.add_geometry(lbl, geom_name=f"Label_{idx}", node_name=f"Label_{idx}")
    glb = tmp_path / "flat_liver.glb"
    sc.export(glb, file_type="glb")

    iso, _bb = analyze_specimen_isolation(glb)
    assert iso.isolation_applied is True
    assert len(iso.excluded_floating_labels) == 3
    assert iso.specimen_only_obb_min_max < 0.095

    geom = inspect_geometry_quality(glb, item_name="HUMAN LIVER", anatomical_target="liver", asset_class="internal_organ", model_title="Liver Card")
    ident = _ident("MUS-319", "HUMAN LIVER", anat="liver")
    cand = _cand("MUS-319", "flat_l", "3d Model Liver")
    verif = _verif(ident, cand)
    tech = TechnicalValidationResult(candidate_id=cand.candidate_id, reference_id="MUS-319", triangle_count=12000, technical_status="TECHNICAL_PASS", validated_at="now")
    p = tmp_path / "s.png"
    _bright_contrast_png(p)
    vis = analyze_render_visibility({"three_quarter": p})
    llm = MultimodalQualityLLMResult(executed=True, visible_object="flat liver card", is_recognizable=True, is_genuinely_3d=False, consistent_with_requested_specimen=True, confidence=0.90)
    rec = synthesize_phase6_2_assessment(ident, cand, verif, tech, geom, iso, vis, vis, llm, [])
    assert rec.geometry_quality == "THIN_OR_FLAT"
    assert rec.visual_quality == "POOR"
    assert rec.curator_suitability == "REJECT"


# 2. Genuine volumetric liver model (e.g. thick organ + textures) -> GENUINE_3D + MUSEUM_READY_CANDIDATE
def test_2_genuine_volumetric_liver_model_accepted(tmp_path: Path) -> None:
    organ = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    organ.apply_scale([1.4, 1.0, 0.55])  # realistic anatomical lobe thickness (0.55/1.4 = 0.39)
    glb = tmp_path / "vol_liver.glb"
    organ.export(glb, file_type="glb")

    iso, _ = analyze_specimen_isolation(glb)
    assert iso.specimen_only_obb_min_max > 0.35

    geom = inspect_geometry_quality(glb, item_name="HUMAN LIVER", anatomical_target="liver", asset_class="internal_organ", model_title="Human Liver", material_count=2, texture_count=2)
    ident = _ident("MUS-319", "HUMAN LIVER", anat="liver")
    cand = _cand("MUS-319", "vol_l", "Volumetric Human Liver")
    verif = _verif(ident, cand)
    tech = TechnicalValidationResult(candidate_id=cand.candidate_id, reference_id="MUS-319", triangle_count=60000, material_count=2, texture_count=2, technical_status="TECHNICAL_PASS", validated_at="now")
    p = tmp_path / "v.png"
    _bright_contrast_png(p)
    vis = analyze_render_visibility({"three_quarter": p})
    llm = MultimodalQualityLLMResult(executed=True, visible_object="volumetric liver", is_recognizable=True, is_genuinely_3d=True, consistent_with_requested_specimen=True, anatomical_parts_distinguishable=True, suitable_for_educational_exploration=True, organism_match="EXACT", anatomy_match="EXACT", suggested_visual_rating="GOOD", confidence=0.95)
    rec = synthesize_phase6_2_assessment(ident, cand, verif, tech, geom, iso, vis, vis, llm, [])
    assert rec.geometry_quality == "GENUINE_3D"
    assert rec.curator_suitability == "MUSEUM_READY_CANDIDATE"


# 3 & 10. Auxiliary calibration cube affecting framing & specimen-only OBB bounds
def test_3_and_10_calibration_cube_isolated_and_specimen_bounds_computed(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    body.apply_scale([1.8, 0.9, 0.6])
    sc.add_geometry(body, geom_name="Scorpion_Body", node_name="Scorpion_Body")
    cube = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    cube.apply_translation([8.0, 0.0, 0.0])  # distant calibration checkerboard cube!
    sc.add_geometry(cube, geom_name="CalibCube", node_name="CalibCube")
    glb = tmp_path / "with_cube.glb"
    sc.export(glb, file_type="glb")

    iso, bb = analyze_specimen_isolation(glb)
    assert iso.isolation_applied is True
    assert "CalibCube" in iso.excluded_calibration_cubes
    assert "Scorpion_Body" in iso.specimen_mesh_names
    # Scene OBB length stretched out by distant cube (~10), specimen-only max dim ~ 3.6!
    assert max(iso.complete_scene_obb_dims) > 7.0
    assert max(iso.specimen_only_obb_dims) < 4.0
    assert bb["exclude_node_names"] == ["CalibCube"]


# 4. Small but biologically meaningful appendages MUST be preserved!
def test_4_small_biological_appendages_preserved(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    carapace = trimesh.creation.icosphere(subdivisions=4, radius=1.5)  # 5120 faces
    sc.add_geometry(carapace, geom_name="Carapace", node_name="Carapace")
    # Two small biological antennae / appendages (> 60 faces, tubular, attached near core)
    ant_l = trimesh.creation.cylinder(radius=0.06, height=1.2, sections=16)  # 62 faces
    ant_l.apply_translation([1.4, 0.3, 0.0])
    sc.add_geometry(ant_l, geom_name="Left_Antenna", node_name="Left_Antenna")
    ant_r = trimesh.creation.cylinder(radius=0.06, height=1.2, sections=16)
    ant_r.apply_translation([1.4, -0.3, 0.0])
    sc.add_geometry(ant_r, geom_name="Right_Antenna", node_name="Right_Antenna")
    glb = tmp_path / "shrimp_appendages.glb"
    sc.export(glb, file_type="glb")

    iso, _ = analyze_specimen_isolation(glb)
    assert iso.isolation_applied is False
    assert iso.excluded_calibration_cubes == []
    assert iso.excluded_floating_labels == []
    assert set(["Carapace", "Left_Antenna", "Right_Antenna"]).issubset(set(iso.specimen_mesh_names))


# 5. Genuine specimen with multiple disconnected anatomical components preserved
def test_5_disconnected_anatomical_components_preserved(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    for pname, x in (("Cranium_Part", 0.0), ("Mandible_Part", 2.2), ("Hyoid_Bone", 3.4)):
        part = trimesh.creation.icosphere(subdivisions=3, radius=0.7)  # 1280 faces each
        part.apply_translation([x, 0.0, 0.0])
        sc.add_geometry(part, geom_name=pname, node_name=pname)
    glb = tmp_path / "multipart_skull.glb"
    sc.export(glb, file_type="glb")

    iso, _ = analyze_specimen_isolation(glb)
    assert iso.isolation_applied is False
    assert len(iso.specimen_mesh_names) == 3


# 6. Intentional anatomical cavities and openings -> ANATOMICALLY_EXPECTED_OPENINGS + GENUINE_3D
def test_6_intentional_anatomical_openings_accepted(tmp_path: Path) -> None:
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    keep = sph.triangles_center[:, 2] < 0.72
    open_cav = trimesh.Trimesh(vertices=sph.vertices, faces=sph.faces[keep], process=True)
    glb = tmp_path / "skull_foramen.glb"
    open_cav.export(glb, file_type="glb")

    geom = inspect_geometry_quality(glb, item_name="HUMAN SKULL", anatomical_target="skull", asset_class="skull", model_title="Skull")
    assert geom.opening_assessment == "ANATOMICALLY_EXPECTED_OPENINGS"
    assert geom.geometry_quality == "GENUINE_3D"


# 7. Unexplained missing geometry (large non-anatomical shell missing back >45% open boundary)
def test_7_unexplained_missing_geometry_flagged_incomplete(tmp_path: Path) -> None:
    # Single open hemispherical shell for a solid whole-organism body request -> >45% boundary edge ratio
    sph = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    keep = np.abs(sph.triangles_center[:, 2]) < 0.25  # thin open band missing both top and bottom (>55% boundary!)
    broken_band = trimesh.Trimesh(vertices=sph.vertices, faces=sph.faces[keep], process=True)
    glb = tmp_path / "missing_back.glb"
    broken_band.export(glb, file_type="glb")

    geom = inspect_geometry_quality(glb, item_name="WHOLE FISH", asset_class="whole_organism", model_title="Fish Shell")
    assert geom.opening_assessment == "MISSING_GEOMETRY_SUSPECTED"
    assert geom.geometry_quality == "INCOMPLETE"


# 8. Original material versus normalized studio rendering (e.g. MUS-318 Larynx presentation gap)
def test_8_original_vs_normalized_presentation_gap_detected(tmp_path: Path) -> None:
    glb = tmp_path / "larynx.glb"
    trimesh.creation.icosphere(subdivisions=3, radius=1.0).export(glb, file_type="glb")
    iso, _ = analyze_specimen_isolation(glb)
    geom = inspect_geometry_quality(glb, item_name="HUMAN LARYNX", anatomical_target="larynx", asset_class="internal_organ", model_title="Larynx")

    p_studio = tmp_path / "studio.png"
    p_orig = tmp_path / "orig.png"
    _bright_contrast_png(p_studio)
    _dark_low_contrast_png(p_orig)
    studio_vis = analyze_render_visibility({"three_quarter": p_studio})
    orig_vis = analyze_render_visibility({"original_viewer": p_orig})

    ident = _ident("MUS-318", "HUMAN LARYNX", anat="larynx")
    cand = _cand("MUS-318", "larynx1", "Larynx")
    verif = _verif(ident, cand)
    tech = TechnicalValidationResult(candidate_id=cand.candidate_id, reference_id="MUS-318", triangle_count=80000, technical_status="TECHNICAL_PASS", validated_at="now")
    llm = MultimodalQualityLLMResult(executed=True, visible_object="larynx", is_recognizable=True, is_genuinely_3d=True, consistent_with_requested_specimen=True, anatomical_parts_distinguishable=True, suitable_for_educational_exploration=True, organism_match="EXACT", anatomy_match="EXACT", suggested_visual_rating="GOOD", confidence=0.90)

    rec = synthesize_phase6_2_assessment(ident, cand, verif, tech, geom, iso, studio_vis, orig_vis, llm, [])
    assert rec.dual_presentation.presentation_gap_detected is True
    assert rec.dual_presentation.normalized_studio_rating in ("GOOD", "EXCELLENT")
    assert rec.dual_presentation.original_viewer_rating == "POOR"
    assert rec.visual_quality != "EXCELLENT"
    assert rec.curator_suitability == "NEEDS_OPTIMIZATION"


# 9. Conflicting Qwen and geometry evidence -> manual review (not blind rejection or auto-approval)
def test_9_conflicting_qwen_and_geometry_routes_to_manual_review(tmp_path: Path) -> None:
    glb = tmp_path / "solid_sponge.glb"
    trimesh.creation.icosphere(subdivisions=3, radius=1.0).export(glb, file_type="glb")
    iso, _ = analyze_specimen_isolation(glb)
    geom = inspect_geometry_quality(glb, item_name="SPONGE", asset_class="whole_organism", model_title="Siphonia", material_count=1, texture_count=1)
    p = tmp_path / "studio.png"
    _bright_contrast_png(p)
    vis = analyze_render_visibility({"three_quarter": p})

    ident = _ident("MUS-003", "SPONGE", itype="zoological_higher_taxon", acls="whole_organism")
    cand = _cand("MUS-003", "sponge1", "Siphonia")
    verif = _verif(ident, cand, mclass="SAME_HIGHER_TAXON")
    tech = TechnicalValidationResult(candidate_id=cand.candidate_id, reference_id="MUS-003", triangle_count=60000, material_count=1, texture_count=1, technical_status="TECHNICAL_PASS", validated_at="now")
    # Qwen incorrectly claims is_genuinely_3d=False despite solid 1.0 volumetric sphere!
    llm = MultimodalQualityLLMResult(executed=True, visible_object="fossil sponge", is_recognizable=True, is_genuinely_3d=False, consistent_with_requested_specimen=True, organism_match="EXACT", anatomy_match="EXACT", confidence=0.85)
    rec = synthesize_phase6_2_assessment(ident, cand, verif, tech, geom, iso, vis, vis, llm, [])
    assert rec.geometry_quality == "GENUINE_3D"
    assert rec.evidence_consistent is False
    assert rec.curator_suitability == "NEEDS_MANUAL_REVIEW"


# 11. Existing label detection distinguishes real semantic parts vs filename/LLM hallucinations
def test_11_label_detection_distinguishes_real_parts_vs_filename_boilerplate(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    for pname, off in (("Mandible_Left", 0.0), ("Cranium_Upper", 1.5)):
        m = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        m.apply_translation([off, 0.0, 0.0])
        sc.add_geometry(m, geom_name=pname, node_name=pname)
    glb_real = tmp_path / "real_parts.glb"
    sc.export(glb_real, file_type="glb")
    g_real = inspect_geometry_quality(glb_real, item_name="HUMAN SKULL", anatomical_target="skull", model_title="Skull")
    assert g_real.has_semantic_part_names is True

    # Single filename boilerplate (.fbx / RootNode / Sketchfab_model) must NOT count as labelled!
    sc_fake = trimesh.Scene()
    m0 = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    sc_fake.add_geometry(m0, geom_name="cfe80b6a3d8240e78ba155e4fec0a6ca.fbx", node_name="RootNode")
    glb_fake = tmp_path / "fake_name.glb"
    sc_fake.export(glb_fake, file_type="glb")
    g_fake = inspect_geometry_quality(glb_fake, item_name="SEAURCHIN", model_title="Sea Urchin")
    assert g_fake.has_semantic_part_names is False


# 12. Preservation of original GLB hashes & modification timestamps + production isolation
@pytest.mark.asyncio
async def test_12_original_glb_hashes_timestamps_and_production_preserved(tmp_path: Path) -> None:
    before_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    prod_report = EXPORTS_DIR / "phase6_2_quality_calibration_report.json"
    before_prod = prod_report.read_bytes() if prod_report.exists() else None

    staging = tmp_path / "batch_001"
    exports = tmp_path / "exports"
    staging.mkdir(parents=True)

    ident = _ident("MUS-065", "THELYPHONIDA", itype="zoological_species", acls="whole_organism")
    cand = _cand("MUS-065", "whip1", "Taiwan Whip Scorpion")
    verif = _verif(ident, cand, mclass="SAME_GENUS")

    glb = staging / "whip.glb"
    sc = trimesh.Scene()
    sc.add_geometry(trimesh.creation.icosphere(subdivisions=3, radius=1.0), geom_name="Specimen", node_name="Specimen")
    cube = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    cube.apply_translation([5.0, 0.0, 0.0])
    sc.add_geometry(cube, geom_name="Cube_0", node_name="Cube_0")
    sc.export(glb, file_type="glb")

    before_sha = hashlib.sha256(glb.read_bytes()).hexdigest()
    before_mtime = glb.stat().st_mtime

    mv_dir = staging / "multiviews" / "MUS-065_whip1"
    mv_dir.mkdir(parents=True)
    for vn in ("three_quarter", "front", "side", "rear", "close_up", "iso_three_quarter", "iso_front", "iso_side", "iso_rear", "iso_close_up", "original_viewer"):
        _bright_contrast_png(mv_dir / f"{vn}.png")

    (staging / "phase6_batch_001_selection_manifest.json").write_text(
        json.dumps(
            {
                "batch_id": "batch_001",
                "assets": [
                    BatchSelectionEntry(
                        batch_id="batch_001", batch_slot=1, selection_priority_tier="P2_SAME_GENUS",
                        selection_reason="test", reference_id="MUS-065", item_name="THELYPHONIDA",
                        identity_type="zoological_species", candidate_id=cand.candidate_id,
                        source_name="sketchfab", source_model_id="whip1", model_title=cand.model_title,
                        creator="MuseumCreator", model_url=cand.model_url, organism_match="EXACT",
                        anatomy_match="EXACT", scientific_match_class="SAME_GENUS",
                        specimen_presentation_label="GENUS_LEVEL_REPRESENTATIVE", verification_status="VERIFIED_RELEVANT",
                        verification_confidence=0.95, license_classification="CC0", downloadable_status="downloadable",
                    ).model_dump()
                ],
            }
        ),
        encoding="utf-8",
    )

    store = CurationStore(db_path=tmp_path / "p62.sqlite")
    store.upsert_identities([ident])
    store.save_discovery_batch("MUS-065", ["sketchfab"], [cand], [])
    store.save_verification_batch("MUS-065", [verif])
    store.save_download_attempt(
        DownloadAttemptRecord(
            candidate_id=cand.candidate_id, reference_id="MUS-065", source_name="sketchfab",
            source_model_id="whip1", download_status="DOWNLOADED", local_path=str(glb),
            extracted_mesh_path=str(glb), sha256=before_sha, downloaded_at="now",
        )
    )
    store.save_technical_validation(
        TechnicalValidationResult(
            candidate_id=cand.candidate_id, reference_id="MUS-065", triangle_count=30000,
            material_count=1, texture_count=1, technical_status="TECHNICAL_PASS",
            blender_version="5.3.1", validated_at="now",
        )
    )

    def ollama_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "visible_object": "whip scorpion isolated",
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
                            "evidence": ["Clear 3D specimen"],
                            "reasons": ["Isolated framing clear"],
                        }
                    )
                }
            },
        )

    try:
        rep = await run_phase6_2_calibration(
            batch_id="batch_001",
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            ollama_transport=httpx.MockTransport(ollama_handler),
            skip_blender_in_test=True,
        )
        assert rep["new_downloads_performed"] == 0
        assert rep["assets_reassessed"] == 1
        assert (exports / "phase6_2_quality_calibration_report.json").is_file()
        assert (exports / "phase6_2_asset_reassessment.csv").is_file()
        assert (exports / "phase6_2_before_after_comparison.csv").is_file()
        assert (exports / "phase6_2_visual_contact_sheet.png").is_file()
        assert (exports / "phase6_2_batch002_readiness.csv").is_file()
        assert (exports / "phase6_2_review.md").is_file()
        assert len(store.all_phase6_2_assessments("batch_001")) == 1
    finally:
        store.close()

    assert hashlib.sha256(glb.read_bytes()).hexdigest() == before_sha
    assert glb.stat().st_mtime == before_mtime
    assert sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file()) == before_models
    if before_prod is not None:
        assert prod_report.read_bytes() == before_prod
