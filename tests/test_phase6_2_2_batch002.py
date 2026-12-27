"""Phase 6.2.2 regression tests: Batch 002 revalidation, staging isolation, comparisons & rules."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import pytest
import trimesh

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.downloaders.base import DownloadResolution, SourceDownloadAdapter
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import synthesize_phase6_2_assessment
from src.curation.quality_models import MultimodalQualityLLMResult
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage5_models import TechnicalValidationResult
from src.curation.stage6_2_2_acquisition import (
    APPROVED_BATCH_002_SPECS,
    map_scientific_identity_classification,
    revalidate_approved_selection,
    run_phase6_2_2_batch002,
)
from src.curation.stage6_models import CuratorReviewRecord
from src.curation.store import CurationStore
from src.curation.verification_models import (
    CandidateVerificationRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)


def _ident(ref: str, name: str, sci: str, anat: str | None = None, acls: str = "whole_organism") -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref,
        original_name=name,
        original_category="ZOOLOGY",
        scientific_name=sci,
        accepted_scientific_name=sci,
        taxonomic_rank="SPECIES",
        identity_type="zoological_species",
        anatomical_target=anat,
        asset_class=acls,  # type: ignore[arg-type]
        resolution_status="RESOLVED",
    )


def _cand(ref: str, mid: str, title: str, creator: str = "MuseumLab", lic: str = "CC Attribution", verts: int = 40000) -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref, "sketchfab", mid),
        reference_id=ref,
        source_name="sketchfab",
        source_model_id=mid,
        model_title=title,
        model_description=title,
        creator=creator,
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url="https://cdn.example/prev.jpg",
        license=lic,
        downloadable_status="downloadable",
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used=title.lower(),
        discovery_timestamp="2026-12-27T00:00:00+00:00",
        initial_match_signals={"vertex_count": verts, "face_count": verts * 2},
    )


def _verif(ident: NormalizedSpecimenRecord, cand: DiscoveredCandidate, mclass: str = "REPRESENTATIVE", lic_cls: str = "CC_BY") -> CandidateVerificationRecord:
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
        license_classification=lic_cls,  # type: ignore[arg-type]
        original_license=cand.license,
        verification_timestamp="2026-12-27T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


class _MockGLBAdapter(SourceDownloadAdapter):
    source_name = "sketchfab"

    async def resolve_download(
        self, client: httpx.AsyncClient, candidate: DiscoveredCandidate, max_bytes: int
    ) -> DownloadResolution:
        return DownloadResolution(
            ok=True,
            download_url=f"https://mock.cdn.local/{candidate.source_model_id}.glb",
            file_ext="glb",
            declared_size=4096,
        )


def _glb_bytes() -> bytes:
    sc = trimesh.Scene()
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    sc.add_geometry(m, geom_name="SpecimenCore", node_name="SpecimenCore")
    return sc.export(file_type="glb")


def test_representative_broad_catalog_name_mismatch_not_falsely_rejected(tmp_path: Path) -> None:
    glb = tmp_path / "varanus.glb"
    glb.write_bytes(_glb_bytes())
    iso, _ = analyze_specimen_isolation(glb)
    geom = inspect_geometry_quality(glb, item_name="COMPARATIVE TOOTH STUDY MODEL", anatomical_target="comparative dentition", model_title="Reptile - dentition Varanus beccarii", material_count=2, texture_count=0)

    p = tmp_path / "view.png"
    arr = np.full((64, 64, 3), (140, 145, 152), dtype=np.uint8)
    arr[12:52, 12:52] = (180, 75, 65)
    arr[20:44, 20:44] = (235, 130, 115)
    Image.fromarray(arr).save(p, format="PNG")
    vis = analyze_render_visibility({"three_quarter": p})

    ident = _ident("MUS-355", "COMPARATIVE TOOTH STUDY MODEL", "Homo sapiens", anat="comparative dentition", acls="educational_model")
    cand = _cand("MUS-355", "0274e6ce2188494cb8e9dc3e8955dc51", "Reptile - dentition Varanus beccarii")
    verif = _verif(ident, cand, mclass="REPRESENTATIVE", lic_cls="CC_BY_NC_SA")
    tech = TechnicalValidationResult(candidate_id=cand.candidate_id, reference_id="MUS-355", triangle_count=60000, material_count=2, technical_status="TECHNICAL_PASS", validated_at="now")
    llm = MultimodalQualityLLMResult(
        executed=True,
        visible_object="Varanus beccarii segmented skull and dentition",
        is_recognizable=True,
        is_genuinely_3d=True,
        consistent_with_requested_specimen=False,
        anatomical_parts_distinguishable=True,
        suitable_for_educational_exploration=True,
        organism_match="EXACT",
        anatomy_match="RELATED",
        suggested_visual_rating="GOOD",
        confidence=0.92,
    )

    rec = synthesize_phase6_2_assessment(ident, cand, verif, tech, geom, iso, vis, vis, llm, [])
    assert rec.visual_quality in ("GOOD", "EXCELLENT")
    assert rec.curator_suitability != "REJECT"
    assert "vision_broad_catalog_vs_representative_taxon_name" in rec.quality_concerns


def test_specimen_isolator_preserves_embedded_internal_tubes_and_isolates_detached_cube(tmp_path: Path) -> None:
    sc = trimesh.Scene()
    body = trimesh.creation.icosphere(subdivisions=3, radius=2.0)  # 1280 faces
    sc.add_geometry(body, geom_name="HostBody", node_name="HostBody")
    for idx in range(4):
        tube = trimesh.creation.cylinder(radius=0.12, height=0.25, sections=10)
        tube.apply_translation([0.1 * idx, 0.0, 0.0])  # embedded inside core
        sc.add_geometry(tube, geom_name=f"PM3D_Cylinder3D_{idx}", node_name=f"PM3D_Cylinder3D_{idx}")
    cube = trimesh.creation.box(extents=(0.3, 0.3, 0.3))  # 12 faces, 24 verts
    cube.apply_translation([5.5, 0.0, 0.0])  # detached cube
    sc.add_geometry(cube, geom_name="Object_4", node_name="Object_4")
    glb = tmp_path / "embedded_vs_cube.glb"
    sc.export(glb, file_type="glb")

    iso, _ = analyze_specimen_isolation(glb)
    assert iso.isolation_applied is True
    assert iso.excluded_calibration_cubes == ["Object_4"]
    assert iso.excluded_floating_labels == []


def test_scientific_identity_mapping_never_upgrades_representative() -> None:
    assert map_scientific_identity_classification("REPRESENTATIVE", "VERIFIED_RELEVANT") == "REPRESENTATIVE"
    assert map_scientific_identity_classification("SAME_GENUS", "VERIFIED_RELEVANT") == "REPRESENTATIVE"
    assert map_scientific_identity_classification("EXACT_SPECIES", "VERIFIED_RELEVANT") == "EXACT"
    assert map_scientific_identity_classification("ANATOMY_MATCH", "VERIFIED_RELEVANT") == "RELATED"
    assert map_scientific_identity_classification("REPRESENTATIVE", "NEEDS_MANUAL_REVIEW") == "UNRESOLVED"


@pytest.mark.asyncio
async def test_isolated_batch002_acquisition_and_production_preservation(tmp_path: Path) -> None:
    prod_report = EXPORTS_DIR / "phase6_2_2_batch002_acquisition_report.json"
    before_prod = prod_report.read_bytes() if prod_report.exists() else None
    before_models_cnt = sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file())

    store = CurationStore(tmp_path / "b2.sqlite")
    try:
        # Build all 11 approved specs in isolated temp SQLite plus a preserved Phase 5 MUS-332 partial cranium
        for slot, ref_id, _src, mid, exp_cls, _lims, _note in APPROVED_BATCH_002_SPECS:
            ident = _ident(ref_id, f"ITEM_{ref_id}", "Felis catus" if ref_id == "MUS-332" else "Taxon sp.")
            store.upsert_identities([ident])
            cand = _cand(ref_id, mid, f"Model {slot} {ref_id}")
            store.save_discovery_batch(ref_id, ["sketchfab"], [cand], [])
            ver = _verif(ident, cand, mclass="EXACT_SPECIES" if exp_cls == "EXACT" else "REPRESENTATIVE", lic_cls="CC_BY")
            store.save_verification_batch(ref_id, [ver])

        # Record Phase 5 partial cat cranium preserved untouched
        p5_mid = "5f84fe6188f440e3ba82ada5bc0b7526"
        p5_cid = make_candidate_id("MUS-332", "sketchfab", p5_mid)
        store.save_curator_review(
            CuratorReviewRecord(
                candidate_id=p5_cid,
                reference_id="MUS-332",
                source_name="sketchfab",
                source_model_id=p5_mid,
                batch_id="phase5_pilot",
                manual_museum_approval="APPROVED",
                presentation_limitations=["PARTIAL_CROPPED_SCAN"],
                reviewer_notes="Phase 5 cropped cat cranium",
                reviewed_at="2026-12-26T00:00:00+00:00",
            )
        )
        store.save_technical_validation(
            TechnicalValidationResult(
                candidate_id=p5_cid,
                reference_id="MUS-332",
                staged_file_path=str(tmp_path / "p5_cat.glb"),
                technical_status="TECHNICAL_PASS",
                triangle_count=249970,
                validated_at="2026-12-26T00:00:00+00:00",
            )
        )

        sel, _meta, rej = revalidate_approved_selection(store)
        assert len(sel) == 11
        assert rej == []

        glb_payload = _glb_bytes()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "mock.cdn.local":
                return httpx.Response(200, content=glb_payload)
            if request.url.path == "/api/chat":
                content = json.dumps(
                    {
                        "visible_object": "Zoological specimen",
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
                        "confidence": 0.9,
                        "evidence": ["Clear 3D specimen"],
                        "reasons": ["Suitable volumetric model"],
                    }
                )
                return httpx.Response(200, json={"message": {"content": content}})
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        staging = tmp_path / "batch_002"
        exports = tmp_path / "exports"

        report = await run_phase6_2_2_batch002(
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            download_adapters={"sketchfab": _MockGLBAdapter()},
            http_transport=transport,
            ollama_transport=transport,
            skip_blender_in_test=True,
        )

        assert report["acquired_count"] == 11
        assert report["failed_or_rejected_count"] == 0
        assert all(a["manual_museum_approval"] == "PENDING_CURATOR_REVIEW" for a in report["assets"])
        assert report["mus332_cat_skull_comparison"]["phase5_existing_staged"]["staged_preserved_untouched"] is True
        assert report["mus355_dentition_pair_comparison"]["component_count"] == 2
        assert (exports / "phase6_2_2_batch002_contact_sheet.png").is_file()
        assert (exports / "phase6_2_2_batch002_license_attribution.csv").is_file()

        if before_prod is not None:
            assert prod_report.read_bytes() == before_prod
        assert sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file()) == before_models_cnt
    finally:
        store.close()
