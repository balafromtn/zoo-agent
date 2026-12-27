"""Phase 6.2.3 regression tests: non-destructive optimization, seam protection & provenance isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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
from src.curation.downloaders.manager import file_sha256
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_2_2_acquisition import APPROVED_BATCH_002_SPECS
from src.curation.stage6_2_3_optimization import (
    OPTIMIZATION_SPECS,
    run_phase6_2_3_optimization,
)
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


def _cand(ref: str, mid: str, title: str, creator: str = "MuseumLab", lic: str = "CC Attribution") -> DiscoveredCandidate:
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
    )


def _verif(ident: NormalizedSpecimenRecord, cand: DiscoveredCandidate, mclass: str = "REPRESENTATIVE") -> CandidateVerificationRecord:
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
        original_license=cand.license,
        verification_timestamp="2026-12-27T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


def _write_specimen_glb(
    path: Path,
    with_calibration_cube: bool = False,
    open_shell: bool = False,
    ripped_seams: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = trimesh.creation.icosphere(subdivisions=3, radius=1.2)
    body.apply_scale([1.4, 0.9, 0.8])
    if ripped_seams:
        keep_mask = np.ones(len(body.faces), dtype=bool)
        keep_mask[::3] = False
        body.update_faces(keep_mask)
        body.remove_unreferenced_vertices()
    elif open_shell:
        keep_mask = np.ones(len(body.faces), dtype=bool)
        keep_mask[:25] = False
        body.update_faces(keep_mask)
        body.remove_unreferenced_vertices()
    if with_calibration_cube:
        cube = trimesh.creation.box(extents=[0.12, 0.12, 0.12])
        cube.apply_translation([5.5, 5.5, 0.0])
        scene = trimesh.Scene({"Specimen_Body": body, "Object_4": cube})
    else:
        scene = trimesh.Scene({"Specimen_Body": body})
    path.write_bytes(scene.export(file_type="glb"))
    return path


def _seed_batch002_store(tmp_path: Path) -> tuple[CurationStore, Path, Path, dict[str, str]]:
    db_path = tmp_path / "test_opt.sqlite"
    staging_dir = tmp_path / "staging" / "phase6" / "batch_002"
    exports_dir = tmp_path / "exports"
    store = CurationStore(db_path=db_path)

    pre_hashes: dict[str, str] = {}
    for _, ref_id, src_name, mid, sci_type, _, title in APPROVED_BATCH_002_SPECS:
        ident = _ident(ref_id, title.upper(), "Testus specimenis")
        cand = _cand(ref_id, mid, title, creator="MuseumLab")
        verif = _verif(ident, cand, mclass="EXACT_SPECIES" if sci_type == "EXACT" else "REPRESENTATIVE")
        store.upsert_identities([ident])
        store.save_discovery_batch(ref_id, ["sketchfab"], [cand], [])
        store.save_verification_batch(ref_id, [verif])

        src_glb = staging_dir / f"{ref_id}_{mid[:12]}.glb"
        with_cube = mid in {"c657df47633f408e98268ae66419788e", "9ffa796b4f5d46a7b8b180bc9c47d9bb"}
        open_shell = mid == "65e277187dac464d98654387955cde4a"
        _write_specimen_glb(src_glb, with_calibration_cube=with_cube, open_shell=open_shell)
        sha = file_sha256(src_glb)
        pre_hashes[mid] = sha

        store.save_download_attempt(
            DownloadAttemptRecord(
                candidate_id=cand.candidate_id,
                reference_id=ref_id,
                source_name="sketchfab",
                source_model_id=mid,
                download_url=f"https://example.test/{mid}.glb",
                local_path=str(src_glb),
                extracted_mesh_path=str(src_glb),
                resolved_format="glb",
                declared_byte_size=src_glb.stat().st_size,
                byte_size=src_glb.stat().st_size,
                sha256=sha,
                download_status="DOWNLOADED",
                downloaded_at="2026-12-27T00:00:00+00:00",
            )
        )
        geom = inspect_geometry_quality(src_glb, ident.original_name, ident.anatomical_target, ident.asset_class, title)
        iso, _ = analyze_specimen_isolation(src_glb)
        src_sc = trimesh.load(str(src_glb), force="scene", process=False)
        src_verts = sum(len(g.vertices) for g in src_sc.geometry.values() if isinstance(g, trimesh.Trimesh))
        src_tris = sum(len(g.faces) for g in src_sc.geometry.values() if isinstance(g, trimesh.Trimesh))
        tech = TechnicalValidationResult(
            candidate_id=cand.candidate_id,
            reference_id=ref_id,
            staged_file_path=str(src_glb),
            inspected_mesh_path=str(src_glb),
            file_integrity_ok=True,
            supported_format=True,
            gltf_glb_valid=True,
            trimesh_loaded=True,
            blender_loaded=True,
            mesh_count=2 if with_cube else 1,
            vertex_count=src_verts,
            triangle_count=src_tris,
            bounding_box_dimensions=geom.obb_dimensions,
            material_count=1,
            texture_count=0,
            technical_status="TECHNICAL_PASS",
            validated_at="2026-12-27T00:00:00+00:00",
        )
        store.save_technical_validation(tech)
        cal = synthesize_phase6_2_assessment(
            ident=ident,
            cand=cand,
            verif=verif,
            tech=tech,
            geom=geom,
            iso=iso,
            studio_vis=analyze_render_visibility({}),
            orig_vis=analyze_render_visibility({}),
            llm=MultimodalQualityLLMResult(executed=False, summary="Test seeded"),
            label_cues=[],
            manual_approval="PENDING_CURATOR_REVIEW",
        ).model_copy(update={"batch_id": "batch_002"})
        store.save_phase6_2_assessment(cal, assessment_version="phase6_2_2_v1")

    return store, staging_dir, exports_dir, pre_hashes


@pytest.mark.asyncio
async def test_phase6_2_3_non_destructive_source_preservation_and_exports(tmp_path: Path):
    """Running Phase 6.2.3 leaves all original GLBs untouched, isolates exports, and never auto-approves."""
    store, staging_dir, exports_dir, pre_hashes = _seed_batch002_store(tmp_path)
    prod_files_before = sorted(p.name for p in EXPORTS_DIR.glob("phase6_2_3_*"))

    report = await run_phase6_2_3_optimization(
        store=store,
        staging_dir=staging_dir,
        exports_dir=exports_dir,
        skip_blender_in_test=True,
    )

    assert report["targets_processed"] == len(OPTIMIZATION_SPECS)
    assert report["original_sources_untouched"] is True

    # Verify every original GLB is bit-for-bit identical
    for mid, sha_before in pre_hashes.items():
        matches = list(staging_dir.glob(f"*_{mid[:12]}.glb"))
        assert len(matches) == 1
        assert file_sha256(matches[0]) == sha_before

    # Verify outputs live in isolated exports_dir and staging/optimized
    for fname in (
        "phase6_2_3_optimization_report.json",
        "phase6_2_3_geometry_preservation.csv",
        "phase6_2_3_decimation_comparison.csv",
        "phase6_2_3_decimation_comparison.json",
        "phase6_2_3_failed_optimizations.csv",
        "phase6_2_3_updated_quality_assessment.csv",
        "phase6_2_3_updated_quality_assessment.json",
        "phase6_2_3_optimization_contact_sheet.png",
        "phase6_2_3_review.md",
    ):
        assert (exports_dir / fname).is_file()

    all11_payload = json.loads((exports_dir / "phase6_2_3_updated_quality_assessment.json").read_text(encoding="utf-8"))
    all11 = all11_payload["all11"]
    assert len(all11) == 11
    assert all(r["manual_museum_approval"] == "PENDING_CURATOR_REVIEW" for r in all11)
    assert sorted(p.name for p in EXPORTS_DIR.glob("phase6_2_3_*")) == prod_files_before
    store.close()


@pytest.mark.asyncio
async def test_phase6_2_3_calibration_cube_removal_and_decimation_seam_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Cube removal cleans Object_4, inspect-only avoids mesh mutation, and broken seams trigger quality hold."""
    store, staging_dir, exports_dir, _ = _seed_batch002_store(tmp_path)

    def _fake_blender_opt(src_glb: Path, out_glb: Path | None, cfg: dict, renders_dir: Path, **_kwargs) -> dict:
        mid = next(k for k, v in OPTIMIZATION_SPECS.items() if v["slot"] == cfg["slot"])
        if cfg.get("inspect_only"):
            return {
                "success": True,
                "blender_version": "test-mock",
                "derivative_glb": None,
                "removed_objects": [],
                "decimation": {},
                "views_rendered": {},
                "macro_closeups": {},
            }
        assert out_glb is not None
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        if "Object_4" in (cfg.get("remove_objects") or []):
            _write_specimen_glb(out_glb, with_calibration_cube=False, open_shell=False)
            return {
                "success": True,
                "blender_version": "test-mock",
                "derivative_glb": str(out_glb),
                "removed_objects": ["Object_4"],
                "decimation": {},
                "views_rendered": {},
                "macro_closeups": {},
            }
        if mid == "6e0f585601094dc3b08c06e636b0be05":
            # Simulate open seam ripping (>0.08 open_boundary_edge_ratio jump) on Mus musculus test decimation
            _write_specimen_glb(out_glb, with_calibration_cube=False, ripped_seams=True)
            return {
                "success": True,
                "blender_version": "test-mock",
                "derivative_glb": str(out_glb),
                "removed_objects": [],
                "decimation": {
                    "ratio_requested": 0.25,
                    "color_attributes_before": ["Color"],
                    "color_attributes_after": ["Color"],
                    "color_buckets_before": 10,
                    "color_buckets_after": 10,
                    "color_attributes_preserved": True,
                },
                "views_rendered": {},
                "macro_closeups": {},
            }
        _write_specimen_glb(out_glb, with_calibration_cube=False, open_shell=False)
        return {
            "success": True,
            "blender_version": "test-mock",
            "derivative_glb": str(out_glb),
            "removed_objects": [],
            "decimation": (
                {
                    "ratio_requested": 0.35,
                    "weld_before_decimate": True,
                    "color_attributes_before": ["Color"],
                    "color_attributes_after": ["Color"],
                    "color_buckets_before": 12,
                    "color_buckets_after": 12,
                    "color_attributes_preserved": True,
                }
                if cfg.get("decimate_ratio")
                else {}
            ),
            "views_rendered": {},
            "macro_closeups": {},
        }

    monkeypatch.setattr("src.curation.stage6_2_3_optimization.run_blender_optimization", _fake_blender_opt)

    report = await run_phase6_2_3_optimization(
        store=store,
        staging_dir=staging_dir,
        exports_dir=exports_dir,
        skip_blender_in_test=False,
    )

    rows_by_mid = {r["source_model_id"]: r for r in report["optimization_results"]}
    # Calibration cubes removed cleanly on Paper Wasp & Flathead Mullet
    assert rows_by_mid["c657df47633f408e98268ae66419788e"]["calibration_cube_removed"] is True
    assert rows_by_mid["9ffa796b4f5d46a7b8b180bc9c47d9bb"]["calibration_cube_removed"] is True

    # Inspect-only Rhinoceros Beetle never generated a mutated derivative GLB
    beetle = rows_by_mid["65e277187dac464d98654387955cde4a"]
    assert beetle["inspect_only"] is True
    assert beetle["derivative_glb"] == ""
    assert beetle["proposed_curator_disposition"] == "PROPOSE_MANUAL_CURATOR_INSPECTION_MICRO_CT_BOUNDARIES"

    # Mouse Dentition seam-ripped test triggers quality hold rather than silently accepting
    mouse = rows_by_mid["6e0f585601094dc3b08c06e636b0be05"]
    assert mouse["proposed_curator_disposition"] == "PROPOSE_WITHHOLD_DECIMATION_USE_ORIGINAL_OR_CURATOR_REVIEW"
    assert any(f["source_model_id"] == "6e0f585601094dc3b08c06e636b0be05" and f["status"] == "DECIMATION_QUALITY_HOLD" for f in report["failed_optimizations"])
    assert MODELS_3D_DIR.is_dir()
    store.close()
