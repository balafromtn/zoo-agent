"""Phase 6.2.4 regression tests: curator review preparation, individual sign-off & safeguards."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import synthesize_phase6_2_assessment
from src.curation.quality_models import MultimodalQualityLLMResult
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_2_2_acquisition import APPROVED_BATCH_002_SPECS
from src.curation.stage6_2_3_optimization import OPTIMIZATION_SPECS
from src.curation.stage6_2_4_curator_workflow import (
    apply_individual_curator_decision,
    prepare_phase6_2_4_review_packet,
)
from src.curation.stage6_models import CuratorReviewRecord
from src.curation.store import CurationStore
from src.curation.verification_models import (
    CandidateVerificationRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)
import trimesh


def _seed_isolated_review_env(tmp_path: Path) -> tuple[CurationStore, Path, Path, dict[str, Path]]:
    db_path = tmp_path / "curator_test.sqlite"
    reports_dir = tmp_path / "source_reports"
    exports_dir = tmp_path / "exports_out"
    staging_dir = tmp_path / "staging" / "batch_002"
    opt_dir = staging_dir / "optimized"
    reports_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    opt_dir.mkdir(parents=True, exist_ok=True)

    store = CurationStore(db_path=db_path)
    opt_results: list[dict] = []
    b2_assets: list[dict] = []
    created_glbs: dict[str, Path] = {}

    for slot, ref_id, src_name, mid, sci_tier, scope_lims, _note in APPROVED_BATCH_002_SPECS:
        sci_name = "Felis catus" if ref_id == "MUS-332" else "Taxon sp."
        ident = NormalizedSpecimenRecord(
            reference_id=ref_id,
            original_name=f"SPECIMEN_{ref_id}",
            original_category="ZOOLOGY",
            scientific_name=sci_name,
            accepted_scientific_name=sci_name,
            taxonomic_rank="SPECIES" if sci_tier == "EXACT" else "GENUS",
            identity_type="zoological_species",
            asset_class="whole_organism",
            resolution_status="RESOLVED",
        )
        cand = DiscoveredCandidate(
            candidate_id=make_candidate_id(ref_id, src_name, mid),
            reference_id=ref_id,
            source_name=src_name,
            source_model_id=mid,
            model_title=f"Title {ref_id} {mid[:6]}",
            model_description="Scientific specimen",
            creator="MuseumLab",
            model_url=f"https://sketchfab.com/3d-models/{mid}",
            license="CC Attribution",
            downloadable_status="downloadable",
            identity_type="zoological_species",
            asset_class="whole_organism",
            query_used=ref_id.lower(),
            discovery_timestamp="2026-12-27T00:00:00+00:00",
        )
        ver = CandidateVerificationRecord(
            candidate_id=cand.candidate_id,
            reference_id=ref_id,
            source_name=src_name,
            source_model_id=mid,
            model_title=cand.model_title,
            model_url=cand.model_url,
            downloadable_status="downloadable",
            metadata_screening=screen_candidate_metadata(ident, cand),
            metadata_verification=SemanticVerificationResult(executed=True, confidence=0.95),
            visual_verification=VisualVerificationResult(executed=True, is_actual_3d_preview=True, preview_available=True, confidence=0.95),
            organism_match="EXACT",
            anatomy_match="EXACT",
            scientific_match_class="EXACT_SPECIES" if sci_tier == "EXACT" else "REPRESENTATIVE",
            confidence=0.95,
            verification_status="VERIFIED_RELEVANT",
            license_classification="CC_BY",
            original_license="CC Attribution",
            verification_timestamp="2026-12-27T00:00:00+00:00",
            model_name="qwen3.5:4b",
        )
        store.upsert_identities([ident])
        store.save_discovery_batch(ref_id, [src_name], [cand], [])
        store.save_verification_batch(ref_id, [ver])

        orig_glb = staging_dir / f"{ref_id}_{mid[:12]}.glb"
        trimesh.creation.icosphere(subdivisions=2, radius=1.0).export(orig_glb, file_type="glb")
        created_glbs[f"orig_{mid}"] = orig_glb

        store.save_download_attempt(
            DownloadAttemptRecord(
                candidate_id=cand.candidate_id,
                reference_id=ref_id,
                source_name=src_name,
                source_model_id=mid,
                download_url=f"https://example.test/{mid}.glb",
                local_path=str(orig_glb),
                extracted_mesh_path=str(orig_glb),
                resolved_format="glb",
                declared_byte_size=orig_glb.stat().st_size,
                byte_size=orig_glb.stat().st_size,
                sha256=f"origsha_{mid[:10]}",
                download_status="DOWNLOADED",
                downloaded_at="2026-12-27T00:00:00+00:00",
            )
        )
        geom = inspect_geometry_quality(orig_glb, ident.original_name, None, "whole_organism", cand.model_title)
        iso, _ = analyze_specimen_isolation(orig_glb)
        tech = TechnicalValidationResult(
            candidate_id=cand.candidate_id,
            reference_id=ref_id,
            staged_file_path=str(orig_glb),
            inspected_mesh_path=str(orig_glb),
            file_integrity_ok=True,
            supported_format=True,
            gltf_glb_valid=True,
            trimesh_loaded=True,
            blender_loaded=True,
            mesh_count=1,
            vertex_count=200,
            triangle_count=320,
            bounding_box_dimensions=geom.obb_dimensions,
            technical_status="TECHNICAL_PASS",
            validated_at="2026-12-27T00:00:00+00:00",
        )
        store.save_technical_validation(tech)
        store.save_curator_review(
            CuratorReviewRecord(
                candidate_id=cand.candidate_id,
                reference_id=ref_id,
                source_name=src_name,
                source_model_id=mid,
                batch_id="batch_002",
                manual_museum_approval="PENDING_CURATOR_REVIEW",
                presentation_limitations=list(scope_lims),
                reviewer_notes="Seeded pending test review",
                reviewed_at="2026-12-27T00:00:00+00:00",
            )
        )
        cal = synthesize_phase6_2_assessment(
            ident, cand, ver, tech, geom, iso,
            analyze_render_visibility({}), analyze_render_visibility({}),
            MultimodalQualityLLMResult(executed=False, summary="Seeded"),
            [], manual_approval="PENDING_CURATOR_REVIEW",
        ).model_copy(update={"batch_id": "batch_002"})
        store.save_phase6_2_assessment(cal, assessment_version="phase6_2_2_v1")

        b2_assets.append({
            "slot": slot,
            "reference_id": ref_id,
            "candidate_id": cand.candidate_id,
            "source_model_id": mid,
            "scientific_identity_classification": sci_tier,
            "final_suitability": "MUSEUM_READY_CANDIDATE",
        })

        if mid in OPTIMIZATION_SPECS:
            spec = OPTIMIZATION_SPECS[mid]
            deriv_path = ""
            deriv_sha = ""
            if not spec.get("inspect_only"):
                dp = opt_dir / f"{ref_id}_{mid[:12]}" / spec["output_filename"]
                dp.parent.mkdir(parents=True, exist_ok=True)
                trimesh.creation.icosphere(subdivisions=2, radius=1.0).export(dp, file_type="glb")
                deriv_path = str(dp)
                deriv_sha = f"derivsha_{mid[:10]}"
                created_glbs[f"deriv_{mid}"] = dp
            opt_results.append({
                "reference_id": ref_id,
                "source_model_id": mid,
                "orig_triangles": 320,
                "opt_triangles": 200 if spec.get("decimate_ratio") else 320,
                "orig_mb": 1.0,
                "opt_mb": 0.5,
                "derivative_glb": deriv_path,
                "derivative_sha256": deriv_sha,
                "opt_visual_quality": "POOR" if mid == "6e0f585601094dc3b08c06e636b0be05" else "GOOD",
                "opt_studio_rating": "GOOD",
                "opt_original_viewer_rating": "GOOD",
                "opt_geometry_quality": "INCOMPLETE" if mid == "6e0f585601094dc3b08c06e636b0be05" else "GENUINE_3D",
                "opt_label_readiness": "ANNOTATION_READY",
                "updated_suitability": "REJECT" if mid == "6e0f585601094dc3b08c06e636b0be05" else "MUSEUM_READY_CANDIDATE",
            })

    # Add Phase 5 MUS-332 cropped cranium preserved untouched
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

    (reports_dir / "phase6_2_3_optimization_report.json").write_text(
        json.dumps({"optimization_results": opt_results}, indent=2), encoding="utf-8"
    )
    (reports_dir / "phase6_2_2_batch002_quality_assessment.json").write_text(
        json.dumps({"assets": b2_assets}, indent=2), encoding="utf-8"
    )
    return store, reports_dir, exports_dir, created_glbs


def test_prepare_phase6_2_4_review_packet_is_read_only_and_separates_buckets(tmp_path: Path) -> None:
    """Preparing review table leaves DB unchanged, distinguishes original vs derivative, and resolves MUS-099."""
    store, reports_dir, exports_dir, _ = _seed_isolated_review_env(tmp_path)
    prod_before = sorted(p.name for p in EXPORTS_DIR.glob("phase6_2_4_*"))

    reviews_before = [(r.candidate_id, r.manual_museum_approval, r.reviewed_at) for r in store.all_curator_reviews()]
    packet = prepare_phase6_2_4_review_packet(
        store=store,
        exports_dir=exports_dir,
        source_reports_dir=reports_dir,
    )
    reviews_after = [(r.candidate_id, r.manual_museum_approval, r.reviewed_at) for r in store.all_curator_reviews()]

    assert reviews_before == reviews_after
    assert packet["database_mutated"] is False
    assert packet["production_promotions_performed"] == 0
    assert packet["auto_approvals_performed"] == 0
    assert packet["total_batch002_assets"] == 11
    assert packet["proposed_acceptance_count"] == 8
    assert packet["continue_holding_count"] == 3
    assert packet["exact_species_count"] == 1
    assert packet["representative_count"] == 10

    items_by_mid = {x["source_model_id"]: x for x in packet["review_items"]}
    # Every item stays PENDING_CURATOR_REVIEW and requires individual confirmation
    assert all(x["curator_approval_status"] == "PENDING_CURATOR_REVIEW" for x in packet["review_items"])
    assert all(x["explicit_confirmation_required"] is True for x in packet["review_items"])

    # Original vs derivative clearly separated; rejected Mus musculus keeps original as proposed path while preserving derivative file on disk
    mouse = items_by_mid["6e0f585601094dc3b08c06e636b0be05"]
    assert mouse["review_bucket"] == "CONTINUE_HOLDING"
    assert mouse["proposed_asset_kind"] == "ORIGINAL_STAGED"
    assert mouse["proposed_museum_asset_path"] == mouse["original_asset_path"]
    assert mouse["derivative_asset_path"] != ""
    assert Path(mouse["derivative_asset_path"]).is_file()

    # MUS-099 & MUS-056 held explicitly; MUS-332 full skull prefers over Phase 5 cropped
    assert items_by_mid["bbb26ba78ae64d4484889c53064c048b"]["review_bucket"] == "CONTINUE_HOLDING"
    assert items_by_mid["65e277187dac464d98654387955cde4a"]["review_bucket"] == "CONTINUE_HOLDING"
    cat = items_by_mid["42f9f5f91f1844688bf717a59586da40"]
    assert cat["scientific_identity_classification"] == "EXACT"
    assert "5f84fe6188f440e3ba82ada5bc0b7526" in cat["supersedes_phase5_asset"]

    # Required exports exist in isolated exports_dir only
    assert (exports_dir / "phase6_2_4_curator_decisions.json").is_file()
    assert (exports_dir / "phase6_2_4_curator_review_table.csv").is_file()
    assert (exports_dir / "phase6_2_4_review.md").is_file()
    with (exports_dir / "phase6_2_4_curator_review_table.csv").open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 11
    assert sorted(p.name for p in EXPORTS_DIR.glob("phase6_2_4_*")) == prod_before
    store.close()


def test_individual_curator_decision_requires_explicit_confirmation_and_preserves_assets(tmp_path: Path) -> None:
    """Single-asset sign-off enforces --confirm, blocks unsafe torn approval, preserves Phase 5 & derivatives."""
    store, _, exports_dir, created_glbs = _seed_isolated_review_env(tmp_path)
    prod_cnt_before = sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    log_path = exports_dir / "decision_log.jsonl"

    # 1. Fails without explicit confirm_individual_asset=True
    with pytest.raises(ValueError, match="Explicit per-asset confirmation"):
        apply_individual_curator_decision(
            store=store,
            reference_id="MUS-067",
            source_model_id="c657df47633f408e98268ae66419788e",
            decision="APPROVED",
            asset_variant="OPTIMIZED_DERIVATIVE",
            curator_name="Dr. Curator",
            reviewer_notes="Looks good",
            confirm_individual_asset=False,
            audit_log_path=log_path,
        )

    # 2. Blocks approving the torn 0.25 Mus musculus decimated derivative
    with pytest.raises(ValueError, match="DECIMATION_QUALITY_HOLD"):
        apply_individual_curator_decision(
            store=store,
            reference_id="MUS-355",
            source_model_id="6e0f585601094dc3b08c06e636b0be05",
            decision="APPROVED",
            asset_variant="OPTIMIZED_DERIVATIVE",
            curator_name="Dr. Curator",
            reviewer_notes="Approve torn derivative",
            confirm_individual_asset=True,
            audit_log_path=log_path,
        )

    # 3. Reject ONLY Mus musculus derivative while retaining original in PENDING_CURATOR_REVIEW and both GLBs intact
    res_mouse = apply_individual_curator_decision(
        store=store,
        reference_id="MUS-355",
        source_model_id="6e0f585601094dc3b08c06e636b0be05",
        decision="PENDING_CURATOR_REVIEW",
        asset_variant="REJECT_DERIVATIVE_RETAIN_ORIGINAL",
        curator_name="Dr. Curator",
        reviewer_notes="Reject torn 0.25 derivative; preserve 3.036M original for review.",
        confirm_individual_asset=True,
        audit_log_path=log_path,
    )
    assert res_mouse["new_status"] == "PENDING_CURATOR_REVIEW"
    assert "DECIMATED_DERIVATIVE_REJECTED_ORIGINAL_RETAINED" in res_mouse["presentation_limitations"]
    assert created_glbs["orig_6e0f585601094dc3b08c06e636b0be05"].is_file()
    assert created_glbs["deriv_6e0f585601094dc3b08c06e636b0be05"].is_file()

    # 4. Individual approval of MUS-332 full skull preserves Phase 5 cropped cranium untouched
    res_cat = apply_individual_curator_decision(
        store=store,
        reference_id="MUS-332",
        source_model_id="42f9f5f91f1844688bf717a59586da40",
        decision="APPROVED",
        asset_variant="OPTIMIZED_DERIVATIVE",
        curator_name="Dr. Curator",
        reviewer_notes="Approve full cat skull derivative as primary specimen.",
        confirm_individual_asset=True,
        audit_log_path=log_path,
    )
    assert res_cat["new_status"] == "APPROVED"
    assert "PRIMARY_PREFERRED_CAT_SKULL_SUPERSEDES_PHASE5_5f84fe61" in res_cat["presentation_limitations"]

    p5_cat = store.get_curator_review(make_candidate_id("MUS-332", "sketchfab", "5f84fe6188f440e3ba82ada5bc0b7526"))
    assert p5_cat is not None and p5_cat.manual_museum_approval == "APPROVED"
    assert "PARTIAL_CROPPED_SCAN" in p5_cat.presentation_limitations

    # All other Batch 002 items remained untouched PENDING_CURATOR_REVIEW & 0 production files changed
    pending_others = [
        r for r in store.all_curator_reviews()
        if r.batch_id == "batch_002" and r.source_model_id != "42f9f5f91f1844688bf717a59586da40"
    ]
    assert all(r.manual_museum_approval == "PENDING_CURATOR_REVIEW" for r in pending_others)
    assert sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file()) == prod_cnt_before
    store.close()
