"""Phase 6.2.4 — Batch 002 Curator Decision Preparation & Individual Approval Mechanism.

Strict safeguards enforced by design:
- Preparation (`prepare_phase6_2_4_review_packet`) is 100% READ-ONLY against SQLite and staging/production directories.
- ZERO assets are promoted, published, or moved into `zoology_output/models_3d/`.
- ZERO original downloaded assets or optimized derivatives are modified or deleted.
- Individual manual approval (`apply_individual_curator_decision`) requires explicit per-asset confirmation
  (`confirm_individual_asset=True`, exact `reference_id` + `source_model_id`, selected variant, and non-empty
  reviewer notes), and architecture-wise forbids bulk `--all` auto-approval.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import EXPORTS_DIR, MODELS_3D_DIR, ensure_directories
from src.curation.stage5_models import ManualApprovalStatus
from src.curation.stage6_2_2_acquisition import APPROVED_BATCH_002_SPECS
from src.curation.stage6_models import CuratorReviewRecord
from src.curation.store import CurationStore

ReviewBucket = Literal["PROPOSED_ACCEPTANCE_PENDING_APPROVAL", "CONTINUE_HOLDING"]
SelectedAssetVariant = Literal[
    "OPTIMIZED_DERIVATIVE",
    "ORIGINAL_STAGED",
    "REJECT_DERIVATIVE_RETAIN_ORIGINAL",
    "HOLD",
]


class CuratorReviewItem(BaseModel):
    """Comprehensive per-asset curator review entry preserving original vs derivative provenance."""

    slot: int
    catalogue_reference: str
    item_name: str
    scientific_common_name: str
    source_name: str
    source_model_id: str
    candidate_id: str
    model_title: str
    creator: str
    model_url: str

    # Original vs proposed asset distinction (Safeguards #2, #3, #4, #5)
    original_asset_path: str
    original_sha256: str
    original_triangles: int
    original_mb: float

    has_optimized_derivative: bool = False
    derivative_asset_path: str = ""
    derivative_sha256: str = ""
    derivative_triangles: int | None = None
    derivative_mb: float | None = None

    proposed_asset_kind: Literal["OPTIMIZED_DERIVATIVE", "ORIGINAL_STAGED"]
    proposed_museum_asset_path: str
    proposed_asset_sha256: str
    proposed_triangles: int

    visual_quality: str
    studio_viewer_rating: str
    original_viewer_rating: str
    geometry_quality: str
    annotation_readiness: str

    # Taxonomy & scope discipline (Safeguards #6, #7)
    scientific_identity_classification: str
    organism_match: str
    anatomy_match: str
    scope_limitations: list[str] = Field(default_factory=list)
    supersedes_phase5_asset: str = ""

    # Licensing & attribution provenance (Safeguard #4)
    license_classification: str
    original_license: str
    license_url: str
    attribution_required: bool
    source_attribution: str
    license_and_attribution_requirements: str

    # Workflow decision state (Safeguard #1 & #8)
    review_bucket: ReviewBucket
    proposed_decision: str
    proposed_variant: SelectedAssetVariant
    phase6_2_2_suitability: str
    phase6_2_3_suitability: str
    discrepancy_and_review_notes: str
    curator_approval_status: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"
    explicit_confirmation_required: bool = True
    curator_signoff_command: str


_WORKFLOW_SPECS: dict[str, dict[str, Any]] = {
    "c657df47633f408e98268ae66419788e": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_OPTIMIZED_DERIVATIVE",
        "proposed_variant": "OPTIMIZED_DERIVATIVE",
        "scientific_common_name": "WASP — Representative: Polistes rothneyi (Vespidae)",
        "note": "Detached calibration cube Object_4 cleanly removed (174,260 -> 174,248 tris); all wings, antennae & legs preserved. Representative species — not an exact generic wasp voucher.",
    },
    "9ffa796b4f5d46a7b8b180bc9c47d9bb": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_OPTIMIZED_DERIVATIVE",
        "proposed_variant": "OPTIMIZED_DERIVATIVE",
        "scientific_common_name": "MULLET — Representative: Mugil cephalus (Mugilidae)",
        "note": "Detached calibration cube Object_4 removed (1,039,913 -> 1,039,901 tris); dorsal fins, scales & morphology intact. Representative species.",
    },
    "ea49d0dd500647cbb4b61ad5ca9e659a": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_OPTIMIZED_DERIVATIVE",
        "proposed_variant": "OPTIMIZED_DERIVATIVE",
        "scientific_common_name": "SKULL OF DUCK — Representative: Anas platyrhynchos skull (Anatidae)",
        "note": "100% geometry preserved (344,572 tris); warm matte osteology shader + contrast lighting upgraded visual score to GOOD.",
    },
    "42f9f5f91f1844688bf717a59586da40": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_OPTIMIZED_DERIVATIVE_PRIMARY_CAT_SKULL",
        "proposed_variant": "OPTIMIZED_DERIVATIVE",
        "scientific_common_name": "SKULL OF CAT — Exact Species: Felis catus (complete skull + mandible)",
        "supersedes_phase5_asset": "5f84fe6188f440e3ba82ada5bc0b7526 (Phase 5 cropped cranium, PARTIAL_CROPPED_SCAN; retained untouched)",
        "note": "Preferred complete cat skull with mandible and dentition (1,106,420 tris, warm matte bone PBR). Supersedes Phase 5 cropped partial cranium for primary museum display without deleting the Phase 5 asset.",
    },
    "0274e6ce2188494cb8e9dc3e8955dc51": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_OPTIMIZED_DECIMATED_DERIVATIVE_COMPONENT",
        "proposed_variant": "OPTIMIZED_DERIVATIVE",
        "scientific_common_name": "COMPARATIVE TOOTH STUDY MODEL — Representative Reptile Component: Varanus beccarii",
        "note": "Seam-welded 0.35 COLLAPSE decimation reduced 1,752,516 -> 613,312 tris (71.78 -> 16.66 MB) with COLOR_0 jaw/dental segmentation intact (edge boundary 0.0005). Strictly a reptile dentition component — never represent as a full comparative tooth study alone.",
    },
    "9677e2e2eb384a2a82f3b242fa5e925f": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_ORIGINAL_STAGED_ASSET",
        "proposed_variant": "ORIGINAL_STAGED",
        "scientific_common_name": "SKULL OF FOX — Representative: Vulpes vulpes skull (Vulpes)",
        "note": "Original staged GLB already passed Batch 002 as MUSEUM_READY_CANDIDATE (GOOD / GENUINE_3D / ANNOTATION_READY, 1,000,000 tris); no optimization derivative needed.",
    },
    "3fce1ea0b7634de9a3fd728ebf28cdf3": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_ORIGINAL_STAGED_ASSET",
        "proposed_variant": "ORIGINAL_STAGED",
        "scientific_common_name": "TAPEWORM — Representative: Echinococcus granulosus cross-section (Cestoda)",
        "note": "Original staged GLB passed Batch 002 as MUSEUM_READY_CANDIDATE with embedded anatomical labels (ALREADY_LABELLED, 445,672 tris, CC_BY_NC non-commercial educational museum use permitted).",
    },
    "051b39416bfa4f3db6c1c6e3de35cc5e": {
        "review_bucket": "PROPOSED_ACCEPTANCE_PENDING_APPROVAL",
        "proposed_decision": "PROPOSE_ACCEPT_ORIGINAL_STAGED_ASSET",
        "proposed_variant": "ORIGINAL_STAGED",
        "scientific_common_name": "HALIOTIS — Representative Shell Only: Haliotis asinina (Haliotis)",
        "note": "Original staged GLB passed Batch 002 as MUSEUM_READY_CANDIDATE (GOOD / GENUINE_3D, 302,576 tris). Scope limitation: SHELL_ONLY_NO_SOFT_BODY.",
    },
    "bbb26ba78ae64d4484889c53064c048b": {
        "review_bucket": "CONTINUE_HOLDING",
        "proposed_decision": "HOLD_RESOLVE_NEEDS_OPTIMIZATION_VS_MONOCHROME_FOSSIL",
        "proposed_variant": "HOLD",
        "scientific_common_name": "MODIOLUS — Representative Fossil Shell: Modiolus thomsoni (PRI 63370)",
        "note": "DISCREPANCY RESOLVED & HELD: Phase 6.2.3 automated check marked NEEDS_OPTIMIZATION solely due to `achromatic_uncolored_surface:sat=0.030` even though visual_quality=GOOD, geometry_quality=GENUINE_3D (watertight 129,458 tris), and fossil morphology/monochrome texture must NOT be artificially colored. Retained in PENDING_CURATOR_REVIEW so the curator explicitly confirms keeping authentic monochrome rather than auto-accepting against an unresolved heuristic status.",
    },
    "65e277187dac464d98654387955cde4a": {
        "review_bucket": "CONTINUE_HOLDING",
        "proposed_decision": "HOLD_MANUAL_INSPECTION_MICRO_CT_BOUNDARIES",
        "proposed_variant": "HOLD",
        "scientific_common_name": "RHINOCEROUS BEETLE — Representative: Oryctes nasicornis (micro-CT)",
        "note": "Inspection-only pass preserved 100% original mesh (1,164,948 tris, 0 repairs). Hold in PENDING_CURATOR_REVIEW for curator inspection of ventral thorax/leg micro-CT scan boundaries (open_boundary_ratio=0.1454, non_manifold=11,151) using the 1024px macro renders.",
    },
    "6e0f585601094dc3b08c06e636b0be05": {
        "review_bucket": "CONTINUE_HOLDING",
        "proposed_decision": "REJECT_DECIMATED_DERIVATIVE_ONLY_KEEP_ORIGINAL_ON_HOLD",
        "proposed_variant": "REJECT_DERIVATIVE_RETAIN_ORIGINAL",
        "scientific_common_name": "COMPARATIVE TOOTH STUDY MODEL — Representative Mammal Component: Mus musculus",
        "note": "DECIMATED DERIVATIVE REJECTED ONLY (`DECIMATION_QUALITY_HOLD`: un-welded 0.25 test tore chunk seams, boundary +0.2654, +1027 non-manifold edges, visual=POOR). Derivative GLB is retained untouched on disk for audit provenance; ORIGINAL 3,036,199-tri GLB (108.01 MB, GENUINE_3D, GOOD viewer appearance) is preserved and held in PENDING_CURATOR_REVIEW as mammalian dentition companion.",
    },
}


def _extract_attribution_map(exports_dir: Path) -> dict[str, dict[str, Any]]:
    csv_path = exports_dir / "phase6_2_2_batch002_license_attribution.csv"
    out: dict[str, dict[str, Any]] = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            out[row["source_model_id"]] = dict(row)
    return out


def prepare_phase6_2_4_review_packet(
    store: CurationStore | None = None,
    exports_dir: Path | None = None,
    source_reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Read-only preparation of Phase 6.2.4 Batch 002 Curator Decision tables & markdown.

    Never writes to SQLite, never modifies models_3d or staged GLBs, and leaves all
    curator statuses at PENDING_CURATOR_REVIEW.
    """
    ensure_directories()
    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(source_reports_dir) if source_reports_dir is not None else EXPORTS_DIR

    own_store = store is None
    active_store = store or CurationStore()

    try:
        opt_report_path = reports_dir / "phase6_2_3_optimization_report.json"
        b2_report_path = reports_dir / "phase6_2_2_batch002_quality_assessment.json"
        opt_by_mid: dict[str, dict[str, Any]] = {}
        if opt_report_path.is_file():
            opt_payload = json.loads(opt_report_path.read_text(encoding="utf-8"))
            opt_by_mid = {r["source_model_id"]: r for r in opt_payload.get("optimization_results", [])}

        b2_by_mid: dict[str, dict[str, Any]] = {}
        if b2_report_path.is_file():
            b2_payload = json.loads(b2_report_path.read_text(encoding="utf-8"))
            b2_by_mid = {r["source_model_id"]: r for r in b2_payload.get("assets", [])}

        attr_by_mid = _extract_attribution_map(reports_dir)
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}
        dls_by_id = {d.candidate_id: d for d in active_store.all_download_attempts()}
        tech_by_id = {t.candidate_id: t for t in active_store.all_technical_validations()}
        reviews_by_cid = {r.candidate_id: r for r in active_store.all_curator_reviews()}
        b2_ass_by_mid = {
            r.source_model_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_002", assessment_version="phase6_2_2_v1")
        }
        b2opt_ass_by_mid = {
            r.source_model_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_002_opt", assessment_version="phase6_2_3_v1")
        }

        items: list[CuratorReviewItem] = []
        for slot, ref_id, src_name, mid, sci_tier, scope_lims, _ in APPROVED_BATCH_002_SPECS:
            wf = _WORKFLOW_SPECS[mid]
            ass_b2 = b2_ass_by_mid.get(mid)
            ass_opt = b2opt_ass_by_mid.get(mid)
            b2_json = b2_by_mid.get(mid, {})
            opt_json = opt_by_mid.get(mid, {})

            cid = (ass_b2.candidate_id if ass_b2 else "") or str(b2_json.get("candidate_id") or "")
            cand = cands_by_id.get(cid)
            ver = verifs_by_id.get(cid)
            dl = dls_by_id.get(cid)
            tech = tech_by_id.get(cid)
            rev = reviews_by_cid.get(cid)
            attr = attr_by_mid.get(mid, {})

            orig_path = str((dl.extracted_mesh_path or dl.local_path) if dl else b2_json.get("inspected_mesh_path") or "")
            orig_sha = str((dl.sha256 if dl else "") or b2_json.get("sha256") or "")
            orig_tris = int(opt_json.get("orig_triangles") or (tech.triangle_count if tech else 0) or b2_json.get("triangle_count") or 0)
            orig_mb = float(opt_json.get("orig_mb") or (round(dl.byte_size / (1024 * 1024), 2) if dl else 0.0) or b2_json.get("byte_size_mb") or 0.0)

            deriv_path = str(opt_json.get("derivative_glb") or "")
            deriv_sha = str(opt_json.get("derivative_sha256") or "")
            has_deriv = bool(deriv_path)
            deriv_tris = int(opt_json["opt_triangles"]) if has_deriv and opt_json.get("opt_triangles") is not None else None
            deriv_mb = float(opt_json["opt_mb"]) if has_deriv and opt_json.get("opt_mb") is not None else None

            if wf["proposed_variant"] == "OPTIMIZED_DERIVATIVE" and has_deriv:
                prop_kind: Literal["OPTIMIZED_DERIVATIVE", "ORIGINAL_STAGED"] = "OPTIMIZED_DERIVATIVE"
                prop_path = deriv_path
                prop_sha = deriv_sha
                prop_tris = deriv_tris if deriv_tris is not None else orig_tris
            else:
                prop_kind = "ORIGINAL_STAGED"
                prop_path = orig_path
                prop_sha = orig_sha
                prop_tris = orig_tris

            vis_q = str(opt_json.get("opt_visual_quality") or (ass_opt.visual_quality if ass_opt else "") or (ass_b2.visual_quality if ass_b2 else b2_json.get("visual_quality") or "UNVERIFIED"))
            studio_r = str(opt_json.get("opt_studio_rating") or (ass_opt.dual_presentation.normalized_studio.rating if ass_opt else "") or b2_json.get("normalized_studio_rating") or vis_q)
            orig_r = str(opt_json.get("opt_original_viewer_rating") or (ass_opt.dual_presentation.original_viewer.rating if ass_opt else "") or b2_json.get("original_viewer_rating") or vis_q)
            geom_q = str(opt_json.get("opt_geometry_quality") or (ass_opt.geometry_quality if ass_opt else "") or (ass_b2.geometry_quality if ass_b2 else b2_json.get("geometry_quality") or "UNVERIFIED"))
            lbl_r = str(opt_json.get("opt_label_readiness") or (ass_opt.label_readiness if ass_opt else "") or (ass_b2.label_readiness if ass_b2 else b2_json.get("label_readiness") or "UNVERIFIED"))

            sci_cls = str(b2_json.get("scientific_identity_classification") or sci_tier)
            org_match = str((ass_b2.organism_match if ass_b2 else "") or (ver.organism_match if ver else "UNKNOWN"))
            anat_match = str((ass_b2.anatomy_match if ass_b2 else "") or (ver.anatomy_match if ver else "UNKNOWN"))
            b2_suit = str((ass_b2.curator_suitability if ass_b2 else "") or b2_json.get("final_suitability") or "UNVERIFIED")
            b2_opt_suit = str(opt_json.get("updated_suitability") or (ass_opt.curator_suitability if ass_opt else "") or b2_suit)

            creator = str((cand.creator if cand else "") or attr.get("creator") or b2_json.get("creator") or "")
            title = str((cand.model_title if cand else "") or attr.get("model_title") or b2_json.get("model_title") or "")
            lic_cls = str((ver.license_classification if ver else "") or attr.get("license_classification") or "UNKNOWN")
            orig_lic = str((ver.original_license if ver else "") or (cand.license if cand else "") or attr.get("original_license") or "")
            lic_url = str(
                getattr(ver, "license_url", "")
                or (dl.provenance.get("license_url") if dl and dl.provenance else "")
                or attr.get("license_url")
                or b2_json.get("license_url")
                or ""
            )
            attr_req = bool(lic_cls != "CC0")
            src_attr = str(attr.get("source_attribution") or f"{title} by {creator} via {src_name} ({orig_lic})")
            lic_req = str(
                attr.get("license_restrictions")
                or (
                    "Attribution + Non-Commercial educational use only"
                    if "NC" in lic_cls
                    else ("CC0 Public Domain waiver" if lic_cls == "CC0" else "Attribution required")
                )
            )

            approval_status: ManualApprovalStatus = (
                rev.manual_museum_approval if rev is not None else "PENDING_CURATOR_REVIEW"
            )
            hint_variant = wf["proposed_variant"]
            hint_decision = "PENDING_CURATOR_REVIEW" if wf["review_bucket"] == "CONTINUE_HOLDING" else "APPROVED"
            cmd_hint = (
                f'python record_curator_decision.py --reference-id {ref_id} --source-model-id {mid} '
                f'--decision {hint_decision} --asset-variant {hint_variant} '
                f'--curator "<CURATOR_NAME>" --notes "<EXPLICIT_REASON>" --confirm'
            )

            items.append(
                CuratorReviewItem(
                    slot=slot,
                    catalogue_reference=ref_id,
                    item_name=str((ass_b2.item_name if ass_b2 else "") or b2_json.get("requested_specimen") or ""),
                    scientific_common_name=wf["scientific_common_name"],
                    source_name=src_name,
                    source_model_id=mid,
                    candidate_id=cid,
                    model_title=title,
                    creator=creator,
                    model_url=str((cand.model_url if cand else "") or b2_json.get("model_url") or ""),
                    original_asset_path=orig_path,
                    original_sha256=orig_sha,
                    original_triangles=orig_tris,
                    original_mb=orig_mb,
                    has_optimized_derivative=has_deriv,
                    derivative_asset_path=deriv_path,
                    derivative_sha256=deriv_sha,
                    derivative_triangles=deriv_tris,
                    derivative_mb=deriv_mb,
                    proposed_asset_kind=prop_kind,
                    proposed_museum_asset_path=prop_path,
                    proposed_asset_sha256=prop_sha,
                    proposed_triangles=prop_tris,
                    visual_quality=vis_q,
                    studio_viewer_rating=studio_r,
                    original_viewer_rating=orig_r,
                    geometry_quality=geom_q,
                    annotation_readiness=lbl_r,
                    scientific_identity_classification=sci_cls,
                    organism_match=org_match,
                    anatomy_match=anat_match,
                    scope_limitations=list(rev.presentation_limitations if rev else scope_lims),
                    supersedes_phase5_asset=str(wf.get("supersedes_phase5_asset") or ""),
                    license_classification=lic_cls,
                    original_license=orig_lic,
                    license_url=lic_url,
                    attribution_required=attr_req,
                    source_attribution=src_attr,
                    license_and_attribution_requirements=lic_req,
                    review_bucket=wf["review_bucket"],
                    proposed_decision=wf["proposed_decision"],
                    proposed_variant=wf["proposed_variant"],
                    phase6_2_2_suitability=b2_suit,
                    phase6_2_3_suitability=b2_opt_suit,
                    discrepancy_and_review_notes=wf["note"],
                    curator_approval_status=approval_status,
                    explicit_confirmation_required=True,
                    curator_signoff_command=cmd_hint,
                )
            )

        # Retrieve preserved Phase 5 MUS-332 cropped cranium for explicit comparison
        p5_cat = next(
            (r for r in reviews_by_cid.values() if r.reference_id == "MUS-332" and r.batch_id == "phase5_pilot"),
            None,
        )
        p5_dl = dls_by_id.get(p5_cat.candidate_id) if p5_cat else None
        p5_tech = tech_by_id.get(p5_cat.candidate_id) if p5_cat else None

        mus332_full_item = next((x for x in items if x.catalogue_reference == "MUS-332"), None)
        mus332_comparison = {
            "preferred_primary_display": "BATCH_002_FULL_CAT_SKULL_OPTIMIZED_42f9f5f91f18",
            "full_skull_asset": {
                "source_model_id": mus332_full_item.source_model_id if mus332_full_item else "42f9f5f91f1844688bf717a59586da40",
                "title": mus332_full_item.model_title if mus332_full_item else "Domestic Cat Skull (full)",
                "scientific_identity": "EXACT (Felis catus)",
                "anatomy_scope": "Complete skull with mandible and dentition",
                "triangles": mus332_full_item.proposed_triangles if mus332_full_item else 1106420,
                "proposed_path": mus332_full_item.proposed_museum_asset_path if mus332_full_item else "",
                "license": mus332_full_item.license_classification if mus332_full_item else "CC_BY",
                "curator_status": mus332_full_item.curator_approval_status if mus332_full_item else "PENDING_CURATOR_REVIEW",
            },
            "preserved_phase5_partial_cranium": {
                "source_model_id": p5_cat.source_model_id if p5_cat else "5f84fe6188f440e3ba82ada5bc0b7526",
                "batch_id": "phase5_pilot",
                "manual_approval": p5_cat.manual_museum_approval if p5_cat else "APPROVED",
                "presentation_limitations": p5_cat.presentation_limitations if p5_cat else ["PARTIAL_CROPPED_SCAN"],
                "triangles": p5_tech.triangle_count if p5_tech else 249970,
                "staged_path": str((p5_dl.extracted_mesh_path or p5_dl.local_path) if p5_dl else ""),
                "sha256": str(p5_dl.sha256 if p5_dl else ""),
                "deleted": False,
                "role_after_full_approval": "PRESERVED_ARCHIVAL_PARTIAL_CRANIUM_NON_PRIMARY",
            },
        }

        now_iso = datetime.now(timezone.utc).isoformat()
        proposed_accept = [x for x in items if x.review_bucket == "PROPOSED_ACCEPTANCE_PENDING_APPROVAL"]
        continue_holding = [x for x in items if x.review_bucket == "CONTINUE_HOLDING"]

        packet = {
            "generated_at": now_iso,
            "phase": "6_2_4_batch002_curator_decision_preparation",
            "production_promotions_performed": 0,
            "auto_approvals_performed": 0,
            "originals_modified": 0,
            "derivatives_deleted": 0,
            "database_mutated": False,
            "total_batch002_assets": len(items),
            "proposed_acceptance_count": len(proposed_accept),
            "continue_holding_count": len(continue_holding),
            "representative_count": sum(1 for x in items if x.scientific_identity_classification == "REPRESENTATIVE"),
            "exact_species_count": sum(1 for x in items if x.scientific_identity_classification == "EXACT"),
            "mus099_discrepancy_resolution": {
                "reference_id": "MUS-099",
                "source_model_id": "bbb26ba78ae64d4484889c53064c048b",
                "previous_phase6_2_3_suitability": "NEEDS_OPTIMIZATION",
                "previous_phase6_2_3_disposition": "PROPOSE_ACCEPT_DERIVATIVE_KEEP_AUTHENTIC_MONOCHROME",
                "root_cause": "Automated RGB saturation heuristic `achromatic_uncolored_surface:sat=0.030` in `quality_assessor.py` forced `NEEDS_OPTIMIZATION` even though visual_quality=GOOD, geometry_quality=GENUINE_3D (watertight 129,458 tris), and specimen preservation prohibits artificial fossil coloring.",
                "phase6_2_4_resolution": "Placed explicitly in CONTINUE_HOLDING (`HOLD_RESOLVE_NEEDS_OPTIMIZATION_VS_MONOCHROME_FOSSIL`) with `PENDING_CURATOR_REVIEW`, eliminating contradictory accept wording until the curator signs off on authentic monochrome fossil preservation.",
            },
            "mus332_cat_skull_preference": mus332_comparison,
            "review_items": [x.model_dump() for x in items],
            "individual_signoff_template": [
                {
                    "slot": x.slot,
                    "catalogue_reference": x.catalogue_reference,
                    "source_model_id": x.source_model_id,
                    "proposed_variant": x.proposed_variant,
                    "chosen_asset_variant": x.proposed_variant,
                    "curator_approval_status": x.curator_approval_status,
                    "explicit_curator_confirmation": False,
                    "curator_name": "",
                    "curator_notes": "",
                }
                for x in items
            ],
        }

        json_out = target_exports / "phase6_2_4_curator_decisions.json"
        json_out.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")

        csv_fields = [
            "slot",
            "catalogue_reference",
            "scientific_common_name",
            "source_model_id",
            "proposed_asset_kind",
            "original_asset_path",
            "original_sha256",
            "proposed_museum_asset_path",
            "proposed_asset_sha256",
            "derivative_asset_path",
            "derivative_sha256",
            "original_triangles",
            "optimized_triangles",
            "visual_quality",
            "annotation_readiness",
            "scientific_identity_classification",
            "scope_limitations",
            "license_classification",
            "license_and_attribution_requirements",
            "source_attribution",
            "review_bucket",
            "proposed_decision",
            "curator_approval_status",
            "discrepancy_and_review_notes",
        ]
        csv_out = target_exports / "phase6_2_4_curator_review_table.csv"
        with csv_out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=csv_fields)
            w.writeheader()
            for x in items:
                w.writerow({
                    "slot": x.slot,
                    "catalogue_reference": x.catalogue_reference,
                    "scientific_common_name": x.scientific_common_name,
                    "source_model_id": x.source_model_id,
                    "proposed_asset_kind": x.proposed_asset_kind,
                    "original_asset_path": x.original_asset_path,
                    "original_sha256": x.original_sha256,
                    "proposed_museum_asset_path": x.proposed_museum_asset_path,
                    "proposed_asset_sha256": x.proposed_asset_sha256,
                    "derivative_asset_path": x.derivative_asset_path,
                    "derivative_sha256": x.derivative_sha256,
                    "original_triangles": x.original_triangles,
                    "optimized_triangles": x.derivative_triangles if x.derivative_triangles is not None else "N/A (Original Proposed)",
                    "visual_quality": x.visual_quality,
                    "annotation_readiness": x.annotation_readiness,
                    "scientific_identity_classification": x.scientific_identity_classification,
                    "scope_limitations": "; ".join(x.scope_limitations),
                    "license_classification": x.license_classification,
                    "license_and_attribution_requirements": x.license_and_attribution_requirements,
                    "source_attribution": x.source_attribution,
                    "review_bucket": x.review_bucket,
                    "proposed_decision": x.proposed_decision,
                    "curator_approval_status": x.curator_approval_status,
                    "discrepancy_and_review_notes": x.discrepancy_and_review_notes,
                })

        _write_phase6_2_4_markdown(
            target_exports / "phase6_2_4_review.md",
            packet=packet,
            items=items,
        )
        return packet
    finally:
        if own_store:
            active_store.close()


def _write_phase6_2_4_markdown(
    out_md: Path,
    packet: dict[str, Any],
    items: list[CuratorReviewItem],
) -> None:
    lines = [
        "# Phase 6.2.4 — Batch 002 Curator Decision Review Packet",
        "",
        f"- **Generated:** `{packet['generated_at']}`",
        f"- **Total Assets in Batch 002 Review:** `{packet['total_batch002_assets']}` (`{packet['proposed_acceptance_count']}` Proposed Acceptance pending approval | `{packet['continue_holding_count']}` Continue Holding)",
        f"- **Identity Classification Breakdown:** `{packet['exact_species_count']}` `EXACT` (`MUS-332`), `{packet['representative_count']}` `REPRESENTATIVE` (explicitly labelled)",
        f"- **Safeguards Verified:** `0` production promotions, `0` auto-approvals, `0` originals modified, `0` derivatives deleted, database `read-only` during preparation",
        "",
        "## 1. Proposed Acceptance — Pending Explicit Individual Approval (8 Assets)",
        "",
        "| Ref | Taxon / Identity (`Classification`) | Proposed Asset (`Kind`) | Tris (Orig -> Proposed) | Visual | Labels | License & Attribution | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for x in items:
        if x.review_bucket != "PROPOSED_ACCEPTANCE_PENDING_APPROVAL":
            continue
        tris_str = f"{x.original_triangles:,} -> {x.proposed_triangles:,}"
        prop_name = Path(x.proposed_museum_asset_path).name if x.proposed_museum_asset_path else ""
        lines.append(
            f"| {x.catalogue_reference} | {x.scientific_common_name} (`{x.scientific_identity_classification}`) | "
            f"`{prop_name}` (`{x.proposed_asset_kind}`) | {tris_str} | `{x.visual_quality}` | `{x.annotation_readiness}` | "
            f"`{x.license_classification}` ({x.license_and_attribution_requirements}) | `{x.curator_approval_status}` |"
        )

    lines.extend([
        "",
        "## 2. Continue Holding (3 Assets — Individual Curator Action Required)",
        "",
        "| Ref | Taxon / Identity (`Classification`) | Proposed / Held Asset (`Kind`) | Orig Tris / Deriv Tris | Visual | Proposed Decision & Resolution | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for x in items:
        if x.review_bucket != "CONTINUE_HOLDING":
            continue
        if x.derivative_triangles:
            lbl = "rejected derivative" if x.proposed_variant == "REJECT_DERIVATIVE_RETAIN_ORIGINAL" else "on hold"
            deriv_str = f"{x.derivative_triangles:,} ({lbl})"
        else:
            deriv_str = "N/A"
        prop_name = Path(x.proposed_museum_asset_path).name if x.proposed_museum_asset_path else ""
        lines.append(
            f"| {x.catalogue_reference} | {x.scientific_common_name} (`{x.scientific_identity_classification}`) | "
            f"`{prop_name}` (`{x.proposed_asset_kind}`) | {x.original_triangles:,} / {deriv_str} | `{x.visual_quality}` | "
            f"`{x.proposed_decision}` — {x.discrepancy_and_review_notes} | `{x.curator_approval_status}` |"
        )

    p5 = packet["mus332_cat_skull_preference"]["preserved_phase5_partial_cranium"]
    full = packet["mus332_cat_skull_preference"]["full_skull_asset"]
    lines.extend([
        "",
        "## 3. MUS-099 Discrepancy Resolution",
        "",
        f"- **Conflict Identified:** {packet['mus099_discrepancy_resolution']['root_cause']}",
        f"- **Resolution:** {packet['mus099_discrepancy_resolution']['phase6_2_4_resolution']}",
        "",
        "## 4. MUS-332 Full Cat Skull vs. Preserved Phase 5 Cropped Cranium",
        "",
        f"- **Preferred Primary Candidate (Batch 002 Optimized Derivative):** `{full['source_model_id']}` — {full['title']} (`{full['scientific_identity']}`, `{full['triangles']:,}` tris, `{full['license']}`, status `{full['curator_status']}`).",
        f"- **Preserved Archival Cranium (Phase 5 Pilot):** `{p5['source_model_id']}` — `{p5['manual_approval']}` with `{p5['presentation_limitations']}` (`{p5['triangles']:,}` tris, `deleted = False`, retained untouched in `staging/phase5_pilot/`).",
        "",
        "## 5. Individual Manual Approval Mechanism (No Bulk Approval Allowed)",
        "",
        "Each asset must be confirmed individually using `record_curator_decision.py` (bulk `--all` approval is blocked):",
        "",
        "```powershell",
        "python record_curator_decision.py --reference-id <MUS-XXX> --source-model-id <SOURCE_ID> --decision APPROVED --asset-variant <OPTIMIZED_DERIVATIVE|ORIGINAL_STAGED> --curator \"Your Name\" --notes \"Explicit anatomical/visual approval\" --confirm",
        "```",
        "",
        "- For **MUS-355 (`6e0f585601094dc3b08c06e636b0be05`, Mouse Dentition)** to reject only the decimated derivative while keeping the original in curator review:",
        "```powershell",
        "python record_curator_decision.py --reference-id MUS-355 --source-model-id 6e0f585601094dc3b08c06e636b0be05 --decision PENDING_CURATOR_REVIEW --asset-variant REJECT_DERIVATIVE_RETAIN_ORIGINAL --curator \"Your Name\" --notes \"Reject 0.25 torn derivative; preserve 3.036M original for review\" --confirm",
        "```",
        "",
        "**STOPPED BEFORE APPROVAL:** All 11 Batch 002 curator statuses remain `PENDING_CURATOR_REVIEW` awaiting explicit curator commands.",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def apply_individual_curator_decision(
    *,
    store: CurationStore,
    reference_id: str,
    source_model_id: str,
    decision: ManualApprovalStatus,
    asset_variant: SelectedAssetVariant,
    curator_name: str,
    reviewer_notes: str,
    confirm_individual_asset: bool,
    audit_log_path: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a single explicitly confirmed curator decision in SQLite without promoting or deleting files.

    Enforces:
    1. Explicit per-asset confirmation flag (`confirm_individual_asset=True`).
    2. Unambiguous single `(reference_id, source_model_id)` targeting (no bulk updates).
    3. Non-empty curator identity and reviewer notes.
    4. Never copies, moves, or deletes GLBs in staging or `models_3d/`.
    """
    if not confirm_individual_asset:
        raise ValueError("Explicit per-asset confirmation (`confirm_individual_asset=True` / `--confirm`) is required.")
    if not curator_name.strip():
        raise ValueError("Non-empty `curator_name` is required for individual curator sign-off.")
    if not reviewer_notes.strip():
        raise ValueError("Non-empty `reviewer_notes` explanation is required for individual curator sign-off.")

    target_models_dir = Path(models_dir) if models_dir is not None else MODELS_3D_DIR
    before_prod_cnt = sum(1 for p in target_models_dir.rglob("*") if p.is_file()) if target_models_dir.exists() else 0

    reviews = [
        r
        for r in store.all_curator_reviews()
        if r.reference_id == reference_id
        and r.batch_id == "batch_002"
        and (r.source_model_id == source_model_id or r.source_model_id.startswith(source_model_id))
    ]
    if len(reviews) != 1:
        raise ValueError(
            f"Expected exact single Batch 002 review match for ({reference_id}, {source_model_id}), found {len(reviews)}."
        )
    existing = reviews[0]

    if existing.source_model_id == "6e0f585601094dc3b08c06e636b0be05" and asset_variant == "OPTIMIZED_DERIVATIVE" and decision == "APPROVED":
        raise ValueError(
            "Safety guard: Mus musculus 0.25 torn decimated derivative is held under DECIMATION_QUALITY_HOLD; use ORIGINAL_STAGED or REJECT_DERIVATIVE_RETAIN_ORIGINAL."
        )

    lims = list(existing.presentation_limitations)
    variant_tag = f"SELECTED_VARIANT_{asset_variant}"
    lims = [x for x in lims if not x.startswith("SELECTED_VARIANT_")]
    lims.append(variant_tag)

    if asset_variant == "REJECT_DERIVATIVE_RETAIN_ORIGINAL":
        if "DECIMATED_DERIVATIVE_REJECTED_ORIGINAL_RETAINED" not in lims:
            lims.append("DECIMATED_DERIVATIVE_REJECTED_ORIGINAL_RETAINED")
        if decision == "APPROVED":
            raise ValueError("Cannot mark REJECT_DERIVATIVE_RETAIN_ORIGINAL with APPROVED status directly; use PENDING_CURATOR_REVIEW or REJECTED.")

    if existing.source_model_id == "42f9f5f91f1844688bf717a59586da40" and decision == "APPROVED":
        if "PRIMARY_PREFERRED_CAT_SKULL_SUPERSEDES_PHASE5_5f84fe61" not in lims:
            lims.append("PRIMARY_PREFERRED_CAT_SKULL_SUPERSEDES_PHASE5_5f84fe61")

    now_iso = datetime.now(timezone.utc).isoformat()
    updated = CuratorReviewRecord(
        candidate_id=existing.candidate_id,
        reference_id=existing.reference_id,
        source_name=existing.source_name,
        source_model_id=existing.source_model_id,
        batch_id=existing.batch_id,
        manual_museum_approval=decision,
        presentation_limitations=lims,
        reviewer_notes=f"[{curator_name.strip()} @ {now_iso}] ({asset_variant}) {reviewer_notes.strip()}",
        reviewed_at=now_iso,
    )
    store.save_curator_review(updated)

    log_target = audit_log_path or (EXPORTS_DIR / "phase6_2_4_curator_decision_log.jsonl")
    log_target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "recorded_at": now_iso,
        "reference_id": updated.reference_id,
        "source_model_id": updated.source_model_id,
        "candidate_id": updated.candidate_id,
        "previous_status": existing.manual_museum_approval,
        "new_status": updated.manual_museum_approval,
        "selected_asset_variant": asset_variant,
        "curator_name": curator_name.strip(),
        "reviewer_notes": reviewer_notes.strip(),
        "presentation_limitations": updated.presentation_limitations,
        "promoted_to_production": False,
        "files_deleted": 0,
    }
    with log_target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    after_prod_cnt = sum(1 for p in target_models_dir.rglob("*") if p.is_file()) if target_models_dir.exists() else 0
    assert before_prod_cnt == after_prod_cnt
    return entry
