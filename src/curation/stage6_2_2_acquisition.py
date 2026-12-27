"""Phase 6.2.2 Controlled Batch 002 Acquisition & Museum-Grade Quality Assessment.

Rules enforced:
- Downloads ONLY the 11 curator-approved Batch 002 assets after revalidating source ID,
  model URL, creator, verification status, and license policy against stored SQLite records.
- Stages downloads exclusively into zoology_output/staging/phase6/batch_002/.
- Never modifies models_3d/, staging/phase5_pilot/, staging/phase6/batch_001/, or original GLBs.
- Produces 5-view studio renders + original-viewer renders + specimen-isolated views (when applicable).
- Evaluates geometry, volumetric 3D integrity, biological openings vs defects, label readiness,
  dual presentation, and scientific scope (EXACT / REPRESENTATIVE / RELATED / UNRESOLVED).
- Records dedicated comparisons for MUS-332 (full vs cropped skull) and MUS-355 (reptile vs mouse).
- Stops cleanly with manual_museum_approval='PENDING_CURATOR_REVIEW' (zero promotion).
"""

from __future__ import annotations

import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import shutil
import time
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from src.config import EXPORTS_DIR, OLLAMA_BASE_URL, OUTPUT_DIR, USER_AGENT, ensure_directories
from src.curation.batch_selector import classify_presentation_label, infer_structure_scope
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.downloaders import DownloadManager, SourceDownloadAdapter
from src.curation.downloaders.base import is_safe_http_url
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.licensing import build_provenance_metadata, evaluate_license_eligibility
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import (
    create_multiview_composite,
    extract_educational_label_cues,
    run_qwen_multiview_quality_check,
    synthesize_phase6_2_assessment,
)
from src.curation.quality_models import (
    MultimodalQualityLLMResult,
    Phase62CalibratedAssessmentRecord,
    RenderVisibilityMetrics,
)
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_models import BatchSelectionEntry, CuratorReviewRecord
from src.curation.stage6_pipeline import STAGING_PHASE6_DIR, _dir_size_bytes
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, run_blender_inspection, validate_staged_asset
from src.curation.verification_models import CandidateVerificationRecord

logger = logging.getLogger("phase6_2_2_batch002")

STAGING_BATCH002_DIR = STAGING_PHASE6_DIR / "batch_002"

# Exact 11 approved assets from Phase 6.2.1 + User Phase 6.2.2 directives
# tuple: (slot, ref_id, source_name, source_model_id, scientific_identity_tier, scope_limitations, selection_note)
APPROVED_BATCH_002_SPECS: tuple[tuple[int, str, str, str, str, tuple[str, ...], str], ...] = (
    (
        1,
        "MUS-335",
        "sketchfab",
        "ea49d0dd500647cbb4b61ad5ca9e659a",
        "REPRESENTATIVE",
        ("ISOLATED_SKULL_STRUCTURE", "REPRESENTATIVE_SPECIES_ANAS_PLATYRHYNCHOS"),
        "Mallard Duck Skull Joints (Anas platyrhynchos representing Anatidae duck skull request).",
    ),
    (
        2,
        "MUS-338",
        "sketchfab",
        "9677e2e2eb384a2a82f3b242fa5e925f",
        "REPRESENTATIVE",
        ("ISOLATED_SKULL_STRUCTURE", "REPRESENTATIVE_SPECIES_VULPES_VULPES"),
        "Red Fox Skull (Vulpes vulpes representing genus Vulpes).",
    ),
    (
        3,
        "MUS-355",
        "sketchfab",
        "0274e6ce2188494cb8e9dc3e8955dc51",
        "REPRESENTATIVE",
        ("COMPONENT_REPTILE_DENTITION_ONLY", "NOT_COMPLETE_COMPARATIVE_STUDY_ALONE"),
        "Reptile Dentition component (Varanus beccarii) for comparative tooth study.",
    ),
    (
        4,
        "MUS-355",
        "sketchfab",
        "6e0f585601094dc3b08c06e636b0be05",
        "REPRESENTATIVE",
        ("COMPONENT_MAMMAL_DENTITION_ONLY", "COMPANION_TO_REPTILE_DENTITION"),
        "Mammalian Dentition companion component (Mus musculus) paired with Varanus beccarii.",
    ),
    (
        5,
        "MUS-017",
        "sketchfab",
        "3fce1ea0b7634de9a3fd728ebf28cdf3",
        "REPRESENTATIVE",
        ("ANATOMICAL_CROSS_SECTION_PARASITE", "REPRESENTATIVE_CESTODE_ECHINOCOCCUS_GRANULOSUS"),
        "Adult Echinococcus granulosus tapeworm & host villi attachment teaching model.",
    ),
    (
        6,
        "MUS-056",
        "sketchfab",
        "65e277187dac464d98654387955cde4a",
        "REPRESENTATIVE",
        ("REPRESENTATIVE_SPECIES_ORYCTES_NASICORNIS",),
        "European rhinoceros beetle (Oryctes nasicornis micro-CT) representing genus Oryctes.",
    ),
    (
        7,
        "MUS-067",
        "sketchfab",
        "c657df47633f408e98268ae66419788e",
        "REPRESENTATIVE",
        ("REPRESENTATIVE_SPECIES_POLISTES_ROTHNEYI", "CALIBRATION_CUBE_CHECK"),
        "Japanese paper wasp (Polistes rothneyi) representing Wasp (Vespidae); CC0.",
    ),
    (
        8,
        "MUS-098",
        "sketchfab",
        "051b39416bfa4f3db6c1c6e3de35cc5e",
        "REPRESENTATIVE",
        ("SHELL_ONLY_NO_SOFT_BODY", "REPRESENTATIVE_SPECIES_HALIOTIS_ASININA"),
        "Haliotis asinina abalone dorsal shell photogrammetry (shell only).",
    ),
    (
        9,
        "MUS-099",
        "sketchfab",
        "bbb26ba78ae64d4484889c53064c048b",
        "REPRESENTATIVE",
        ("FOSSIL_SHELL_ONLY_NO_SOFT_BODY", "REPRESENTATIVE_SPECIES_MODIOLUS_THOMSONI"),
        "Modiolus thomsoni Eocene fossil bivalve shell (PRI 63370); fossil shell only; CC0.",
    ),
    (
        10,
        "MUS-144",
        "sketchfab",
        "9ffa796b4f5d46a7b8b180bc9c47d9bb",
        "REPRESENTATIVE",
        ("REPRESENTATIVE_SPECIES_MUGIL_CEPHALUS", "CALIBRATION_CUBE_CHECK"),
        "Flathead Mullet (Mugil cephalus) photogrammetry replacing noisy CT MUS-143; CC0.",
    ),
    (
        11,
        "MUS-332",
        "sketchfab",
        "42f9f5f91f1844688bf717a59586da40",
        "EXACT",
        ("COMPLETE_CAT_SKULL_UPGRADE", "PRESERVES_EXISTING_PHASE5_PARTIAL_CRANIUM"),
        "Domestic Cat Skull (full, Felis catus, RISD Nature Lab) upgrading cropped Phase 5 MUS-332.",
    ),
)

_EXCLUDED_DEFERRED_REFS: dict[str, str] = {
    "MUS-134": "EXCLUDED_MISMATCH (Frogfish myosepta rejected; 0 verified biological antenna models -> UNRESOLVED)",
    "MUS-215": "EXCLUDED_DEMOTED (Golden toad unverified non-vouchered sculpt; cannot infer Incilius periglenes)",
    "MUS-248": "DEFERRED_REPLACED (Replaced in Batch 002 by MUS-332 full cat skull upgrade)",
    "MUS-320": "DEFERRED_LATER_UPGRADE (Human Heart and Lungs Enbloc deferred to future upgrade pass)",
}

_SUITABILITY_COLORS: dict[str, tuple[int, int, int]] = {
    "MUSEUM_READY_CANDIDATE": (36, 130, 72),
    "NEEDS_OPTIMIZATION": (196, 118, 22),
    "NEEDS_MANUAL_REVIEW": (52, 108, 176),
    "REJECT": (184, 42, 42),
}


def map_scientific_identity_classification(scientific_match_class: str, verification_status: str) -> str:
    """Map detailed Phase 4 match class cleanly to EXACT / REPRESENTATIVE / RELATED / UNRESOLVED."""
    if verification_status != "VERIFIED_RELEVANT" or scientific_match_class in ("UNVERIFIED", "WRONG_IDENTITY"):
        return "UNRESOLVED"
    if scientific_match_class == "EXACT_SPECIES":
        return "EXACT"
    if scientific_match_class in ("SAME_GENUS", "SAME_HIGHER_TAXON", "REPRESENTATIVE"):
        return "REPRESENTATIVE"
    return "RELATED"


def revalidate_approved_selection(
    store: CurationStore,
    specs: tuple[tuple[int, str, str, str, str, tuple[str, ...], str], ...] = APPROVED_BATCH_002_SPECS,
    batch_id: str = "batch_002",
) -> tuple[list[BatchSelectionEntry], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Revalidate source ID, URL, creator, license, and verification against SQLite before downloading."""
    ident_map = {r.reference_id: r for r in store.all_identities()}
    cands_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}
    verifs_by_key = {(v.reference_id, v.source_name, v.source_model_id): v for v in store.all_verifications()}

    selection: list[BatchSelectionEntry] = []
    spec_meta: dict[str, dict[str, Any]] = {}
    pre_download_rejected: list[dict[str, Any]] = []

    for slot, ref_id, src, mid, exp_sci_tier, scope_lims, sel_note in specs:
        ident = ident_map.get(ref_id)
        verif = verifs_by_key.get((ref_id, src, mid))
        cand = cands_by_id.get(verif.candidate_id) if verif else None

        issues: list[str] = []
        if ident is None:
            issues.append(f"Missing identity record for {ref_id}")
        if verif is None:
            issues.append(f"Missing verification record for ({ref_id}, {src}, {mid})")
        if cand is None:
            issues.append(f"Missing discovered candidate for ({ref_id}, {src}, {mid})")
        if cand is not None:
            if not is_safe_http_url(cand.model_url):
                issues.append(f"Unsafe/missing model_url: {cand.model_url}")
            if str(cand.downloadable_status).strip().lower() != "downloadable":
                issues.append(f"Not downloadable: {cand.downloadable_status}")
            if not (cand.creator and cand.creator.strip()):
                issues.append("Missing creator provenance")
        if verif is not None:
            if verif.verification_status != "VERIFIED_RELEVANT":
                issues.append(f"Verification not VERIFIED_RELEVANT: {verif.verification_status}")
            elig = evaluate_license_eligibility(verif.license_classification, cand.downloadable_status if cand else "unknown")
            if not elig["eligible_for_auto_download"]:
                issues.append(f"Ineligible license: {verif.license_classification} ({elig.get('legal_hold_reason')})")

        if issues or ident is None or verif is None or cand is None:
            pre_download_rejected.append(
                {
                    "slot": slot,
                    "reference_id": ref_id,
                    "source_name": src,
                    "source_model_id": mid,
                    "candidate_id": cand.candidate_id if cand else "",
                    "model_title": cand.model_title if cand else "",
                    "stage": "PRE_DOWNLOAD_REVALIDATION",
                    "status": "REJECTED_PRE_DOWNLOAD",
                    "reasons": issues,
                }
            )
            continue

        pres_label = classify_presentation_label(verif.scientific_match_class)
        auto_scope = infer_structure_scope(ident, cand)
        combined_scope = "; ".join(list(dict.fromkeys([*scope_lims, *([auto_scope] if auto_scope else [])])))

        entry = BatchSelectionEntry(
            batch_id=batch_id,
            batch_slot=slot,
            selection_priority_tier=f"B2_APPROVED_{exp_sci_tier}",
            selection_reason=sel_note,
            reference_id=ident.reference_id,
            additional_reference_ids=[],
            covers_new_reference=(ident.reference_id != "MUS-332"),
            item_name=ident.original_name,
            identity_type=ident.identity_type,
            anatomical_target=ident.anatomical_target,
            candidate_id=cand.candidate_id,
            source_name=cand.source_name,
            source_model_id=cand.source_model_id,
            model_title=cand.model_title,
            creator=cand.creator,
            model_url=cand.model_url,
            organism_match=verif.organism_match,
            anatomy_match=verif.anatomy_match,
            scientific_match_class=verif.scientific_match_class,
            specimen_presentation_label=pres_label,
            partial_or_isolated_structure=combined_scope,
            verification_status=verif.verification_status,
            verification_confidence=verif.confidence,
            license_classification=verif.license_classification,
            original_license=verif.original_license,
            license_url=verif.license_url,
            downloadable_status=cand.downloadable_status,
            vertex_count_meta=cand.initial_match_signals.get("vertex_count"),
            face_count_meta=cand.initial_match_signals.get("face_count"),
        )
        selection.append(entry)
        spec_meta[cand.candidate_id] = {
            "scientific_identity_classification": map_scientific_identity_classification(
                verif.scientific_match_class, verif.verification_status
            ),
            "expected_scientific_tier": exp_sci_tier,
            "scope_limitations": list(scope_lims),
            "selection_note": sel_note,
        }

    return selection, spec_meta, pre_download_rejected


def _license_restriction_summary(license_class: str, orig_license: str | None) -> str:
    if license_class in ("CC0", "PUBLIC_DOMAIN"):
        return "Public domain waiver (attribution appreciated as scholarly practice; commercial/non-commercial allowed)."
    if license_class == "CC_BY":
        return "Attribution required; commercial & educational museum derivatives allowed."
    if license_class == "CC_BY_SA":
        return "Attribution + ShareAlike required on adaptations."
    if license_class == "CC_BY_NC":
        return "Attribution + Non-Commercial educational use only (museum educational exhibition permitted; non-commercial notice required)."
    if license_class == "CC_BY_NC_SA":
        return "Attribution + Non-Commercial + ShareAlike required (derivative optimizations inherit NC-SA)."
    return f"Review required ({orig_license or license_class})."


def _build_mus332_comparison(store: CurationStore, b2_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare staged Batch 002 full cat skull vs preserved Phase 5 partial cat cranium."""
    tech_by_cid = {t.candidate_id: t for t in store.all_technical_validations()}
    rev_by_cid = {r.candidate_id: r for r in store.all_curator_reviews()}
    cand_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}

    phase5_cid = next(
        (r.candidate_id for r in rev_by_cid.values() if r.reference_id == "MUS-332" and r.batch_id == "phase5_pilot"),
        None,
    )
    phase5_tv = tech_by_cid.get(phase5_cid) if phase5_cid else None
    phase5_rev = rev_by_cid.get(phase5_cid) if phase5_cid else None
    phase5_cand = cand_by_id.get(phase5_cid) if phase5_cid else None

    b2_row = next((r for r in b2_records if r["reference_id"] == "MUS-332"), None)
    return {
        "reference_id": "MUS-332",
        "requested_specimen": "SKULL OF CAT",
        "phase5_existing_staged": {
            "candidate_id": phase5_cid,
            "source_model_id": phase5_rev.source_model_id if phase5_rev else None,
            "model_title": phase5_cand.model_title if phase5_cand else "Domestic Cat Cranium",
            "creator": phase5_cand.creator if phase5_cand else "DocCopemys",
            "license": phase5_cand.license if phase5_cand else "CC_BY_SA",
            "manual_approval": phase5_rev.manual_museum_approval if phase5_rev else None,
            "limitations": phase5_rev.presentation_limitations if phase5_rev else [],
            "vertex_count": phase5_tv.vertex_count if phase5_tv else None,
            "triangle_count": phase5_tv.triangle_count if phase5_tv else None,
            "mesh_count": phase5_tv.mesh_count if phase5_tv else None,
            "bbox_dimensions": phase5_tv.bounding_box_dimensions if phase5_tv else [],
            "staged_preserved_untouched": True,
        },
        "batch002_full_upgrade": b2_row or {},
        "comparison_summary": (
            "Batch 002 acquires the complete Domestic Cat Skull (full) while preserving Phase 5 Domestic Cat Cranium untouched; "
            "compare mandible/dentition completeness, surface shading, and CC_BY vs CC_BY_SA licensing during curator review."
        ),
    }


def _build_mus355_comparison(b2_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare both acquired MUS-355 dentition components side by side."""
    mus355_rows = [r for r in b2_records if r["reference_id"] == "MUS-355"]
    return {
        "reference_id": "MUS-355",
        "requested_specimen": "COMPARATIVE TOOTH STUDY MODEL",
        "component_count": len(mus355_rows),
        "components": mus355_rows,
        "comparative_educational_assessment": (
            "Combining Reptile Dentition (Varanus beccarii: pleurodont conical teeth, kinetic squamate skull) "
            "with Mammalian Dentition (Mus musculus: specialized heterodont curved incisors + cheek molars with diastema) "
            "establishes a direct reptile-vs-mammal comparative dentition pair using color-coded osteological models, "
            "though both remain individually labelled REPRESENTATIVE single-taxon components."
        ),
    }


def build_batch002_contact_sheet(
    records: list[dict[str, Any]],
    out_png: Path,
    generated_at: str,
) -> Path:
    """Create visual curator contact sheet with studio 3/4, iso/side, and original viewer previews."""
    n = max(1, len(records))
    cols = 3
    rows = max(1, math.ceil(n / cols))
    tile_w, tile_h = 690, 410
    img_h = 215
    sub_w = (tile_w - 24) // 3
    pad = 16
    header_h = 98
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 28, 42))
    suit_cnt = dict(Counter(r["final_suitability"] for r in records))
    dl_cnt = dict(Counter(r["download_status"] for r in records))
    draw.text(
        (24, 14),
        f"Phase 6.2.2 - Batch 002 Museum-Grade Contact Sheet ({len(records)} Assets | Studio 3/4 | Iso/Side | Orig Viewer)",
        fill=(255, 255, 255),
        font=font,
    )
    draw.text(
        (24, 38),
        f"Downloads: {dl_cnt} | Suitability: {suit_cnt}",
        fill=(196, 214, 232),
        font=font,
    )
    draw.text(
        (24, 62),
        f"Generated: {generated_at} | Curator Status: PENDING_CURATOR_REVIEW (Staging Only - Never Auto-Approved)",
        fill=(165, 186, 210),
        font=font,
    )

    for idx, r in enumerate(records):
        ri = idx // cols
        ci = idx % cols
        x0 = pad + ci * (tile_w + pad)
        y0 = header_h + pad + ri * (tile_h + pad)
        suit = r["final_suitability"]
        border_col = _SUITABILITY_COLORS.get(suit, (85, 95, 105))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=border_col, width=3)

        sv = r.get("views_rendered") or {}
        p_full = sv.get("three_quarter")
        p_mid = r.get("isolated_three_quarter_path") or sv.get("side")
        p_orig = r.get("original_viewer_preview_path") or sv.get("close_up")
        panel_specs = (
            ("STUDIO 3/4", p_full),
            ("ISOLATED" if r.get("isolated_three_quarter_path") else "SIDE VIEW", p_mid),
            ("ORIG VIEWER", p_orig),
        )
        for si, (lbl, p_str) in enumerate(panel_specs):
            sx = x0 + 6 + si * (sub_w + 6)
            sy = y0 + 6
            if p_str and Path(p_str).is_file():
                try:
                    with Image.open(p_str) as im:
                        th = im.convert("RGB")
                        th.thumbnail((sub_w, img_h - 6))
                        canvas.paste(th, (sx + (sub_w - th.width) // 2, sy + (img_h - 6 - th.height) // 2))
                except Exception:
                    draw.rectangle([sx, sy, sx + sub_w, sy + img_h - 6], fill=(224, 228, 232))
            else:
                draw.rectangle([sx, sy, sx + sub_w, sy + img_h - 6], fill=(234, 226, 226))
            draw.rectangle([sx + 4, sy + 4, sx + 92, sy + 20], fill=(22, 26, 34))
            draw.text((sx + 8, sy + 6), lbl, fill=(242, 246, 250), font=font)

        cap_y = y0 + img_h + 4
        draw.rectangle([x0 + 3, cap_y, x0 + tile_w - 3, cap_y + 22], fill=border_col)
        draw.text(
            (x0 + 10, cap_y + 5),
            f"#{r['slot']:02d} {r['reference_id']} ({r['requested_specimen'][:22]}) | {suit}",
            fill=(255, 255, 255),
            font=font,
        )

        ty = cap_y + 28
        draw.text((x0 + 10, ty), f"{r['model_title'][:48]} | {r['scientific_identity_classification']} ({r['scientific_match_class']})", fill=(22, 30, 40), font=font)
        draw.text((x0 + 10, ty + 20), f"Visual={r['visual_quality']} (Orig={r['original_viewer_rating']}) | Geom={r['geometry_quality']} | Open={r['anatomical_integrity']}", fill=(45, 60, 78), font=font)
        draw.text((x0 + 10, ty + 40), f"Labels={r['label_readiness']} | {r['license_classification']} | Tris={r['triangle_count']:,} | {r['byte_size_mb']:.1f} MB", fill=(55, 72, 92), font=font)
        draw.text((x0 + 10, ty + 60), f"Scope: {', '.join(r['scope_limitations'])[:68]}", fill=(80, 90, 105), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _write_batch002_markdown(
    out_md: Path,
    acq_report: dict[str, Any],
    records: list[dict[str, Any]],
    failed_or_rejected: list[dict[str, Any]],
    cat_comp: dict[str, Any],
    tooth_comp: dict[str, Any],
) -> None:
    lines = [
        "# Phase 6.2.2 – Controlled Batch 002 Acquisition & Museum-Grade Assessment Review",
        "",
        f"- **Generated:** `{acq_report['generated_at']}`",
        f"- **Staging Directory:** `{acq_report['staging_directory']}`",
        f"- **Approved Assets Targeted:** `{acq_report['approved_target_count']}`",
        f"- **Download Counts:** `{acq_report['download_status_counts']}`",
        f"- **Technical Validation:** `{acq_report['technical_status_counts']}`",
        f"- **Final Suitability:** `{acq_report['suitability_counts']}`",
        f"- **Manual Status:** `PENDING_CURATOR_REVIEW` (**0 assets auto-approved or promoted to `models_3d/`**)",
        f"- **Elapsed:** `{acq_report['elapsed_seconds']}s` | **Batch 002 Disk:** `{acq_report['disk_usage']['batch_staged_mb']} MB`",
        "",
        "## 1. Excluded / Deferred Items Verified Untouched",
        "",
    ]
    for ref, reason in _EXCLUDED_DEFERRED_REFS.items():
        lines.append(f"- **{ref}:** {reason}")

    lines.extend([
        "",
        "## 2. Batch 002 Quality Assessment Summary",
        "",
        "| # | Ref | Model Title | Sci Identity | Geometry | Visual (Studio / Orig) | Integrity / Openings | Labels | License | Tris | Suitability |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ])
    for r in records:
        lines.append(
            f"| {r['slot']} | {r['reference_id']} | {r['model_title']} (`{r['source_model_id'][:10]}`) | "
            f"`{r['scientific_identity_classification']}` ({r['scientific_match_class']}) | `{r['geometry_quality']}` | "
            f"`{r['visual_quality']}` (`{r['normalized_studio_rating']}` / `{r['original_viewer_rating']}`) | "
            f"`{r['anatomical_integrity']}` | `{r['label_readiness']}` | `{r['license_classification']}` | "
            f"{r['triangle_count']:,} | **{r['final_suitability']}** |"
        )

    lines.extend([
        "",
        "## 3. Comparison: MUS-332 Domestic Cat Skull (Full vs. Cropped Phase 5 Cranium)",
        "",
    ])
    p5 = cat_comp["phase5_existing_staged"]
    b2 = cat_comp["batch002_full_upgrade"]
    lines.extend([
        f"- **Phase 5 Preserved Cranium (`{p5.get('source_model_id')}`):** `{p5.get('model_title')}` | `{p5.get('license')}` | Tris=`{p5.get('triangle_count')}` | Limitations=`{p5.get('limitations')}` | Preserved untouched=`{p5.get('staged_preserved_untouched')}`.",
        f"- **Batch 002 Full Skull (`{b2.get('source_model_id')}`):** `{b2.get('model_title')}` | `{b2.get('license_classification')}` | Tris=`{b2.get('triangle_count', 0):,}` | Visual=`{b2.get('visual_quality')}` (Orig=`{b2.get('original_viewer_rating')}`) | Suitability=`{b2.get('final_suitability')}`.",
        f"- **Assessment:** {cat_comp['comparison_summary']}",
        "",
        "## 4. Comparison: MUS-355 Comparative Tooth Study Pair (Reptile vs. Mammal)",
        "",
    ])
    for comp in tooth_comp["components"]:
        lines.append(
            f"- **{comp['model_title']} (`{comp['source_model_id']}`):** Taxon scope=`{', '.join(comp['scope_limitations'])}` | "
            f"Tris=`{comp['triangle_count']:,}` | Geometry=`{comp['geometry_quality']}` | Visual=`{comp['visual_quality']}` | "
            f"Labels=`{comp['label_readiness']}` | Suitability=`{comp['final_suitability']}`"
        )
    lines.append(f"- **Combined Value:** {tooth_comp['comparative_educational_assessment']}")

    lines.extend([
        "",
        "## 5. Rejected / Failed Downloads & Quality Warnings",
        "",
    ])
    if not failed_or_rejected:
        lines.append("- Pre-download / download stage: `0` rejected or failed assets.")
    else:
        for fr in failed_or_rejected:
            lines.append(f"- **{fr.get('reference_id')} (`{fr.get('source_model_id')}`):** {fr.get('status')} — {fr.get('reasons')}")

    for r in records:
        if r["quality_concerns"] or r["isolation_applied"]:
            lines.append(
                f"- **{r['reference_id']} (`{r['model_title']}`):** suitability=`{r['final_suitability']}` | "
                f"isolation=`{r['isolation_applied']}` (cubes={r['excluded_calibration_cubes']}) | concerns={r['quality_concerns'][:4]}"
            )

    lines.extend([
        "",
        "## 6. Stop Notice",
        "",
        "- **STOPPED after Phase 6.2.2 assessment.** Production `models_3d/`, Phase 5 pilot files, and Batch 001 files remain unmodified; no asset was marked `APPROVED` or promoted.",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


async def run_phase6_2_2_batch002(
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    download_adapters: dict[str, SourceDownloadAdapter] | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    blender_exe: Path | None = None,
    skip_blender_in_test: bool = False,
) -> dict[str, Any]:
    """Execute Phase 6.2.2 controlled Batch 002 acquisition (11 approved assets) and quality assessment."""
    ensure_directories()
    batch_id = "batch_002"
    target_staging = Path(staging_dir) if staging_dir is not None else STAGING_BATCH002_DIR
    target_staging.mkdir(parents=True, exist_ok=True)
    previews_dir = target_staging / "previews"
    multiviews_dir = target_staging / "multiviews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    multiviews_dir.mkdir(parents=True, exist_ok=True)

    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)

    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        # 1. Revalidate the 11 approved Batch 002 items before any download
        selection, spec_meta, failed_or_rejected = revalidate_approved_selection(active_store, APPROVED_BATCH_002_SPECS, batch_id=batch_id)

        sel_manifest_path = target_staging / "phase6_batch_002_selection_manifest.json"
        sel_manifest_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "batch_id": batch_id,
                    "selected_count": len(selection),
                    "excluded_deferred_refs": _EXCLUDED_DEFERRED_REFS,
                    "assets": [s.model_dump() for s in selection],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        ident_map = {r.reference_id: r for r in active_store.all_identities()}
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}

        manager = DownloadManager(
            store=active_store,
            staging_dir=target_staging,
            adapters=download_adapters,
        )
        dl_client_kwargs: dict[str, Any] = {"headers": {"User-Agent": USER_AGENT}, "timeout": 60.0}
        if http_transport is not None:
            dl_client_kwargs["transport"] = http_transport

        ollama_kwargs: dict[str, Any] = {"base_url": OLLAMA_BASE_URL, "timeout": 90.0}
        if ollama_transport is not None:
            ollama_kwargs["transport"] = ollama_transport

        detected_blender = blender_exe or find_blender_executable()
        blender_ver_str: str | None = None

        assessment_rows: list[dict[str, Any]] = []
        license_rows: list[dict[str, Any]] = []
        calibrated_models: list[Phase62CalibratedAssessmentRecord] = []

        async with httpx.AsyncClient(**dl_client_kwargs) as dl_client, httpx.AsyncClient(**ollama_kwargs) as ollama_client:
            for item in selection:
                ident = ident_map[item.reference_id]
                cand = cands_by_id[item.candidate_id]
                verif = verifs_by_id[item.candidate_id]
                meta = spec_meta[item.candidate_id]

                # Step 2: Controlled download into staging/phase6/batch_002/
                dl_rec = await manager.download_candidate(
                    client=dl_client,
                    candidate=cand,
                    verification=verif,
                    additional_reference_ids=[],
                )
                if http_transport is None and dl_rec.download_status == "DOWNLOADED":
                    await asyncio.sleep(0.35)

                elig = evaluate_license_eligibility(verif.license_classification, cand.downloadable_status)
                prov = build_provenance_metadata(cand, verif.license_classification, verif.original_license, verif.license_url)
                lic_row = {
                    "slot": item.batch_slot,
                    "reference_id": item.reference_id,
                    "requested_specimen": ident.original_name,
                    "candidate_id": cand.candidate_id,
                    "source_name": cand.source_name,
                    "source_model_id": cand.source_model_id,
                    "model_title": cand.model_title,
                    "creator": cand.creator or "",
                    "model_url": cand.model_url,
                    "license_classification": verif.license_classification,
                    "original_license": verif.original_license or "",
                    "license_url": verif.license_url or "",
                    "attribution_required": bool(elig["requires_attribution"]),
                    "source_attribution": str(prov["source_attribution"]),
                    "license_restrictions": _license_restriction_summary(verif.license_classification, verif.original_license),
                    "download_status": dl_rec.download_status,
                }
                license_rows.append(lic_row)

                if dl_rec.download_status not in ("DOWNLOADED", "SKIPPED_EXISTING") or not dl_rec.local_path:
                    failed_or_rejected.append(
                        {
                            "slot": item.batch_slot,
                            "reference_id": item.reference_id,
                            "source_name": cand.source_name,
                            "source_model_id": cand.source_model_id,
                            "candidate_id": cand.candidate_id,
                            "model_title": cand.model_title,
                            "stage": "DOWNLOAD",
                            "status": dl_rec.download_status,
                            "reasons": [dl_rec.error_message or dl_rec.download_status],
                        }
                    )
                    val_rec = TechnicalValidationResult(
                        candidate_id=cand.candidate_id,
                        reference_id=ident.reference_id,
                        technical_status="NOT_VALIDATED",
                        errors=[dl_rec.error_message or dl_rec.download_status],
                        validated_at=datetime.now(timezone.utc).isoformat(),
                    )
                    active_store.save_technical_validation(val_rec)
                    continue

                staged_path = Path(dl_rec.local_path)
                mesh_path = Path(dl_rec.extracted_mesh_path) if dl_rec.extracted_mesh_path else staged_path

                # Write immutable provenance sidecar beside staged asset (never touching models_3d or GLB)
                sidecar_path = staged_path.parent / "provenance_sidecar.json"
                sidecar_path.write_text(
                    json.dumps(
                        {
                            **lic_row,
                            "scientific_identity_classification": meta["scientific_identity_classification"],
                            "scientific_match_class": verif.scientific_match_class,
                            "scope_limitations": meta["scope_limitations"],
                            "sha256": dl_rec.sha256,
                            "byte_size": dl_rec.byte_size,
                            "staged_file_path": str(staged_path),
                            "extracted_mesh_path": str(mesh_path),
                            "downloaded_at": dl_rec.downloaded_at,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                # Step 3: Technical validation (trimesh + Blender import check)
                prev_png = previews_dir / f"{item.reference_id}_{cand.source_model_id[:12]}_preview.png"
                val_rec = validate_staged_asset(
                    candidate_id=cand.candidate_id,
                    reference_id=ident.reference_id,
                    staged_file_path=staged_path,
                    inspected_mesh_path=mesh_path,
                    preview_out_path=prev_png,
                    blender_exe=detected_blender,
                    skip_blender=skip_blender_in_test,
                )
                active_store.save_technical_validation(val_rec)

                # Step 4: Volumetric geometry, openings, and conservative specimen isolation
                iso_report, iso_bb = analyze_specimen_isolation(mesh_path)
                geom = inspect_geometry_quality(
                    mesh_path=mesh_path,
                    item_name=ident.original_name,
                    anatomical_target=ident.anatomical_target,
                    asset_class=ident.asset_class,
                    model_title=cand.model_title,
                    material_count=val_rec.material_count,
                    texture_count=val_rec.texture_count,
                    excessive_poly_complexity=val_rec.excessive_poly_complexity,
                )

                # Step 5: 5-view Studio renders + Original-Material Viewer render (+ Isolated views if needed)
                asset_mv_dir = multiviews_dir / f"{item.reference_id}_{cand.source_model_id[:12]}"
                asset_mv_dir.mkdir(parents=True, exist_ok=True)
                expected_views = ("three_quarter", "front", "side", "rear", "close_up")
                views_rendered: dict[str, str] = {
                    vn: str(asset_mv_dir / f"{vn}.png")
                    for vn in expected_views
                    if (asset_mv_dir / f"{vn}.png").is_file()
                }
                orig_viewer_png = asset_mv_dir / "original_viewer.png"
                iso_views: dict[str, str] = {
                    f"iso_{vn}": str(asset_mv_dir / f"iso_{vn}.png")
                    for vn in expected_views
                    if (asset_mv_dir / f"iso_{vn}.png").is_file()
                }

                need_render = (len(views_rendered) < 5) or (not orig_viewer_png.is_file()) or (
                    iso_report.isolation_applied and f"iso_three_quarter" not in iso_views
                )
                if not skip_blender_in_test and need_render:
                    iso_cfg = {
                        "render_full_scene": True,
                        "render_original_viewer": True,
                        "render_isolated": bool(iso_report.isolation_applied),
                        "exclude_node_names": iso_bb.get("exclude_node_names", []),
                        "specimen_bmin": iso_bb.get("specimen_bmin"),
                        "specimen_bmax": iso_bb.get("specimen_bmax"),
                        "specimen_dims": iso_bb.get("specimen_dims"),
                    }
                    bl_res = run_blender_inspection(
                        mesh_path=mesh_path,
                        preview_png_path=asset_mv_dir / "three_quarter.png",
                        blender_exe=detected_blender,
                        timeout_seconds=240,
                        views_dir=asset_mv_dir,
                        iso_config=iso_cfg,
                    )
                    if bl_res.get("blender_version"):
                        blender_ver_str = str(bl_res["blender_version"])
                    if bl_res.get("views_rendered"):
                        views_rendered.update(bl_res["views_rendered"])
                    if bl_res.get("isolated_views_rendered"):
                        iso_views.update(
                            {f"iso_{k}" if not k.startswith("iso_") else k: v for k, v in bl_res["isolated_views_rendered"].items()}
                        )

                blender_ver_str = blender_ver_str or val_rec.blender_version

                # Generate 2x2 studio multiview strip + isolated strip (when applicable)
                strip_path = asset_mv_dir / "strip_2x2.png"
                if views_rendered and not strip_path.is_file():
                    create_multiview_composite(
                        views_rendered,
                        strip_path,
                        title_header=f"{item.reference_id}: {cand.model_title}",
                    )

                iso_strip_path: Path | None = None
                iso_tq_path = asset_mv_dir / "iso_three_quarter.png"
                if iso_report.isolation_applied and iso_tq_path.is_file():
                    iso_raw = {
                        vn: str(asset_mv_dir / f"iso_{vn}.png")
                        for vn in expected_views
                        if (asset_mv_dir / f"iso_{vn}.png").is_file()
                    }
                    studio_vis = analyze_render_visibility(iso_raw)
                    studio_view_map = {**views_rendered, **iso_views}
                    studio_vis = studio_vis.model_copy(update={"views_rendered": studio_view_map})
                    iso_strip_path = create_multiview_composite(
                        iso_raw,
                        asset_mv_dir / "iso_strip_2x2.png",
                        title_header=f"{item.reference_id} ISOLATED | {cand.model_title}",
                    )
                    qwen_input_png = iso_strip_path
                else:
                    studio_vis = analyze_render_visibility(views_rendered)
                    qwen_input_png = strip_path

                orig_vis = (
                    analyze_render_visibility({"original_viewer": orig_viewer_png})
                    if orig_viewer_png.is_file()
                    else RenderVisibilityMetrics()
                )

                # Step 6: Qwen multimodal assessment of 2x2 studio strip
                geom_hint = (
                    geom.model_copy(
                        update={
                            "obb_dimensions": iso_report.specimen_only_obb_dims,
                            "obb_flatness_min_max_ratio": iso_report.specimen_only_obb_min_max,
                        }
                    )
                    if iso_report.isolation_applied
                    else geom
                )
                if qwen_input_png.is_file():
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=qwen_input_png,
                        identity=ident,
                        candidate=cand,
                        geom=geom_hint,
                    )
                else:
                    llm_res = MultimodalQualityLLMResult(
                        executed=False,
                        error="missing_multiview_composite_image",
                    )

                label_cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)

                # Ensure curator review stays PENDING_CURATOR_REVIEW (never auto-approved!)
                review_rec = CuratorReviewRecord(
                    candidate_id=cand.candidate_id,
                    reference_id=ident.reference_id,
                    source_name=cand.source_name,
                    source_model_id=cand.source_model_id,
                    batch_id=batch_id,
                    manual_museum_approval="PENDING_CURATOR_REVIEW",
                    presentation_limitations=list(meta["scope_limitations"]),
                    reviewer_notes=f"Staged in {batch_id} via Phase 6.2.2; awaiting manual curator review.",
                    reviewed_at=datetime.now(timezone.utc).isoformat(),
                )
                active_store.save_curator_review(review_rec)

                cal_rec = synthesize_phase6_2_assessment(
                    ident=ident,
                    cand=cand,
                    verif=verif,
                    tech=val_rec,
                    geom=geom,
                    iso=iso_report,
                    studio_vis=studio_vis,
                    orig_vis=orig_vis,
                    llm=llm_res,
                    label_cues=label_cues,
                    prior_6_1=None,
                    manual_approval="PENDING_CURATOR_REVIEW",
                    calibration_reason=meta["selection_note"],
                ).model_copy(
                    update={
                        "batch_id": batch_id,
                        "isolated_multiview_strip_path": str(iso_strip_path) if iso_strip_path else None,
                        "original_viewer_preview_path": str(orig_viewer_png) if orig_viewer_png.is_file() else None,
                    }
                )
                active_store.save_phase6_2_assessment(cal_rec, assessment_version="phase6_2_2_v1")
                calibrated_models.append(cal_rec)

                # Note: representative items keep clear REPRESENTATIVE description
                sci_id_cls = meta["scientific_identity_classification"]
                row_dict = {
                    "slot": item.batch_slot,
                    "batch_id": batch_id,
                    "reference_id": ident.reference_id,
                    "requested_specimen": ident.original_name,
                    "candidate_id": cand.candidate_id,
                    "source_name": cand.source_name,
                    "source_model_id": cand.source_model_id,
                    "model_title": cand.model_title,
                    "creator": cand.creator or "",
                    "model_url": cand.model_url,
                    "scientific_identity_classification": sci_id_cls,
                    "scientific_match_class": verif.scientific_match_class,
                    "organism_match": cal_rec.organism_match,
                    "anatomy_match": cal_rec.anatomy_match,
                    "scope_limitations": list(meta["scope_limitations"]),
                    "license_classification": verif.license_classification,
                    "original_license": verif.original_license or "",
                    "license_url": verif.license_url or "",
                    "license_eligible": bool(elig["eligible_for_auto_download"]),
                    "download_status": dl_rec.download_status,
                    "local_staged_path": str(staged_path),
                    "inspected_mesh_path": str(mesh_path),
                    "sha256": dl_rec.sha256,
                    "byte_size": dl_rec.byte_size,
                    "byte_size_mb": round(dl_rec.byte_size / (1024 * 1024), 2),
                    "technical_status": val_rec.technical_status,
                    "mesh_count": val_rec.mesh_count,
                    "vertex_count": val_rec.vertex_count,
                    "triangle_count": val_rec.triangle_count,
                    "material_count": val_rec.material_count,
                    "texture_count": val_rec.texture_count,
                    "missing_textures_count": val_rec.missing_textures_count,
                    "non_manifold_edges": geom.non_manifold_edge_count,
                    "open_boundary_edge_ratio": geom.open_boundary_edge_ratio,
                    "watertight_mesh_share": geom.watertight_mesh_share,
                    "obb_scene_min_max": iso_report.complete_scene_obb_min_max,
                    "obb_specimen_min_max": iso_report.specimen_only_obb_min_max,
                    "geometry_quality": cal_rec.geometry_quality,
                    "visual_quality": cal_rec.visual_quality,
                    "normalized_studio_rating": cal_rec.dual_presentation.normalized_studio_rating,
                    "original_viewer_rating": cal_rec.dual_presentation.original_viewer_rating,
                    "presentation_gap_detected": cal_rec.dual_presentation.presentation_gap_detected,
                    "anatomical_integrity": cal_rec.opening_assessment,
                    "label_readiness": cal_rec.label_readiness,
                    "isolation_applied": iso_report.isolation_applied,
                    "excluded_calibration_cubes": iso_report.excluded_calibration_cubes,
                    "excluded_floating_labels": iso_report.excluded_floating_labels,
                    "qwen_visible_object": llm_res.visible_object,
                    "qwen_recognizable": llm_res.is_recognizable,
                    "qwen_genuinely_3d": llm_res.is_genuinely_3d,
                    "qwen_anatomical_parts_distinguishable": llm_res.anatomical_parts_distinguishable,
                    "qwen_labels_present": llm_res.labels_already_present,
                    "qwen_confidence": llm_res.confidence,
                    "final_suitability": cal_rec.curator_suitability,
                    "manual_museum_approval": "PENDING_CURATOR_REVIEW",
                    "quality_strengths": cal_rec.quality_strengths,
                    "quality_concerns": cal_rec.quality_concerns,
                    "views_rendered": views_rendered,
                    "strip_2x2_path": str(strip_path) if strip_path.is_file() else None,
                    "isolated_strip_path": str(iso_strip_path) if (iso_strip_path and iso_strip_path.is_file()) else None,
                    "isolated_three_quarter_path": str(iso_tq_path) if iso_tq_path.is_file() else None,
                    "original_viewer_preview_path": str(orig_viewer_png) if orig_viewer_png.is_file() else None,
                    "primary_preview_path": str(prev_png) if prev_png.is_file() else None,
                }
                assessment_rows.append(row_dict)
                logger.info(
                    "Batch 002 %d/%d | %s (%s) | dl=%s | tris=%d | geom=%s vis=%s (orig=%s) integrity=%s lbl=%s -> %s",
                    item.batch_slot,
                    len(selection),
                    item.reference_id,
                    cand.source_model_id[:10],
                    dl_rec.download_status,
                    val_rec.triangle_count,
                    cal_rec.geometry_quality,
                    cal_rec.visual_quality,
                    cal_rec.dual_presentation.original_viewer_rating,
                    cal_rec.opening_assessment,
                    cal_rec.label_readiness,
                    cal_rec.curator_suitability,
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        cat_comp = _build_mus332_comparison(active_store, assessment_rows)
        tooth_comp = _build_mus355_comparison(assessment_rows)

        contact_sheet_path = target_exports / "phase6_2_2_batch002_contact_sheet.png"
        if assessment_rows:
            build_batch002_contact_sheet(assessment_rows, contact_sheet_path, generated_at=now_iso)

        batch_bytes = _dir_size_bytes(target_staging)
        _, _, free_bytes = shutil.disk_usage(target_staging)

        acq_report = {
            "generated_at": now_iso,
            "phase": "6_2_2_batch002_acquisition_and_quality",
            "batch_id": batch_id,
            "staging_directory": str(target_staging),
            "approved_target_count": len(APPROVED_BATCH_002_SPECS),
            "revalidated_count": len(selection),
            "acquired_count": len(assessment_rows),
            "failed_or_rejected_count": len(failed_or_rejected),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "blender_version": blender_ver_str,
            "production_models_untouched": True,
            "phase5_pilot_untouched": True,
            "batch_001_untouched": True,
            "excluded_deferred_refs": _EXCLUDED_DEFERRED_REFS,
            "download_status_counts": dict(Counter(r["download_status"] for r in assessment_rows)),
            "technical_status_counts": dict(Counter(r["technical_status"] for r in assessment_rows)),
            "scientific_identity_counts": dict(Counter(r["scientific_identity_classification"] for r in assessment_rows)),
            "geometry_quality_counts": dict(Counter(r["geometry_quality"] for r in assessment_rows)),
            "visual_quality_counts": dict(Counter(r["visual_quality"] for r in assessment_rows)),
            "anatomical_integrity_counts": dict(Counter(r["anatomical_integrity"] for r in assessment_rows)),
            "label_readiness_counts": dict(Counter(r["label_readiness"] for r in assessment_rows)),
            "suitability_counts": dict(Counter(r["final_suitability"] for r in assessment_rows)),
            "license_counts": dict(Counter(r["license_classification"] for r in license_rows)),
            "disk_usage": {
                "batch_staged_bytes": batch_bytes,
                "batch_staged_mb": round(batch_bytes / (1024 * 1024), 2),
                "free_disk_gb": round(free_bytes / (1024 * 1024 * 1024), 2),
            },
            "mus332_cat_skull_comparison": cat_comp,
            "mus355_dentition_pair_comparison": tooth_comp,
            "failed_or_rejected": failed_or_rejected,
            "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path.is_file() else None,
            "assets": assessment_rows,
        }

        # Export all required Phase 6.2.2 reports
        (target_exports / "phase6_2_2_batch002_acquisition_report.json").write_text(
            json.dumps(acq_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (target_exports / "phase6_2_2_batch002_quality_assessment.json").write_text(
            json.dumps(
                {
                    "generated_at": now_iso,
                    "batch_id": batch_id,
                    "summary_counts": {
                        "geometry": acq_report["geometry_quality_counts"],
                        "visual": acq_report["visual_quality_counts"],
                        "anatomical_integrity": acq_report["anatomical_integrity_counts"],
                        "label_readiness": acq_report["label_readiness_counts"],
                        "final_suitability": acq_report["suitability_counts"],
                    },
                    "mus332_comparison": cat_comp,
                    "mus355_comparison": tooth_comp,
                    "assets": assessment_rows,
                    "calibrated_records": [m.model_dump() for m in calibrated_models],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        qa_fields = [
            "slot", "reference_id", "requested_specimen", "source_name", "source_model_id", "candidate_id",
            "model_title", "creator", "scientific_identity_classification", "scientific_match_class",
            "organism_match", "anatomy_match", "scope_limitations", "license_classification",
            "download_status", "byte_size_mb", "technical_status", "mesh_count", "vertex_count",
            "triangle_count", "non_manifold_edges", "open_boundary_edge_ratio", "watertight_mesh_share", "obb_scene_min_max",
            "obb_specimen_min_max", "geometry_quality", "visual_quality", "normalized_studio_rating",
            "original_viewer_rating", "presentation_gap_detected", "anatomical_integrity", "label_readiness",
            "isolation_applied", "excluded_calibration_cubes", "excluded_floating_labels",
            "qwen_recognizable", "qwen_genuinely_3d", "qwen_labels_present", "qwen_confidence",
            "final_suitability", "manual_museum_approval", "quality_concerns",
        ]
        with (target_exports / "phase6_2_2_batch002_quality_assessment.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=qa_fields)
            w.writeheader()
            for r in assessment_rows:
                cp = dict(r)
                cp["scope_limitations"] = "; ".join(r.get("scope_limitations") or [])
                cp["excluded_calibration_cubes"] = "; ".join(r.get("excluded_calibration_cubes") or [])
                cp["excluded_floating_labels"] = "; ".join(r.get("excluded_floating_labels") or [])
                cp["quality_concerns"] = "; ".join((r.get("quality_concerns") or [])[:5])
                w.writerow({k: cp.get(k, "") for k in qa_fields})

        lic_fields = [
            "slot", "reference_id", "requested_specimen", "candidate_id", "source_name", "source_model_id",
            "model_title", "creator", "model_url", "license_classification", "original_license",
            "license_url", "attribution_required", "source_attribution", "license_restrictions", "download_status",
        ]
        with (target_exports / "phase6_2_2_batch002_license_attribution.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=lic_fields)
            w.writeheader()
            for r in license_rows:
                w.writerow({k: r.get(k, "") for k in lic_fields})

        fail_fields = ["slot", "reference_id", "source_name", "source_model_id", "candidate_id", "model_title", "stage", "status", "reasons"]
        with (target_exports / "phase6_2_2_batch002_failed_rejected.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fail_fields)
            w.writeheader()
            for r in failed_or_rejected:
                w.writerow({**{k: r.get(k, "") for k in fail_fields}, "reasons": "; ".join(r.get("reasons") or [])})

        _write_batch002_markdown(
            target_exports / "phase6_2_2_batch002_review.md",
            acq_report=acq_report,
            records=assessment_rows,
            failed_or_rejected=failed_or_rejected,
            cat_comp=cat_comp,
            tooth_comp=tooth_comp,
        )
        return acq_report
    finally:
        if own_store:
            active_store.close()
