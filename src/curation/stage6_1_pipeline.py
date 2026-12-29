"""Phase 6.1 reassessment pipeline: 5-view Blender renders, geometry defect detection & Qwen Vision audit."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from src.config import EXPORTS_DIR, OLLAMA_BASE_URL, ensure_directories
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.quality_assessor import (
    create_multiview_composite,
    extract_educational_label_cues,
    run_qwen_multiview_quality_check,
    synthesize_quality_classifications,
)
from src.curation.quality_models import MuseumQualityAssessmentRecord
from src.curation.stage6_models import BatchSelectionEntry
from src.curation.stage6_pipeline import STAGING_PHASE6_DIR
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, run_blender_inspection

logger = logging.getLogger("phase6_1_quality")

_SUITABILITY_COLORS: dict[str, tuple[int, int, int]] = {
    "MUSEUM_READY_CANDIDATE": (36, 130, 72),
    "NEEDS_OPTIMIZATION": (196, 118, 22),
    "NEEDS_MANUAL_REVIEW": (52, 108, 176),
    "REJECT": (184, 42, 42),
}


def build_phase6_1_contact_sheet(
    records: list[MuseumQualityAssessmentRecord],
    out_png: Path,
    batch_id: str,
    generated_at: str,
    cols: int = 5,
) -> Path:
    """Build 5x5 studio contact sheet pairing Three-Quarter + Side Profile + Quality Classification badges."""
    n = max(1, len(records))
    rows = max(1, math.ceil(n / cols))
    tile_w, tile_h = 500, 415
    img_h = 240
    half_w = (tile_w - 18) // 2
    pad = 16
    header_h = 98
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, canvas_w, header_h], fill=(22, 30, 44))
    suit_cnt = dict(Counter(r.curator_suitability for r in records))
    vis_cnt = dict(Counter(r.visual_quality for r in records))
    geom_cnt = dict(Counter(r.geometry_quality for r in records))
    lbl_cnt = dict(Counter(r.label_readiness for r in records))

    draw.text(
        (24, 14),
        f"Phase 6.1 Museum-Grade Quality Reassessment Contact Sheet ({batch_id}, {len(records)} Assets)",
        fill=(255, 255, 255),
        font=font,
    )
    draw.text(
        (24, 38),
        f"Suitability: {suit_cnt} | Visual: {vis_cnt}",
        fill=(196, 214, 232),
        font=font,
    )
    draw.text(
        (24, 60),
        f"Geometry: {geom_cnt} | Labels: {lbl_cnt} | Generated: {generated_at}",
        fill=(165, 186, 210),
        font=font,
    )

    for idx, r in enumerate(records):
        row_i = idx // cols
        col_i = idx % cols
        x0 = pad + col_i * (tile_w + pad)
        y0 = header_h + pad + row_i * (tile_h + pad)

        border_col = _SUITABILITY_COLORS.get(r.curator_suitability, (90, 100, 110))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=border_col, width=3)

        # Left sub-image: Three-Quarter | Right sub-image: Side Profile (flatness check!)
        views = r.render_visibility.views_rendered
        tq_path = views.get("three_quarter")
        side_path = views.get("side")

        for sub_idx, (lbl, p_str) in enumerate((("3/4 VIEW", tq_path), ("SIDE VIEW", side_path))):
            sx = x0 + 6 + sub_idx * (half_w + 6)
            sy = y0 + 6
            if p_str and Path(p_str).is_file():
                try:
                    with Image.open(p_str) as im:
                        thumb = im.convert("RGB")
                        thumb.thumbnail((half_w, img_h - 6))
                        px = sx + (half_w - thumb.width) // 2
                        py = sy + (img_h - 6 - thumb.height) // 2
                        canvas.paste(thumb, (px, py))
                except Exception:
                    draw.rectangle([sx, sy, sx + half_w, sy + img_h - 6], fill=(225, 228, 232))
            else:
                draw.rectangle([sx, sy, sx + half_w, sy + img_h - 6], fill=(235, 225, 225))
            draw.rectangle([sx + 4, sy + 4, sx + 74, sy + 20], fill=(24, 28, 36))
            draw.text((sx + 8, sy + 6), lbl, fill=(240, 244, 248), font=font)

        # Badge strip + details
        cap_y = y0 + img_h + 4
        draw.rectangle([x0 + 3, cap_y, x0 + tile_w - 3, cap_y + 22], fill=border_col)
        draw.text(
            (x0 + 10, cap_y + 5),
            f"#{idx + 1:02d} {r.reference_id} | {r.curator_suitability} ({r.scientific_match_class})",
            fill=(255, 255, 255),
            font=font,
        )

        y_txt = cap_y + 28
        draw.text((x0 + 10, y_txt), f"{r.item_name[:22]} -> {r.model_title[:36]}", fill=(20, 28, 38), font=font)
        draw.text(
            (x0 + 10, y_txt + 20),
            f"Visual={r.visual_quality} | Geom={r.geometry_quality} (OBB={r.geometry_metrics.obb_flatness_min_max_ratio:.2f})",
            fill=(45, 60, 78),
            font=font,
        )
        draw.text(
            (x0 + 10, y_txt + 40),
            f"Openings={r.opening_assessment} | Labels={r.label_readiness}",
            fill=(55, 72, 92),
            font=font,
        )
        draw.text(
            (x0 + 10, y_txt + 60),
            f"Org={r.organism_match} Anat={r.anatomy_match} | Lic={r.license_classification} | Tech={r.technical_status}",
            fill=(70, 82, 98),
            font=font,
        )
        flag_line = "; ".join((r.quality_concerns or ["no concerns"])[:2])[:66]
        draw.text((x0 + 10, y_txt + 80), f"Notes: {flag_line}", fill=border_col, font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _write_quality_review_markdown(
    out_path: Path,
    report: dict[str, Any],
    records: list[MuseumQualityAssessmentRecord],
) -> None:
    lines = [
        f"# Phase 6.1 Museum-Grade Quality Reassessment (`{report['batch_id']}`)",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Blender Version:** `{report.get('blender_version') or 'unavailable'}`",
        f"- **Runtime:** `{report['elapsed_seconds']}s`",
        "- **Original GLBs Preserved Without Modification/Redownload:** `True`",
        "",
        "## Independent Classification Counts",
        "",
        f"- **Curator Suitability:** `{report['curator_suitability_counts']}`",
        f"- **Visual Quality:** `{report['visual_quality_counts']}`",
        f"- **Geometry Quality:** `{report['geometry_quality_counts']}`",
        f"- **Opening Assessments:** `{report['opening_assessment_counts']}`",
        f"- **Label Readiness:** `{report['label_readiness_counts']}`",
        "",
        "## Complete Batch 001 Reassessment Matrix",
        "",
        "| Ref ID | Item | Model | Visual | Geometry | OBB min/max | Openings | Labels | Suitability | Concerns |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |",
    ]
    for r in records:
        concerns = "; ".join(r.quality_concerns[:3]) or "None"
        lines.append(
            f"| {r.reference_id} | {r.item_name} | {r.model_title[:30]} | `{r.visual_quality}` | "
            f"`{r.geometry_quality}` | {r.geometry_metrics.obb_flatness_min_max_ratio:.3f} | "
            f"`{r.opening_assessment}` | `{r.label_readiness}` | **`{r.curator_suitability}`** | {concerns} |"
        )

    lines.extend(["", "## Grouped Action Summary", ""])
    for bucket, heading in (
        ("MUSEUM_READY_CANDIDATE", "Suitable for Museum (`MUSEUM_READY_CANDIDATE`)"),
        ("NEEDS_OPTIMIZATION", "Requiring Optimization (`NEEDS_OPTIMIZATION`)"),
        ("NEEDS_MANUAL_REVIEW", "Requiring Anatomical / Visual Verification (`NEEDS_MANUAL_REVIEW`)"),
        ("REJECT", "Rejected as Visually or Geometrically Unsuitable (`REJECT`)"),
    ):
        items = [r for r in records if r.curator_suitability == bucket]
        lines.append(f"### {heading} — {len(items)}")
        if not items:
            lines.append("- None")
        for r in items:
            lines.append(
                f"- **{r.reference_id} (`{r.model_title}`):** Visual=`{r.visual_quality}`, "
                f"Geom=`{r.geometry_quality}`, Labels=`{r.label_readiness}` — "
                f"{'; '.join(r.quality_concerns[:3]) or 'Passed all museum visual & volumetric checks.'}"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


async def run_phase6_1_reassessment(
    batch_id: str = "batch_001",
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    blender_exe: Path | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    force_rerender: bool = False,
    skip_blender_in_test: bool = False,
) -> dict[str, Any]:
    """Reassess existing Batch 001 GLB models across 5 Blender views, trimesh geometry & Qwen Vision."""
    ensure_directories()
    target_staging = Path(staging_dir) if staging_dir is not None else (STAGING_PHASE6_DIR / batch_id)
    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)
    multiviews_root = target_staging / "multiviews"
    multiviews_root.mkdir(parents=True, exist_ok=True)

    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        sel_manifest_path = target_staging / f"phase6_{batch_id}_selection_manifest.json"
        if not sel_manifest_path.is_file():
            raise FileNotFoundError(f"Selection manifest missing: {sel_manifest_path}")
        sel_data = json.loads(sel_manifest_path.read_text(encoding="utf-8"))
        selection = [BatchSelectionEntry.model_validate(item) for item in sel_data.get("assets", [])]

        ident_map = {r.reference_id: r for r in active_store.all_identities()}
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}
        dl_by_id = {d.candidate_id: d for d in active_store.all_download_attempts()}
        tech_by_id = {t.candidate_id: t for t in active_store.all_technical_validations()}
        rev_by_id = {r.candidate_id: r for r in active_store.all_curator_reviews()}

        detected_blender = blender_exe or find_blender_executable()
        blender_ver_str: str | None = None
        client_kwargs: dict[str, Any] = {"base_url": OLLAMA_BASE_URL, "timeout": 90.0}
        if ollama_transport is not None:
            client_kwargs["transport"] = ollama_transport

        assessments: list[MuseumQualityAssessmentRecord] = []
        async with httpx.AsyncClient(**client_kwargs) as ollama_client:
            for item in selection:
                ident = ident_map[item.reference_id]
                cand = cands_by_id[item.candidate_id]
                verif = verifs_by_id[item.candidate_id]
                dl = dl_by_id.get(item.candidate_id)
                tech = tech_by_id.get(item.candidate_id)
                cur_rev = rev_by_id.get(item.candidate_id)

                if dl is None or not dl.local_path or tech is None:
                    raise RuntimeError(f"Missing staged download/validation record for {item.reference_id}")

                mesh_path = Path(dl.extracted_mesh_path or dl.local_path)
                asset_mv_dir = multiviews_root / f"{item.reference_id}_{cand.source_model_id[:12]}"
                asset_mv_dir.mkdir(parents=True, exist_ok=True)
                tq_preview = asset_mv_dir / "three_quarter.png"
                strip_png = asset_mv_dir / "strip_2x2.png"

                # 1. Standardized 5-view Blender renders (reused if already rendered unless force_rerender)
                expected_views = ("three_quarter", "front", "side", "rear", "close_up")
                existing_views = {
                    vn: str(asset_mv_dir / f"{vn}.png")
                    for vn in expected_views
                    if (asset_mv_dir / f"{vn}.png").is_file()
                }
                bl_extra: dict[str, Any] = {}
                if not skip_blender_in_test and (force_rerender or len(existing_views) < 5):
                    bl_res = run_blender_inspection(
                        mesh_path=mesh_path,
                        preview_png_path=tq_preview,
                        blender_exe=detected_blender,
                        timeout_seconds=240,
                        views_dir=asset_mv_dir,
                    )
                    if bl_res.get("blender_version"):
                        blender_ver_str = str(bl_res["blender_version"])
                    bl_extra = bl_res
                    views_rendered = bl_res.get("views_rendered") or existing_views
                else:
                    views_rendered = existing_views
                    blender_ver_str = blender_ver_str or tech.blender_version

                # 2. Stitch 2x2 studio strip for Qwen Vision
                strip_out = create_multiview_composite(
                    views_rendered,
                    strip_png,
                    title_header=f"{item.reference_id}: {item.item_name} | {cand.model_title}",
                )

                # 3. Deterministic volumetric geometry & render visibility analysis
                geom = inspect_geometry_quality(
                    mesh_path=mesh_path,
                    item_name=ident.original_name,
                    anatomical_target=ident.anatomical_target,
                    asset_class=ident.asset_class,
                    model_title=cand.model_title,
                    material_count=tech.material_count,
                    texture_count=tech.texture_count,
                    excessive_poly_complexity=tech.excessive_poly_complexity,
                )
                # Merge any Blender-discovered semantic names
                if bl_extra.get("semantic_object_names"):
                    merged_names = sorted(set(geom.semantic_node_names) | set(bl_extra["semantic_object_names"]))[:25]
                    geom = geom.model_copy(
                        update={
                            "semantic_node_names": merged_names,
                            "has_semantic_part_names": len(merged_names) > 0,
                        }
                    )

                vis = analyze_render_visibility(views_rendered)
                label_cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)

                # 4. Multimodal Qwen inspection across 4-view studio composite
                if strip_out and strip_out.is_file():
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=strip_out,
                        identity=ident,
                        candidate=cand,
                        geom=geom,
                        store=active_store,
                    )
                else:
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=strip_png,
                        identity=ident,
                        candidate=cand,
                        geom=geom,
                        store=active_store,
                    )

                rec = synthesize_quality_classifications(
                    ident=ident,
                    cand=cand,
                    verif=verif,
                    tech=tech,
                    geom=geom,
                    vis=vis,
                    llm=llm_res,
                    label_cues=label_cues,
                    manual_approval=cur_rev.manual_museum_approval if cur_rev else "PENDING_CURATOR_REVIEW",
                ).model_copy(
                    update={
                        "batch_id": batch_id,
                        "multiview_strip_path": str(strip_out) if strip_out else None,
                    }
                )
                active_store.save_quality_assessment(rec)
                assessments.append(rec)

                logger.info(
                    "Phase 6.1 %d/%d | %s (%s) | vis=%s geom=%s open=%s lbl=%s -> %s",
                    item.batch_slot,
                    len(selection),
                    item.reference_id,
                    cand.source_model_id[:10],
                    rec.visual_quality,
                    rec.geometry_quality,
                    rec.opening_assessment,
                    rec.label_readiness,
                    rec.curator_suitability,
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        contact_sheet_png = target_exports / "phase6_1_visual_contact_sheet.png"
        build_phase6_1_contact_sheet(
            records=assessments,
            out_png=contact_sheet_png,
            batch_id=batch_id,
            generated_at=now_iso,
        )

        # Export CSV
        csv_path = target_exports / "phase6_1_asset_assessment.csv"
        csv_fields = [
            "reference_id", "batch_id", "item_name", "candidate_id", "source_name", "source_model_id", "model_title",
            "scientific_match_class", "scientific_verification_status", "organism_match", "anatomy_match",
            "license_classification", "technical_status", "manual_museum_approval",
            "visual_quality", "geometry_quality", "opening_assessment", "label_readiness", "curator_suitability",
            "obb_flatness_min_max_ratio", "dominant_normal_planarity", "open_boundary_edge_ratio",
            "non_manifold_edge_count", "degenerate_face_ratio", "floating_label_suspected",
            "has_semantic_part_names", "mean_luminance", "luminance_contrast_std", "color_saturation_mean",
            "low_visibility_suspected", "llm_visible_object", "llm_is_genuinely_3d", "llm_is_recognizable",
            "llm_labels_already_present", "educational_label_cues", "quality_concerns", "multiview_strip_path",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=csv_fields)
            w.writeheader()
            for r in assessments:
                w.writerow(
                    {
                        "reference_id": r.reference_id,
                        "batch_id": r.batch_id,
                        "item_name": r.item_name,
                        "candidate_id": r.candidate_id,
                        "source_name": r.source_name,
                        "source_model_id": r.source_model_id,
                        "model_title": r.model_title,
                        "scientific_match_class": r.scientific_match_class,
                        "scientific_verification_status": r.scientific_verification_status,
                        "organism_match": r.organism_match,
                        "anatomy_match": r.anatomy_match,
                        "license_classification": r.license_classification,
                        "technical_status": r.technical_status,
                        "manual_museum_approval": r.manual_museum_approval,
                        "visual_quality": r.visual_quality,
                        "geometry_quality": r.geometry_quality,
                        "opening_assessment": r.opening_assessment,
                        "label_readiness": r.label_readiness,
                        "curator_suitability": r.curator_suitability,
                        "obb_flatness_min_max_ratio": r.geometry_metrics.obb_flatness_min_max_ratio,
                        "dominant_normal_planarity": r.geometry_metrics.dominant_normal_planarity,
                        "open_boundary_edge_ratio": r.geometry_metrics.open_boundary_edge_ratio,
                        "non_manifold_edge_count": r.geometry_metrics.non_manifold_edge_count,
                        "degenerate_face_ratio": r.geometry_metrics.degenerate_face_ratio,
                        "floating_label_suspected": r.geometry_metrics.floating_label_suspected,
                        "has_semantic_part_names": r.geometry_metrics.has_semantic_part_names,
                        "mean_luminance": r.render_visibility.mean_luminance,
                        "luminance_contrast_std": r.render_visibility.luminance_contrast_std,
                        "color_saturation_mean": r.render_visibility.color_saturation_mean,
                        "low_visibility_suspected": r.render_visibility.low_visibility_suspected,
                        "llm_visible_object": r.multimodal_review.visible_object,
                        "llm_is_genuinely_3d": r.multimodal_review.is_genuinely_3d,
                        "llm_is_recognizable": r.multimodal_review.is_recognizable,
                        "llm_labels_already_present": r.multimodal_review.labels_already_present,
                        "educational_label_cues": "; ".join(r.educational_label_cues),
                        "quality_concerns": "; ".join(r.quality_concerns),
                        "multiview_strip_path": r.multiview_strip_path or "",
                    }
                )

        report = {
            "generated_at": now_iso,
            "phase": "6_1_museum_quality_reassessment",
            "batch_id": batch_id,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "blender_version": blender_ver_str,
            "assets_assessed": len(assessments),
            "originals_unmodified": True,
            "visual_quality_counts": dict(Counter(r.visual_quality for r in assessments)),
            "geometry_quality_counts": dict(Counter(r.geometry_quality for r in assessments)),
            "opening_assessment_counts": dict(Counter(r.opening_assessment for r in assessments)),
            "label_readiness_counts": dict(Counter(r.label_readiness for r in assessments)),
            "curator_suitability_counts": dict(Counter(r.curator_suitability for r in assessments)),
            "contact_sheet_path": str(contact_sheet_png),
            "assets": [r.model_dump() for r in assessments],
        }
        (target_exports / "phase6_1_quality_audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_quality_review_markdown(target_exports / "phase6_1_quality_review.md", report, assessments)
        return report
    finally:
        if own_store:
            active_store.close()
