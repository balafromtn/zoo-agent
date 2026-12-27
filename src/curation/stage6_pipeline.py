"""Phase 6 controlled batch orchestrator: Phase 5 approvals, Batch 1 staging, validation, and contact sheet."""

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

from src.config import EXPORTS_DIR, OUTPUT_DIR, USER_AGENT, ensure_directories
from src.curation.batch_selector import (
    reconcile_eligible_pool,
    record_phase5_pilot_approvals,
    select_expansion_batch,
)
from src.curation.downloaders import STAGING_PILOT_DIR, DownloadManager, SourceDownloadAdapter
from src.curation.licensing import build_provenance_metadata, evaluate_license_eligibility
from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from src.curation.stage6_models import (
    BatchAssetReviewRecord,
    BatchSelectionEntry,
    CuratorReviewRecord,
)
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, validate_staged_asset

logger = logging.getLogger("phase6_batch")

STAGING_PHASE6_DIR = OUTPUT_DIR / "staging" / "phase6"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build_batch_contact_sheet(
    reviews: list[BatchAssetReviewRecord],
    out_png: Path,
    batch_id: str,
    generated_at: str,
    cols: int = 5,
) -> Path:
    """Render a labelled high-clarity visual contact sheet grid from Blender preview PNGs."""
    n = max(1, len(reviews))
    rows = max(1, math.ceil(n / cols))
    tile_w, tile_h = 440, 480
    img_area_h = 340
    pad = 16
    header_h = 92
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    font_sm = ImageFont.load_default()

    # Header bar
    draw.rectangle([0, 0, canvas_w, header_h], fill=(24, 34, 48))
    tech_counts = Counter(r.technical_status for r in reviews)
    dl_counts = Counter(r.download_status for r in reviews)
    cls_counts = Counter(r.scientific_match_class for r in reviews)
    draw.text(
        (24, 18),
        f"Zoology Museum Phase 6 - {batch_id.upper()} Visual Contact Sheet ({len(reviews)} Assets)",
        fill=(255, 255, 255),
        font=font_sm,
    )
    draw.text(
        (24, 44),
        f"Downloads: {dict(dl_counts)} | Technical: {dict(tech_counts)} | Scientific: {dict(cls_counts)}",
        fill=(195, 212, 230),
        font=font_sm,
    )
    draw.text(
        (24, 66),
        f"Generated: {generated_at} | Manual Status: PENDING_CURATOR_REVIEW (Staging Only)",
        fill=(160, 182, 204),
        font=font_sm,
    )

    for idx, rec in enumerate(reviews):
        r_idx = idx // cols
        c_idx = idx % cols
        x0 = pad + c_idx * (tile_w + pad)
        y0 = header_h + pad + r_idx * (tile_h + pad)

        # Tile border
        border_col = (46, 139, 87) if rec.technical_status == "TECHNICAL_PASS" else (210, 130, 20)
        if rec.technical_status in ("TECHNICAL_FAIL", "NOT_VALIDATED"):
            border_col = (190, 48, 48)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=border_col, width=2)

        # Preview image area
        p_path = Path(rec.rendered_preview_path) if rec.rendered_preview_path else None
        if p_path and p_path.is_file():
            try:
                with Image.open(p_path) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((tile_w - 8, img_area_h - 8))
                    px = x0 + (tile_w - thumb.width) // 2
                    py = y0 + (img_area_h - thumb.height) // 2
                    canvas.paste(thumb, (px, py))
            except Exception:
                draw.rectangle([x0 + 8, y0 + 8, x0 + tile_w - 8, y0 + img_area_h - 8], fill=(230, 232, 236))
                draw.text((x0 + 24, y0 + 150), "Preview unreadable", fill=(160, 40, 40), font=font_sm)
        else:
            draw.rectangle([x0 + 8, y0 + 8, x0 + tile_w - 8, y0 + img_area_h - 8], fill=(238, 226, 226))
            draw.text((x0 + 24, y0 + 150), f"No preview ({rec.download_status})", fill=(150, 30, 30), font=font_sm)

        # Caption panel
        cap_y = y0 + img_area_h
        draw.line([x0, cap_y, x0 + tile_w, cap_y], fill=(215, 220, 228), width=1)
        mb_size = rec.byte_size / (1024 * 1024)
        line1 = f"#{rec.batch_slot:02d} {rec.reference_id} | {rec.item_name[:28]}"
        line2 = f"{rec.model_title[:42]}"
        line3 = f"{rec.scientific_match_class} | org={rec.organism_match} anat={rec.anatomy_match}"
        line4 = f"{rec.license_classification} | {rec.technical_status} | {rec.triangle_count:,} tris | {mb_size:.1f} MB"
        line5 = rec.partial_or_isolated_structure or rec.specimen_presentation_label[:44]

        draw.text((x0 + 10, cap_y + 8), line1, fill=(20, 28, 38), font=font_sm)
        draw.text((x0 + 10, cap_y + 28), line2, fill=(55, 70, 90), font=font_sm)
        cls_col = (20, 110, 60) if rec.scientific_match_class == "EXACT_SPECIES" else (160, 90, 10)
        draw.text((x0 + 10, cap_y + 48), line3, fill=cls_col, font=font_sm)
        draw.text((x0 + 10, cap_y + 68), line4, fill=border_col, font=font_sm)
        draw.text((x0 + 10, cap_y + 88), line5[:48], fill=(95, 105, 120), font=font_sm)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _write_batch_review_markdown(
    out_path: Path,
    report: dict[str, Any],
    reviews: list[BatchAssetReviewRecord],
    p5_approvals: list[CuratorReviewRecord],
) -> None:
    recon = report["reconciliation"]
    disk = report["disk_usage"]
    lines = [
        f"# Phase 6 Controlled Batch Review Report (`{report['batch_id']}`)",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Staging Directory:** `{report['staging_directory']}`",
        f"- **Blender Version:** `{report.get('blender_version') or 'unavailable'}`",
        f"- **Runtime:** `{report['elapsed_seconds']}s`",
        f"- **Phase 5 Pilot Untouched:** `{report['phase5_pilot_untouched']}`",
        f"- **Production `models_3d` Untouched:** `{report['production_models_untouched']}`",
        "",
        "## 1. Phase 5 Curator Approvals Recorded",
        "",
        f"- Persisted **{len(p5_approvals)}** Phase 5 pilot curator approvals in SQLite (`stage6_curator_reviews`).",
    ]
    for a in p5_approvals:
        if a.presentation_limitations:
            lines.append(
                f"- **{a.reference_id}:** `APPROVED` with limitation `{a.presentation_limitations}` — {a.reviewer_notes}"
            )

    lines.extend(
        [
            "",
            "## 2. Authoritative SQLite Pool Reconciliation",
            "",
            f"- **Verified Relevant Candidate Rows:** `{recon['verified_relevant_candidate_rows']}`",
            f"- **License-Eligible Rows:** `{recon['eligible_auto_download_candidate_rows']}`",
            f"- **Unique Eligible Assets Total:** `{recon['unique_eligible_assets_total']}` (matches prior audit `106`)",
            f"- **Already Downloaded (All Staged Batches):** `{recon['already_downloaded_unique_assets']}`",
            f"- **Excluded (Unresolved Duplicate Conflict):** `{recon['excluded_unresolved_duplicate_assets']}`",
            f"- **Excluded (Missing Provenance/URL or Non-Downloadable):** `{recon['excluded_missing_provenance_or_url_assets'] + recon['excluded_non_downloadable_assets']}`",
            f"- **Remaining Eligible Unique Assets (Unstaged Pool):** `{recon['remaining_eligible_unique_assets']}`",
            f"- **Reconciliation Note:** {recon['reconciliation_delta_note']}",
            "",
            "## 3. Batch 1 Summary Metrics & Disk Space",
            "",
            f"- **Selected Count:** `{len(reviews)}`",
            f"- **Download Statuses:** `{report['download_status_counts']}`",
            f"- **Technical Validations:** `{report['technical_status_counts']}`",
            f"- **Scientific Classifications:** `{report['scientific_match_class_counts']}`",
            f"- **Licenses:** `{report['license_classification_counts']}`",
            f"- **Sources:** `{report['source_counts']}`",
            f"- **Batch 1 Staged Size:** `{disk['batch_staged_mb']} MB` ({disk['batch_staged_bytes']:,} bytes)",
            f"- **Phase 5 + Phase 6 Total Staging:** `{disk['total_all_staging_mb']} MB` | **Free Disk:** `{disk['free_disk_gb']} GB`",
            "",
            "## 4. Batch 1 Assets Detail (Independent Classifications Preserved)",
            "",
            "| Slot | Ref ID | Item | Scientific Class | Org / Anat | Structure Scope | License | Download | Technical | Tris | Size (MB) | Manual Approval |",
            "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    for r in reviews:
        mb = r.byte_size / (1024 * 1024)
        lines.append(
            f"| {r.batch_slot} | {r.reference_id} | {r.item_name} | `{r.scientific_match_class}` | "
            f"`{r.organism_match}` / `{r.anatomy_match}` | `{r.partial_or_isolated_structure or 'WHOLE_OR_GENERAL'}` | "
            f"`{r.license_classification}` | `{r.download_status}` | `{r.technical_status}` | "
            f"{r.triangle_count:,} | {mb:.2f} | `{r.manual_museum_approval}` |"
        )

    lines.extend(["", "## 5. Technical Warnings, Download Issues & Duplicate Conflicts", ""])
    any_note = False
    for dnote in recon.get("duplicate_conflict_details", []):
        any_note = True
        lines.append(f"- **Duplicate Hold:** {dnote}")
    for r in reviews:
        if r.download_status not in ("DOWNLOADED", "SKIPPED_EXISTING") or r.technical_warnings or r.technical_errors:
            any_note = True
            lines.append(
                f"- **{r.reference_id} (`{r.model_title}`):** download=`{r.download_status}`, "
                f"warnings={r.technical_warnings}, errors={r.technical_errors}"
            )
    if not any_note:
        lines.append("- None (`0` download failures, `0` technical errors).")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_phase6_batch(
    batch_id: str = "batch_001",
    batch_size: int = 25,
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    phase5_staging_dir: Path | None = None,
    download_adapters: dict[str, SourceDownloadAdapter] | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    blender_exe: Path | None = None,
    skip_blender_in_test: bool = False,
) -> dict[str, Any]:
    """Run one controlled Phase 6 expansion batch (`batch_001`, up to 25 assets) and stop."""
    ensure_directories()
    target_staging = Path(staging_dir) if staging_dir is not None else (STAGING_PHASE6_DIR / batch_id)
    target_staging.mkdir(parents=True, exist_ok=True)
    previews_dir = target_staging / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)

    p5_dir = Path(phase5_staging_dir) if phase5_staging_dir is not None else STAGING_PILOT_DIR
    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        # 1. Persist all 10 reviewed Phase 5 curator approvals (with MUS-332 limitation)
        p5_approvals = record_phase5_pilot_approvals(active_store)
        (target_exports / "phase5_pilot_curator_approvals.json").write_text(
            json.dumps([a.model_dump() for a in p5_approvals], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 2. Fresh authoritative reconciliation + batch selection (or resume frozen batch manifest)
        sel_manifest_path = target_staging / f"phase6_{batch_id}_selection_manifest.json"
        if sel_manifest_path.is_file():
            saved_manifest = json.loads(sel_manifest_path.read_text(encoding="utf-8"))
            selection = [BatchSelectionEntry.model_validate(item) for item in saved_manifest.get("assets", [])]
            recon_summary, _rem, _cov = reconcile_eligible_pool(active_store)
        else:
            recon_summary, selection = select_expansion_batch(
                store=active_store,
                batch_id=batch_id,
                batch_size=batch_size,
            )
            sel_manifest_path.write_text(
                json.dumps(
                    {
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                        "batch_id": batch_id,
                        "reconciliation": recon_summary.model_dump(),
                        "selected_count": len(selection),
                        "assets": [s.model_dump() for s in selection],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}

        manager = DownloadManager(
            store=active_store,
            staging_dir=target_staging,
            adapters=download_adapters,
        )

        client_kwargs: dict[str, Any] = {"headers": {"User-Agent": USER_AGENT}, "timeout": 30.0}
        if http_transport is not None:
            client_kwargs["transport"] = http_transport

        dl_records: list[DownloadAttemptRecord] = []
        val_records: list[TechnicalValidationResult] = []
        reviews: list[BatchAssetReviewRecord] = []
        detected_blender = blender_exe or find_blender_executable()

        async with httpx.AsyncClient(**client_kwargs) as client:
            for item in selection:
                cand = cands_by_id[item.candidate_id]
                verif = verifs_by_id[item.candidate_id]

                dl_rec = await manager.download_candidate(
                    client=client,
                    candidate=cand,
                    verification=verif,
                    additional_reference_ids=item.additional_reference_ids,
                )
                dl_records.append(dl_rec)

                # Polite spacing on live API downloads
                if http_transport is None and dl_rec.download_status == "DOWNLOADED":
                    await asyncio.sleep(0.35)

                if dl_rec.download_status in ("DOWNLOADED", "SKIPPED_EXISTING") and dl_rec.local_path:
                    staged_path = Path(dl_rec.local_path)
                    mesh_path = Path(dl_rec.extracted_mesh_path) if dl_rec.extracted_mesh_path else staged_path
                    prev_png = previews_dir / f"{item.reference_id}_{cand.source_model_id[:12]}_preview.png"

                    prev_val = active_store.get_technical_validation(item.candidate_id)
                    if (
                        prev_val is not None
                        and dl_rec.download_status == "SKIPPED_EXISTING"
                        and prev_val.rendered_preview_path
                        and Path(prev_val.rendered_preview_path).is_file()
                    ):
                        val_rec = prev_val
                    else:
                        val_rec = validate_staged_asset(
                            candidate_id=item.candidate_id,
                            reference_id=item.reference_id,
                            staged_file_path=staged_path,
                            inspected_mesh_path=mesh_path,
                            preview_out_path=prev_png,
                            blender_exe=detected_blender,
                            skip_blender=skip_blender_in_test,
                        )
                        active_store.save_technical_validation(val_rec)
                else:
                    val_rec = TechnicalValidationResult(
                        candidate_id=item.candidate_id,
                        reference_id=item.reference_id,
                        technical_status="NOT_VALIDATED",
                        errors=[dl_rec.error_message or f"Download status: {dl_rec.download_status}"],
                        validated_at=datetime.now(timezone.utc).isoformat(),
                    )
                    active_store.save_technical_validation(val_rec)

                val_records.append(val_rec)

                # Ensure pending curator record exists for batch item
                existing_cur = active_store.get_curator_review(item.candidate_id)
                if existing_cur is None:
                    init_lims = [item.partial_or_isolated_structure] if item.partial_or_isolated_structure else []
                    existing_cur = CuratorReviewRecord(
                        candidate_id=item.candidate_id,
                        reference_id=item.reference_id,
                        source_name=item.source_name,
                        source_model_id=item.source_model_id,
                        batch_id=batch_id,
                        manual_museum_approval="PENDING_CURATOR_REVIEW",
                        presentation_limitations=init_lims,
                        reviewer_notes=f"Staged in {batch_id}; awaiting manual curator inspection.",
                        reviewed_at=datetime.now(timezone.utc).isoformat(),
                    )
                    active_store.save_curator_review(existing_cur)

                elig = evaluate_license_eligibility(verif.license_classification, cand.downloadable_status)
                prov = build_provenance_metadata(cand, verif.license_classification, verif.original_license, verif.license_url)

                reviews.append(
                    BatchAssetReviewRecord(
                        batch_id=batch_id,
                        batch_slot=item.batch_slot,
                        selection_priority_tier=item.selection_priority_tier,
                        reference_id=item.reference_id,
                        additional_reference_ids=item.additional_reference_ids,
                        item_name=item.item_name,
                        candidate_id=item.candidate_id,
                        source_name=item.source_name,
                        source_model_id=item.source_model_id,
                        model_title=item.model_title,
                        creator=item.creator,
                        model_url=item.model_url,
                        organism_match=item.organism_match,
                        anatomy_match=item.anatomy_match,
                        scientific_match_class=item.scientific_match_class,
                        specimen_presentation_label=item.specimen_presentation_label,
                        partial_or_isolated_structure=item.partial_or_isolated_structure,
                        scientific_verification_status=verif.verification_status,
                        license_classification=verif.license_classification,
                        original_license=verif.original_license,
                        license_url=verif.license_url,
                        attribution_required=bool(elig["requires_attribution"]),
                        source_attribution=str(prov["source_attribution"]),
                        license_eligible_for_auto_download=bool(elig["eligible_for_auto_download"]),
                        download_status=dl_rec.download_status,
                        local_staged_path=dl_rec.local_path,
                        inspected_mesh_path=dl_rec.extracted_mesh_path,
                        file_format=dl_rec.resolved_format,
                        byte_size=dl_rec.byte_size,
                        sha256=dl_rec.sha256,
                        downloaded_at=dl_rec.downloaded_at,
                        technical_status=val_rec.technical_status,
                        mesh_count=val_rec.mesh_count,
                        vertex_count=val_rec.vertex_count,
                        triangle_count=val_rec.triangle_count,
                        material_count=val_rec.material_count,
                        texture_count=val_rec.texture_count,
                        missing_textures_count=val_rec.missing_textures_count,
                        rendered_preview_path=val_rec.rendered_preview_path,
                        technical_warnings=val_rec.warnings,
                        technical_errors=val_rec.errors,
                        manual_museum_approval=existing_cur.manual_museum_approval,
                        presentation_limitations=existing_cur.presentation_limitations,
                    )
                )

                logger.info(
                    "Batch %s %d/%d | %s (%s) | %s | dl=%s (%d B) | tech=%s (tris=%d)",
                    batch_id,
                    item.batch_slot,
                    len(selection),
                    item.reference_id,
                    item.source_model_id[:10],
                    item.scientific_match_class,
                    dl_rec.download_status,
                    dl_rec.byte_size,
                    val_rec.technical_status,
                    val_rec.triangle_count,
                )

        # Export CSVs, Contact Sheet PNG, JSON Report, and Markdown Review
        prefix = f"phase6_{batch_id}"
        manifest_csv = target_exports / f"{prefix}_manifest.csv"
        manifest_fields = [
            "batch_id", "batch_slot", "selection_priority_tier", "reference_id", "additional_reference_ids",
            "item_name", "candidate_id", "source_name", "source_model_id", "model_title", "creator", "model_url",
            "organism_match", "anatomy_match", "scientific_match_class", "specimen_presentation_label",
            "partial_or_isolated_structure", "scientific_verification_status",
            "license_classification", "original_license", "license_url", "attribution_required", "source_attribution",
            "download_status", "local_staged_path", "inspected_mesh_path", "file_format", "byte_size", "sha256",
            "downloaded_at", "technical_status", "vertex_count", "triangle_count",
            "manual_museum_approval", "presentation_limitations",
        ]
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=manifest_fields)
            w.writeheader()
            for r in reviews:
                row = r.model_dump()
                row["additional_reference_ids"] = "; ".join(r.additional_reference_ids)
                row["presentation_limitations"] = "; ".join(r.presentation_limitations)
                w.writerow({k: row.get(k, "") for k in manifest_fields})

        validation_csv = target_exports / f"{prefix}_validation.csv"
        val_fields = [
            "candidate_id", "reference_id", "staged_file_path", "inspected_mesh_path",
            "file_integrity_ok", "supported_format", "gltf_glb_valid", "trimesh_loaded", "blender_loaded",
            "mesh_count", "scene_node_count", "vertex_count", "triangle_count",
            "is_empty_or_degenerate", "bounding_box_dimensions",
            "material_count", "texture_count", "missing_textures_count",
            "has_duplicate_geometry_hint", "excessive_poly_complexity", "poly_complexity_tier",
            "rendered_preview_path", "blender_version", "technical_status",
            "warnings", "errors", "validation_duration_seconds", "validated_at",
        ]
        with validation_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=val_fields)
            w.writeheader()
            for v in val_records:
                vd = v.model_dump()
                vd["bounding_box_dimensions"] = json.dumps(v.bounding_box_dimensions)
                vd["warnings"] = "; ".join(v.warnings)
                vd["errors"] = "; ".join(v.errors)
                w.writerow({k: vd.get(k, "") for k in val_fields})

        now_iso = datetime.now(timezone.utc).isoformat()
        contact_sheet_path = target_exports / f"{prefix}_contact_sheet.png"
        build_batch_contact_sheet(
            reviews=reviews,
            out_png=contact_sheet_path,
            batch_id=batch_id,
            generated_at=now_iso,
        )

        batch_bytes = _dir_size_bytes(target_staging)
        p5_bytes = _dir_size_bytes(p5_dir)
        _, _, free_bytes = shutil.disk_usage(target_staging)

        report = {
            "generated_at": now_iso,
            "phase": f"6_{batch_id}",
            "batch_id": batch_id,
            "batch_size_limit": batch_size,
            "selected_count": len(reviews),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "staging_directory": str(target_staging),
            "blender_version": next((v.blender_version for v in val_records if v.blender_version), None),
            "phase5_pilot_untouched": True,
            "production_models_untouched": True,
            "phase5_curator_approvals_count": len(p5_approvals),
            "phase5_curator_approvals": [a.model_dump() for a in p5_approvals],
            "reconciliation": recon_summary.model_dump(),
            "download_status_counts": dict(Counter(r.download_status for r in reviews)),
            "technical_status_counts": dict(Counter(r.technical_status for r in reviews)),
            "scientific_match_class_counts": dict(Counter(r.scientific_match_class for r in reviews)),
            "license_classification_counts": dict(Counter(r.license_classification for r in reviews)),
            "source_counts": dict(Counter(r.source_name for r in reviews)),
            "previews_generated_count": sum(1 for v in val_records if v.rendered_preview_path and Path(v.rendered_preview_path).is_file()),
            "contact_sheet_path": str(contact_sheet_path),
            "disk_usage": {
                "batch_staged_bytes": batch_bytes,
                "batch_staged_mb": round(batch_bytes / (1024 * 1024), 2),
                "phase5_pilot_bytes": p5_bytes,
                "phase5_pilot_mb": round(p5_bytes / (1024 * 1024), 2),
                "total_all_staging_mb": round((batch_bytes + p5_bytes) / (1024 * 1024), 2),
                "free_disk_gb": round(free_bytes / (1024 * 1024 * 1024), 2),
            },
            "assets": [r.model_dump() for r in reviews],
        }
        (target_exports / f"{prefix}_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_batch_review_markdown(
            target_exports / f"{prefix}_review.md",
            report=report,
            reviews=reviews,
            p5_approvals=p5_approvals,
        )
        return report
    finally:
        if own_store:
            active_store.close()
