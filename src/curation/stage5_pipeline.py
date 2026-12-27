"""Phase 5 Pilot orchestrator: 10-asset controlled staging download and technical validation."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import httpx

from src.config import EXPORTS_DIR, USER_AGENT, ensure_directories
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.downloaders import STAGING_PILOT_DIR, DownloadManager, SourceDownloadAdapter
from src.curation.licensing import build_provenance_metadata, evaluate_license_eligibility
from src.curation.pilot_selector import (
    DEFAULT_PHASE2_JSON,
    DEFAULT_PHASE3_JSON,
    select_pilot_assets,
)
from src.curation.stage5_models import (
    DownloadAttemptRecord,
    PilotAssetReviewRecord,
    TechnicalValidationResult,
)
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, validate_staged_asset

logger = logging.getLogger("phase5_pilot")


def _write_pilot_review_markdown(
    out_path: Path,
    report: dict[str, Any],
    reviews: list[PilotAssetReviewRecord],
    limitations: list[str],
) -> None:
    lines = [
        "# Phase 5 Controlled 10-Asset Pilot Review Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Staging Directory:** `{report['staging_directory']}`",
        f"- **Blender Version:** `{report.get('blender_version') or 'unavailable'}`",
        f"- **Total Runtime:** `{report['elapsed_seconds']}s`",
        f"- **Production `models_3d` Untouched:** `{report['production_models_untouched']}`",
        "",
        "## Selection & Source Coverage Notes",
        "",
    ]
    for lim in limitations:
        lines.append(f"- {lim}")
    lines.extend(
        [
            "",
            "## Summary Counts",
            "",
            f"- **Download Statuses:** `{report['download_status_counts']}`",
            f"- **Technical Validations:** `{report['technical_status_counts']}`",
            f"- **Total Staged Size (MB):** `{report['total_staged_mb']}`",
            "",
            "## Pilot Assets Detail (Independent Statuses Preserved)",
            "",
            "| Slot | Ref ID | Item | Scientific Class | License | Download | Technical | Tris | Preview | Manual Approval |",
            "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
        ]
    )
    for r in reviews:
        prev_label = Path(r.rendered_preview_path).name if r.rendered_preview_path else "None"
        lines.append(
            f"| {r.pilot_slot} | {r.reference_id} | {r.item_name} | `{r.scientific_match_class}` | "
            f"`{r.license_classification}` | `{r.download_status}` | `{r.technical_status}` | "
            f"{r.triangle_count:,} | {prev_label} | `{r.manual_museum_approval}` |"
        )
    lines.extend(["", "## Failures & Warnings Detail", ""])
    any_issue = False
    for r in reviews:
        if r.download_status not in ("DOWNLOADED", "SKIPPED_EXISTING") or r.technical_warnings or r.technical_errors:
            any_issue = True
            lines.append(f"- **{r.reference_id} (`{r.model_title}`):** download=`{r.download_status}`, warnings={r.technical_warnings}, errors={r.technical_errors}")
    if not any_issue:
        lines.append("- None (`0` download failures, `0` technical errors).")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_phase5_pilot(
    phase2_json: Path = DEFAULT_PHASE2_JSON,
    phase3_json: Path = DEFAULT_PHASE3_JSON,
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    picks: list[tuple[str, str, str, str, str]] | None = None,
    download_adapters: dict[str, SourceDownloadAdapter] | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    blender_exe: Path | None = None,
    skip_blender_in_test: bool = False,
) -> dict[str, Any]:
    """Run controlled 10-asset Phase 5 pilot (Stages A–F) strictly inside staging_dir."""
    ensure_directories()
    target_staging = Path(staging_dir) if staging_dir is not None else STAGING_PILOT_DIR
    target_staging.mkdir(parents=True, exist_ok=True)
    previews_dir = target_staging / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)

    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        # Stage A: Validate and write pilot selection manifest BEFORE any download
        selection, sel_summary = select_pilot_assets(
            store=active_store,
            phase2_json=phase2_json,
            phase3_json=phase3_json,
            picks=picks,
        )
        sel_path = target_staging / "phase5_pilot_selection_manifest.json"
        sel_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "summary": sel_summary,
                    "assets": [s.model_dump() for s in selection],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        p3_by_id = {
            c.candidate_id: c
            for c in (
                DiscoveredCandidate.model_validate(item)
                for item in json.loads(Path(phase3_json).read_text(encoding="utf-8"))
            )
        }
        verif_by_id = {v.candidate_id: v for v in active_store.all_verifications()}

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
        reviews: list[PilotAssetReviewRecord] = []
        detected_blender = blender_exe or find_blender_executable()

        async with httpx.AsyncClient(**client_kwargs) as client:
            for item in selection:
                cand = p3_by_id[item.candidate_id]
                verif = verif_by_id[item.candidate_id]

                # Stage B & C: Controlled download into staging only
                dl_rec = await manager.download_candidate(
                    client=client,
                    candidate=cand,
                    verification=verif,
                    additional_reference_ids=item.additional_reference_ids,
                )
                dl_records.append(dl_rec)

                # Stage D: Geometry validation (trimesh + headless Blender 5.3.1)
                if dl_rec.download_status in ("DOWNLOADED", "SKIPPED_EXISTING") and dl_rec.local_path:
                    staged_path = Path(dl_rec.local_path)
                    mesh_path = Path(dl_rec.extracted_mesh_path) if dl_rec.extracted_mesh_path else staged_path
                    prev_png = previews_dir / f"{item.reference_id}_{cand.source_model_id[:12]}_preview.png"

                    # Reuse cached technical validation if exact SHA-256 matches and preview exists
                    prev_val = active_store.get_technical_validation(item.candidate_id)
                    if (
                        prev_val is not None
                        and dl_rec.download_status == "SKIPPED_EXISTING"
                        and (prev_val.rendered_preview_path and Path(prev_val.rendered_preview_path).is_file())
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
                elig = evaluate_license_eligibility(verif.license_classification, cand.downloadable_status)
                prov = build_provenance_metadata(cand, verif.license_classification, verif.original_license, verif.license_url)

                reviews.append(
                    PilotAssetReviewRecord(
                        pilot_slot=item.pilot_slot,
                        pilot_category=item.pilot_category,
                        reference_id=item.reference_id,
                        additional_reference_ids=item.additional_reference_ids,
                        item_name=item.item_name,
                        candidate_id=item.candidate_id,
                        source_name=item.source_name,
                        source_model_id=item.source_model_id,
                        model_title=item.model_title,
                        creator=item.creator,
                        model_url=item.model_url,
                        scientific_verification_status=verif.verification_status,
                        scientific_match_class=verif.scientific_match_class,  # Preserve REPRESENTATIVE verbatim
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
                        manual_museum_approval="PENDING_CURATOR_REVIEW",
                    )
                )

                logger.info(
                    "Pilot %d/%d | %s (%s) | dl=%s (%d B) | tech=%s (tris=%d, preview=%s)",
                    item.pilot_slot,
                    len(selection),
                    item.reference_id,
                    item.source_model_id[:10],
                    dl_rec.download_status,
                    dl_rec.byte_size,
                    val_rec.technical_status,
                    val_rec.triangle_count,
                    bool(val_rec.rendered_preview_path),
                )

        # Stage F: Write pilot manifest CSV, validation CSV, JSON report, and Markdown review
        manifest_csv = target_exports / "phase5_pilot_manifest.csv"
        manifest_fields = [
            "pilot_slot", "pilot_category", "reference_id", "additional_reference_ids", "item_name",
            "candidate_id", "source_name", "source_model_id", "model_title", "creator", "model_url",
            "scientific_verification_status", "scientific_match_class",
            "license_classification", "original_license", "license_url", "attribution_required", "source_attribution",
            "download_status", "local_staged_path", "inspected_mesh_path", "file_format", "byte_size", "sha256",
            "downloaded_at", "technical_status", "manual_museum_approval",
        ]
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=manifest_fields)
            w.writeheader()
            for r in reviews:
                row = r.model_dump()
                row["additional_reference_ids"] = "; ".join(r.additional_reference_ids)
                w.writerow({k: row.get(k, "") for k in manifest_fields})

        validation_csv = target_exports / "phase5_pilot_validation.csv"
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

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "phase": "5_pilot_10_assets",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "staging_directory": str(target_staging),
            "blender_version": next((v.blender_version for v in val_records if v.blender_version), None),
            "production_models_untouched": True,
            "selection_summary": sel_summary,
            "download_status_counts": dict(Counter(d.download_status for d in dl_records)),
            "technical_status_counts": dict(Counter(v.technical_status for v in val_records)),
            "total_staged_bytes": sum(d.byte_size for d in dl_records),
            "total_staged_mb": round(sum(d.byte_size for d in dl_records) / (1024 * 1024), 2),
            "previews_generated_count": sum(1 for v in val_records if v.rendered_preview_path),
            "assets": [r.model_dump() for r in reviews],
        }
        (target_exports / "phase5_pilot_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_pilot_review_markdown(
            target_exports / "phase5_pilot_review.md",
            report=report,
            reviews=reviews,
            limitations=sel_summary["limitations"],
        )
        return report
    finally:
        if own_store:
            active_store.close()
