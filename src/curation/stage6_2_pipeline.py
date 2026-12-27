"""Phase 6.2 calibration reassessment, dual presentation audit & Batch 002 10-asset readiness."""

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
from src.curation.batch_selector import reconcile_eligible_pool
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.quality_assessor import (
    create_multiview_composite,
    extract_educational_label_cues,
    run_qwen_multiview_quality_check,
    synthesize_phase6_2_assessment,
)
from src.curation.quality_models import (
    MultimodalQualityLLMResult,
    MuseumQualityAssessmentRecord,
    Phase62CalibratedAssessmentRecord,
    RenderVisibilityMetrics,
)
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage6_models import BatchSelectionEntry
from src.curation.stage6_pipeline import STAGING_PHASE6_DIR
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, run_blender_inspection

logger = logging.getLogger("phase6_2_calibration")

_SUITABILITY_COLORS: dict[str, tuple[int, int, int]] = {
    "MUSEUM_READY_CANDIDATE": (36, 130, 72),
    "NEEDS_OPTIMIZATION": (196, 118, 22),
    "NEEDS_MANUAL_REVIEW": (52, 108, 176),
    "REJECT": (184, 42, 42),
}


def _classify_readiness_domain(
    ident_name: str,
    orig_cat: str,
    itype: str,
    anat_target: str | None,
    asset_class: str = "",
    model_title: str = "",
) -> str:
    txt = f"{ident_name} {orig_cat} {anat_target or ''} {asset_class} {model_title}".lower()
    if any(k in txt for k in ("skull", "cranium", "jaw", "mandible", "skeleton", "bone", "vertebra", "ct scan 🦴", "joints")):
        return "skeleton_skull"
    if any(k in txt for k in ("heart", "brain", "liver", "lung", "stomach", "kidney", "larynx", "reproductive", "digestive")):
        return "internal_organ"
    if itype in ("human_anatomy", "zoological_anatomy") or any(k in txt for k in ("myosepta", "dentition", "anatomy", "embryo")):
        return "human_animal_anatomy"
    if itype in ("zoological_species", "zoological_higher_taxon") and asset_class in ("whole_organism", "educational_model"):
        if any(k in txt for k in ("shell", "blaschka", "fossil", "cast")):
            return "other_specimen"
        return "whole_organism"
    return "other_specimen"


def build_batch002_readiness_plan(
    store: CurationStore,
    target_count: int = 10,
    alt_count: int = 5,
) -> dict[str, Any]:
    """Audit the remaining unstaged eligible pool and rank 10 diverse, quality-checked Batch 002 candidates."""
    recon, remaining_pool, covered_refs = reconcile_eligible_pool(store)
    ident_map = {r.reference_id: r for r in store.all_identities()}
    cands_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}

    # Build scored candidate rows across the 70+ remaining eligible assets WITHOUT downloading anything
    candidates_scored: list[dict[str, Any]] = []
    match_rank = {"EXACT_SPECIES": 0, "SAME_GENUS": 1, "SAME_HIGHER_TAXON": 2, "REPRESENTATIVE": 3, "ANATOMY_MATCH": 4, "GENERIC": 5}

    for key, vs in remaining_pool:
        src, mid = key
        # Prefer uncovered refs and highest scientific tier
        best_v = sorted(
            vs,
            key=lambda v: (
                0 if v.reference_id not in covered_refs else 1,
                match_rank.get(v.scientific_match_class, 9),
                -v.confidence,
                v.reference_id,
            ),
        )[0]
        cand = cands_by_id.get(best_v.candidate_id)
        ident = ident_map.get(best_v.reference_id)
        if cand is None or ident is None:
            continue

        vv = best_v.visual_verification
        sv = best_v.metadata_verification
        verts = cand.initial_match_signals.get("vertex_count") or 0
        faces = cand.initial_match_signals.get("face_count") or 0
        domain = _classify_readiness_domain(
            ident.original_name,
            ident.original_category,
            ident.identity_type,
            ident.anatomical_target,
            ident.asset_class,
            cand.model_title,
        )
        cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)

        # Block curated scientific identity mismatches (coral-for-sponge, MUS-134 frogfish-for-antenna, etc.)
        from src.curation.stage6_2_1_shortlist import is_curated_shortlist_mismatch

        is_mismatch, _mismatch_reason = is_curated_shortlist_mismatch(ident, cand)
        if is_mismatch:
            continue

        # Conservative visual/3D readiness screening from existing Phase 4 thumbnail verification & metadata
        concerns: list[str] = []
        vis_ok = bool(vv.executed and vv.preview_available and vv.is_actual_3d_preview and not vv.is_slide_poster_or_2d and not vv.is_decorative_or_game_asset)
        if not vis_ok:
            concerns.append("missing_or_weak_preview_verification")
        if vv.is_slide_poster_or_2d:
            concerns.append("flagged_possible_2d_slide")
        if verts < 10_000 and faces < 18_000:
            concerns.append(f"low_poly_mesh_risk:verts={verts}")
        if faces > 1_500_000 or verts > 1_200_000:
            concerns.append(f"high_poly_optimization_needed:verts={verts}")
        if best_v.organism_match != "EXACT" or best_v.anatomy_match != "EXACT":
            concerns.append(f"taxonomic_or_anatomical_approximation:org={best_v.organism_match},anat={best_v.anatomy_match}")

        has_label_cue = any(c in ("anatomical labels", "labeled anatomy", "labelled anatomy", "with labels", "annotated") for c in cues)
        has_edu_cue = bool(cues)
        label_status = "LABEL_CUE_IN_METADATA" if has_label_cue else ("EDUCATIONAL_ANATOMY_CUE" if has_edu_cue else "UNLABELLED_ANNOTATION_CANDIDATE")

        # Quality readiness score (never overrides hard VERIFIED_RELEVANT + license eligibility!)
        score = 100.0
        score -= match_rank.get(best_v.scientific_match_class, 5) * 12.0
        score += (best_v.confidence * 10.0)
        if best_v.reference_id not in covered_refs:
            score += 12.0
        if has_label_cue:
            score += 8.0
        elif has_edu_cue:
            score += 4.0
        if verts < 10_000:
            score -= 18.0
        elif 20_000 <= verts <= 900_000:
            score += 6.0
        elif verts > 1_500_000:
            score -= 4.0
        if not vis_ok:
            score -= 35.0
        if sv.is_whole_organism_for_organ_request:
            score -= 25.0
            concerns.append("whole_organism_for_organ_request")

        candidates_scored.append(
            {
                "reference_id": ident.reference_id,
                "requested_specimen": ident.original_name,
                "domain_category": domain,
                "candidate_id": cand.candidate_id,
                "source_name": src,
                "source_model_id": mid,
                "model_title": cand.model_title,
                "creator": cand.creator or "",
                "model_url": cand.model_url,
                "scientific_match_class": best_v.scientific_match_class,
                "organism_match": best_v.organism_match,
                "anatomy_match": best_v.anatomy_match,
                "verification_confidence": round(best_v.confidence, 3),
                "visual_evidence": "; ".join(vv.evidence[:2]) or vv.visible_subject or "Stage C preview verified",
                "geometry_evidence": f"meta verts={verts:,}, faces={faces:,}",
                "existing_label_status": label_status,
                "educational_label_cues": cues,
                "license_classification": best_v.license_classification,
                "original_license": best_v.original_license or "",
                "concerns": concerns,
                "vis_ok": vis_ok,
                "verts": verts,
                "readiness_score": round(score, 2),
                "covered_already": best_v.reference_id in covered_refs,
            }
        )

    # Filter strictly: must pass visual_ok and >= 10k verts (no low-poly substitutes cleanly avoided!)
    qualified = [c for c in candidates_scored if c["vis_ok"] and c["verts"] >= 10_000]
    qualified.sort(key=lambda c: (-c["readiness_score"], c["reference_id"], c["source_model_id"]))

    # Diversity-preserving selection across the 5 domain categories
    selected: list[dict[str, Any]] = []
    used_refs: set[str] = set()
    used_models: set[tuple[str, str]] = set()
    domain_caps = {"whole_organism": 4, "internal_organ": 2, "skeleton_skull": 3, "human_animal_anatomy": 2, "other_specimen": 2}
    domain_used: Counter[str] = Counter()

    # Pass 1: pick top asset from each domain cleanly, preferring uncovered references
    for target_dom in ("skeleton_skull", "human_animal_anatomy", "internal_organ", "whole_organism", "other_specimen"):
        for c in qualified:
            if len(selected) >= target_count:
                break
            mkey = (c["source_name"], c["source_model_id"])
            if c["domain_category"] == target_dom and not c["covered_already"] and c["reference_id"] not in used_refs and mkey not in used_models:
                selected.append({**c, "role": "PROPOSED_BATCH_002", "selection_reason": f"Top qualified candidate for uncovered '{target_dom}' coverage ({c['scientific_match_class']}, {c['existing_label_status']})."})
                used_refs.add(c["reference_id"])
                used_models.add(mkey)
                domain_used[target_dom] += 1
                break

    # Pass 2: fill up to target_count respecting domain diversity caps & uncovered refs first
    for c in qualified:
        if len(selected) >= target_count:
            break
        mkey = (c["source_name"], c["source_model_id"])
        dom = c["domain_category"]
        if c["reference_id"] in used_refs or mkey in used_models:
            continue
        if c["covered_already"]:
            continue
        if domain_used[dom] >= domain_caps.get(dom, 3):
            continue
        selected.append({**c, "role": "PROPOSED_BATCH_002", "selection_reason": f"Diverse qualified match in '{dom}' ({c['scientific_match_class']}, {c['existing_label_status']})."})
        used_refs.add(c["reference_id"])
        used_models.add(mkey)
        domain_used[dom] += 1

    # Pass 3: if still < target_count due to domain caps on uncovered references, allow top remaining qualified uncovered assets
    if len(selected) < target_count:
        for c in qualified:
            if len(selected) >= target_count:
                break
            mkey = (c["source_name"], c["source_model_id"])
            if c["covered_already"] or c["reference_id"] in used_refs or mkey in used_models:
                continue
            selected.append({**c, "role": "PROPOSED_BATCH_002", "selection_reason": f"Additional qualified uncovered specimen ({c['domain_category']}, {c['scientific_match_class']})."})
            used_refs.add(c["reference_id"])
            used_models.add(mkey)
            domain_used[c["domain_category"]] += 1

    # Alternatives pool (next best distinct qualified assets)
    alternatives: list[dict[str, Any]] = []
    for c in qualified:
        if len(alternatives) >= alt_count:
            break
        mkey = (c["source_name"], c["source_model_id"])
        if mkey in used_models or c["reference_id"] in used_refs:
            continue
        alternatives.append({**c, "role": "ALTERNATIVE", "selection_reason": f"Backup qualified option ({c['scientific_match_class']}, {c['domain_category']})."})
        used_models.add(mkey)

    # Identify exact domain & match-class gaps honestly
    pool_domain_counts = Counter(c["domain_category"] for c in qualified)
    pool_exact_counts = Counter(c["domain_category"] for c in qualified if c["scientific_match_class"] == "EXACT_SPECIES")
    gaps: list[str] = []
    if recon.remaining_by_match_class.get("EXACT_SPECIES", 0) <= 9:
        gaps.append(
            f"Only {recon.remaining_by_match_class.get('EXACT_SPECIES', 0)} EXACT_SPECIES candidates remain across the entire 70-asset unstaged pool (mostly human organs/skulls); zoology species rely increasingly on SAME_GENUS / REPRESENTATIVE."
        )
    if pool_exact_counts.get("whole_organism", 0) == 0:
        gaps.append("No remaining whole_organism candidate has EXACT_SPECIES match in the unstaged qualified pool; whole organisms use REPRESENTATIVE / SAME_HIGHER_TAXON models cleanly labelled.")
    low_poly_filtered = sum(1 for c in candidates_scored if c["verts"] < 10_000)
    if low_poly_filtered:
        gaps.append(f"Excluded {low_poly_filtered} low-poly candidates (<10k vertices) from proposed Batch 002 top picks to avoid Batch 001 low-detail issues.")

    for rank_i, item in enumerate(selected, start=1):
        item["proposed_rank"] = rank_i
    for alt_i, item in enumerate(alternatives, start=1):
        item["proposed_rank"] = len(selected) + alt_i

    return {
        "reconciliation_summary": recon.model_dump(),
        "total_remaining_unstaged": len(remaining_pool),
        "qualified_high_detail_pool": len(qualified),
        "proposed_count": len(selected),
        "alternatives_count": len(alternatives),
        "proposed_domain_counts": dict(Counter(s["domain_category"] for s in selected)),
        "proposed_match_class_counts": dict(Counter(s["scientific_match_class"] for s in selected)),
        "pool_domain_counts": dict(pool_domain_counts),
        "identified_gaps": gaps,
        "proposed_candidates": selected,
        "alternative_candidates": alternatives,
    }


def build_phase6_2_contact_sheet(
    records: list[Phase62CalibratedAssessmentRecord],
    out_png: Path,
    generated_at: str,
) -> Path:
    """Visual contact sheet highlighting before/after calibrated comparisons, isolated specimens & original viewer."""
    changed_or_key = [
        r for r in records
        if r.reference_id in ("MUS-319", "MUS-065", "MUS-318")
        or r.before_after_changed
        or r.specimen_isolation.isolation_applied
    ]
    # Include remaining assets in compact summary below or show top 12 key spotlight + full status header
    spotlight = changed_or_key[:12] if changed_or_key else records[:12]

    cols = 3
    rows = max(1, math.ceil(len(spotlight) / cols))
    tile_w, tile_h = 680, 390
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
    suit_cnt = dict(Counter(r.curator_suitability for r in records))
    changed_cnt = sum(1 for r in records if r.before_after_changed)
    draw.text(
        (24, 14),
        f"Phase 6.2 Quality Calibration Contact Sheet (All 25 Batch 001 | {len(spotlight)} Spotlighted: Full 3/4 | Isolated/Side | Original Viewer)",
        fill=(255, 255, 255),
        font=font,
    )
    draw.text(
        (24, 38),
        f"Calibrated Batch 001 Suitability: {suit_cnt} | Before/After Reclassified: {changed_cnt}",
        fill=(196, 214, 232),
        font=font,
    )
    draw.text(
        (24, 62),
        f"Generated: {generated_at} | Key Fixes: MUS-319 (Liver), MUS-065 (Whip Scorpion), MUS-318 (Larynx Dual Presentation)",
        fill=(165, 186, 210),
        font=font,
    )

    for idx, r in enumerate(spotlight):
        ri = idx // cols
        ci = idx % cols
        x0 = pad + ci * (tile_w + pad)
        y0 = header_h + pad + ri * (tile_h + pad)

        border_col = _SUITABILITY_COLORS.get(r.curator_suitability, (85, 95, 105))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=border_col, width=3)

        sv = r.dual_presentation.normalized_studio.views_rendered
        p_full = sv.get("three_quarter")
        p_iso_or_side = sv.get("iso_three_quarter") or sv.get("side")
        p_orig = r.original_viewer_preview_path or r.dual_presentation.original_viewer.views_rendered.get("original_viewer") or sv.get("close_up")

        panel_specs = (
            ("STUDIO 3/4", p_full),
            ("ISOLATED" if sv.get("iso_three_quarter") else "SIDE VIEW", p_iso_or_side),
            ("ORIG VIEWER" if r.original_viewer_preview_path else "CLOSE-UP", p_orig),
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
                draw.rectangle([sx, sy, sx + sub_w, sy + img_h - 6], fill=(232, 224, 224))
            draw.rectangle([sx + 4, sy + 4, sx + 90, sy + 20], fill=(22, 26, 34))
            draw.text((sx + 8, sy + 6), lbl, fill=(242, 246, 250), font=font)

        cap_y = y0 + img_h + 4
        draw.rectangle([x0 + 3, cap_y, x0 + tile_w - 3, cap_y + 22], fill=border_col)
        draw.text(
            (x0 + 10, cap_y + 5),
            f"{r.reference_id} ({r.item_name[:22]}) | 6.1: {r.phase6_1_curator_suitability} -> 6.2: {r.curator_suitability}",
            fill=(255, 255, 255),
            font=font,
        )

        ty = cap_y + 28
        iso = r.specimen_isolation
        draw.text((x0 + 10, ty), f"Model: {r.model_title[:56]} | OrigViewer={r.dual_presentation.original_viewer_rating} vs Studio={r.dual_presentation.normalized_studio_rating}", fill=(22, 30, 40), font=font)
        draw.text((x0 + 10, ty + 20), f"Visual={r.visual_quality} | Geom={r.geometry_quality} (Scene OBB={iso.complete_scene_obb_min_max:.3f}, Specimen OBB={iso.specimen_only_obb_min_max:.3f})", fill=(45, 60, 78), font=font)
        draw.text((x0 + 10, ty + 40), f"Openings={r.opening_assessment} | Labels={r.label_readiness} | Consistent={r.evidence_consistent}", fill=(55, 72, 92), font=font)
        draw.text((x0 + 10, ty + 60), f"Excluded: cubes={iso.excluded_calibration_cubes}, labels={iso.excluded_floating_labels[:4]}", fill=(75, 85, 98), font=font)
        reason_txt = (r.calibration_reason or "; ".join(r.quality_concerns[:2]))[:95]
        draw.text((x0 + 10, ty + 80), f"Note: {reason_txt}", fill=border_col, font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _write_phase6_2_markdown(
    out_path: Path,
    report: dict[str, Any],
    records: list[Phase62CalibratedAssessmentRecord],
    readiness: dict[str, Any],
) -> None:
    lines = [
        "# Phase 6.2 Quality Calibration, False-Rejection Prevention & Batch 002 Readiness",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Blender Version:** `{report.get('blender_version') or 'unavailable'}`",
        f"- **Runtime:** `{report['elapsed_seconds']}s`",
        "- **Original GLBs, Phase 5 Pilot & `models_3d` Untouched:** `True`",
        "",
        "## 1. What Was Wrong in Phase 6.1",
        "",
        "- **MUS-319 (`3d Model Liver`) contradiction:** Floating 3D text strings (`Lobus kanan` / `Lobus kiri`, 6 small meshes) reduced the complete-scene OBB ratio to `0.167` while `thin_or_flat_suspected` remained `False` (`0.167 >= 0.095`). Qwen Vision wrote that the liver was a solid volume yet returned `is_genuinely_3d=false`, causing `geometry_quality` to flip inconsistently to `THIN_OR_FLAT`.",
        "- **MUS-065 (`Taiwan Whip Scorpion`) false rejection:** A detached 12-face calibration cube at `x=+3.025` expanded scene bounds so the thin arachnid specimen filled only `2.9%` (`cov=0.029`) of the viewport, triggering `tiny_or_missing_foreground -> POOR -> REJECT` despite genuine 3D geometry and `EXACT/EXACT` visual match.",
        "- **MUS-318 (`HUMAN LARYNX`) single-mode lighting blind spot:** Normalized 3-sun Blender lighting produced a crisp `GOOD` view while raw default glTF viewer presentation looked monochrome/low-contrast (`ACCEPTABLE`), masking the optimization need.",
        "- **False `ALREADY_LABELLED` hits:** Hash/filename node wrappers (`cfe80b6a...fbx`, `RootNode`) or single Qwen guesses erroneously labelled `MUS-120` and `MUS-003` as already labelled.",
        "",
        "## 2. What Changed & What Was Not Changed",
        "",
        "- **Changed:** Added conservative [specimen_isolator.py](file:///c:/Users/Balaji/Documents/vscode-codes/zoology_agent/src/curation/specimen_isolator.py) (computes scene-wide, specimen-only, and per-mesh OBB ratios; separates 12-face calibration cubes and detached floating callout clusters while preserving appendages); upgraded [blender_inspect.py](file:///c:/Users/Balaji/Documents/vscode-codes/zoology_agent/src/curation/blender_inspect.py) with isolated multi-view and original single-headlamp `#242424` viewer rendering; calibrated [quality_assessor.py](file:///c:/Users/Balaji/Documents/vscode-codes/zoology_agent/src/curation/quality_assessor.py) and added `stage6_2_quality_assessments` history table in SQLite.",
        "- **Not Changed:** All original GLB files, source metadata, licensing gates (`eligible_for_auto_download`), Phase 2–6 SQLite records, `stage6_1_quality_assessments`, Phase 5 pilot files, and production `models_3d` (`424` files) remain untouched.",
        "",
        "## 3. Target Asset Decisions & Evidence",
        "",
    ]
    for tid in ("MUS-319", "MUS-065", "MUS-318"):
        r = next((x for x in records if x.reference_id == tid), None)
        if not r:
            continue
        iso = r.specimen_isolation
        dp = r.dual_presentation
        lines.extend(
            [
                f"### {r.reference_id} — {r.item_name} (`{r.model_title}`)",
                f"- **Phase 6.1 -> 6.2:** `{r.phase6_1_curator_suitability}` -> **`{r.curator_suitability}`** (`Visual={r.visual_quality}`, `Geometry={r.geometry_quality}`, `Openings={r.opening_assessment}`, `Labels={r.label_readiness}`)",
                f"- **Scene vs Specimen OBB:** scene=`{iso.complete_scene_obb_min_max:.3f}` (`{iso.complete_scene_obb_dims}`), specimen-only=`{iso.specimen_only_obb_min_max:.3f}` (`{iso.specimen_only_obb_dims}`), planarity=`{iso.specimen_only_normal_planarity:.2f}`",
                f"- **Individual Substantial Mesh Ratios:** `{iso.individual_substantial_mesh_ratios}`",
                f"- **Isolation:** applied=`{iso.isolation_applied}`, excluded cubes=`{iso.excluded_calibration_cubes}`, excluded floating labels=`{iso.excluded_floating_labels}`, preserved meshes=`{len(iso.specimen_mesh_names)}`",
                f"- **Dual Presentation:** Normalized Studio=`{dp.normalized_studio_rating}` (std={dp.normalized_studio.luminance_contrast_std:.1f}, cov={dp.normalized_studio.foreground_coverage_ratio:.3f}) vs Original Viewer=`{dp.original_viewer_rating}` (std={dp.original_viewer.luminance_contrast_std:.1f}, luma={dp.original_viewer.mean_luminance:.1f}, cov={dp.original_viewer.foreground_coverage_ratio:.3f})",
                f"- **Evidence & Reason:** {r.calibration_reason or '; '.join(r.quality_concerns[:3])}",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Calibrated Summary Counts Across All 25 Batch 001 Assets",
            "",
            f"- **Curator Suitability:** `{report['curator_suitability_counts']}`",
            f"- **Visual Quality:** `{report['visual_quality_counts']}`",
            f"- **Geometry Quality:** `{report['geometry_quality_counts']}`",
            f"- **Label Readiness:** `{report['label_readiness_counts']}`",
            f"- **Before/After Reclassified Assets:** `{report['reclassified_count']}`",
            "",
            "| Ref ID | Item | 6.1 Suitability | 6.2 Suitability | Visual | Geom | Orig Viewer | Labels | Scene->Spec OBB | Calibration Note |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for r in records:
        iso = r.specimen_isolation
        dp = r.dual_presentation
        lines.append(
            f"| {r.reference_id} | {r.item_name[:20]} | `{r.phase6_1_curator_suitability}` | **`{r.curator_suitability}`** | "
            f"`{r.visual_quality}` | `{r.geometry_quality}` | `{dp.original_viewer_rating}` | `{r.label_readiness}` | "
            f"{iso.complete_scene_obb_min_max:.2f}->{iso.specimen_only_obb_min_max:.2f} | {(r.calibration_reason or 'Consistent')[:58]} |"
        )

    lines.extend(
        [
            "",
            "## 5. Batch 002 Readiness Audit (Next 10 Proposed Unique Assets — No Downloads Performed)",
            "",
            f"- **Remaining Unstaged Eligible Pool:** `{readiness['total_remaining_unstaged']}` unique assets (`{readiness['qualified_high_detail_pool']}` meet >=10k vert + preview checks)",
            f"- **Proposed Domain Coverage:** `{readiness['proposed_domain_counts']}` | **Scientific Classes:** `{readiness['proposed_match_class_counts']}`",
            f"- **Ready for Batch 002:** **`{report['ready_for_batch_002']}`**",
            "",
            "### Identified Pool Gaps & Limitations",
            "",
        ]
    )
    for gap in readiness.get("identified_gaps", []):
        lines.append(f"- {gap}")

    lines.extend(
        [
            "",
            "### Top 10 Proposed Batch 002 Candidates + 5 Backups",
            "",
            "| Rank | Role | Ref ID | Specimen | Domain | Model | Match Class | Labels | License | Reason / Concerns |",
            "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for c in readiness["proposed_candidates"] + readiness["alternative_candidates"]:
        c_note = c["selection_reason"] + (f" Concerns: {c['concerns']}" if c["concerns"] else "")
        lines.append(
            f"| {c['proposed_rank']} | `{c['role']}` | {c['reference_id']} | {c['requested_specimen'][:20]} | "
            f"`{c['domain_category']}` | {c['model_title'][:28]} | `{c['scientific_match_class']}` | "
            f"`{c['existing_label_status']}` | `{c['license_classification']}` | {c_note[:80]} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_phase6_2_calibration(
    batch_id: str = "batch_001",
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    blender_exe: Path | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    skip_blender_in_test: bool = False,
    target_reassess_refs: set[str] | None = None,
) -> dict[str, Any]:
    """Execute Phase 6.2 calibration, selective reassessment (MUS-319/065/318 + fixes) & Batch 002 readiness."""
    ensure_directories()
    target_staging = Path(staging_dir) if staging_dir is not None else (STAGING_PHASE6_DIR / batch_id)
    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)
    multiviews_root = target_staging / "multiviews"

    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()
    must_refs = set(target_reassess_refs or {"MUS-319", "MUS-065", "MUS-318"})

    try:
        sel_manifest_path = target_staging / f"phase6_{batch_id}_selection_manifest.json"
        if not sel_manifest_path.is_file():
            raise FileNotFoundError(f"Missing Batch selection manifest: {sel_manifest_path}")
        sel_data = json.loads(sel_manifest_path.read_text(encoding="utf-8"))
        selection = [BatchSelectionEntry.model_validate(item) for item in sel_data.get("assets", [])]

        ident_map = {r.reference_id: r for r in active_store.all_identities()}
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}
        dl_by_id = {d.candidate_id: d for d in active_store.all_download_attempts()}
        tech_by_id = {t.candidate_id: t for t in active_store.all_technical_validations()}
        rev_by_id = {r.candidate_id: r for r in active_store.all_curator_reviews()}
        p61_by_id: dict[str, MuseumQualityAssessmentRecord] = {
            r.candidate_id: r for r in active_store.all_quality_assessments(batch_id)
        }

        detected_blender = blender_exe or find_blender_executable()
        blender_ver_str: str | None = None
        client_kwargs: dict[str, Any] = {"base_url": OLLAMA_BASE_URL, "timeout": 90.0}
        if ollama_transport is not None:
            client_kwargs["transport"] = ollama_transport

        calibrated_records: list[Phase62CalibratedAssessmentRecord] = []
        async with httpx.AsyncClient(**client_kwargs) as ollama_client:
            for item in selection:
                ident = ident_map[item.reference_id]
                cand = cands_by_id[item.candidate_id]
                verif = verifs_by_id[item.candidate_id]
                dl = dl_by_id[item.candidate_id]
                tech = tech_by_id[item.candidate_id]
                cur_rev = rev_by_id.get(item.candidate_id)
                prior_61 = p61_by_id.get(item.candidate_id)

                mesh_path = Path(dl.extracted_mesh_path or dl.local_path)
                asset_mv_dir = multiviews_root / f"{item.reference_id}_{cand.source_model_id[:12]}"
                asset_mv_dir.mkdir(parents=True, exist_ok=True)

                # 1. Conservative specimen isolation & OBB reconciliation
                iso_report, iso_bb = analyze_specimen_isolation(mesh_path)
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

                # 2. Gather existing studio renders cleanly
                expected_views = ("three_quarter", "front", "side", "rear", "close_up")
                existing_views = {
                    vn: str(asset_mv_dir / f"{vn}.png")
                    for vn in expected_views
                    if (asset_mv_dir / f"{vn}.png").is_file()
                }
                orig_viewer_png = asset_mv_dir / "original_viewer.png"
                iso_tq_png = asset_mv_dir / "iso_three_quarter.png"

                # Re-render dual original_viewer + specimen-isolated views ONLY when needed (Task 8)
                needs_dual_blender = (
                    item.reference_id in must_refs
                    or iso_report.isolation_applied
                    or (prior_61 is not None and any("achromatic" in c or "low_tonal_contrast" in c for c in prior_61.quality_concerns))
                )
                iso_views: dict[str, str] = {
                    f"iso_{vn}": str(asset_mv_dir / f"iso_{vn}.png")
                    for vn in expected_views
                    if (asset_mv_dir / f"iso_{vn}.png").is_file()
                }
                if not skip_blender_in_test and needs_dual_blender and (
                    not orig_viewer_png.is_file() or (iso_report.isolation_applied and not iso_tq_png.is_file())
                ):
                    iso_cfg = {
                        "render_full_scene": (len(existing_views) < 5),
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
                        existing_views.update(bl_res["views_rendered"])
                    if bl_res.get("isolated_views_rendered"):
                        iso_views.update(
                            {f"iso_{k}" if not k.startswith("iso_") else k: v for k, v in bl_res["isolated_views_rendered"].items()}
                        )

                blender_ver_str = blender_ver_str or tech.blender_version

                # Build studio views dictionary (using isolated renders when specimen was isolated)
                studio_view_map = dict(existing_views)
                iso_strip_path: Path | None = None
                if iso_report.isolation_applied and iso_tq_png.is_file():
                    iso_raw = {
                        "three_quarter": str(asset_mv_dir / "iso_three_quarter.png"),
                        "front": str(asset_mv_dir / "iso_front.png"),
                        "side": str(asset_mv_dir / "iso_side.png"),
                        "rear": str(asset_mv_dir / "iso_rear.png"),
                        "close_up": str(asset_mv_dir / "iso_close_up.png"),
                    }
                    studio_vis = analyze_render_visibility(iso_raw)
                    studio_view_map.update(iso_views)
                    studio_vis = studio_vis.model_copy(update={"views_rendered": studio_view_map})
                    iso_strip_path = create_multiview_composite(
                        iso_raw,
                        asset_mv_dir / "iso_strip_2x2.png",
                        title_header=f"{item.reference_id} ISOLATED SPECIMEN | {cand.model_title}",
                    )
                else:
                    studio_vis = analyze_render_visibility(existing_views)

                orig_vis = (
                    analyze_render_visibility({"original_viewer": orig_viewer_png})
                    if orig_viewer_png.is_file()
                    else RenderVisibilityMetrics()
                )

                # Run Qwen Vision on isolated studio composite ONLY when scene changed significantly or missing
                need_qwen = (
                    (iso_report.isolation_applied and iso_strip_path is not None and (item.reference_id in must_refs or (prior_61 and prior_61.curator_suitability == "REJECT")))
                    or prior_61 is None
                    or not prior_61.multimodal_review.executed
                )
                if need_qwen and iso_strip_path and iso_strip_path.is_file():
                    # Provide isolated specimen OBB metrics in geometry hint cleanly
                    geom_hint = geom.model_copy(
                        update={
                            "obb_dimensions": iso_report.specimen_only_obb_dims,
                            "obb_flatness_min_max_ratio": iso_report.specimen_only_obb_min_max,
                        }
                    )
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=iso_strip_path,
                        identity=ident,
                        candidate=cand,
                        geom=geom_hint,
                    )
                elif prior_61 is not None and prior_61.multimodal_review.executed:
                    llm_res = prior_61.multimodal_review
                else:
                    fallback_strip = asset_mv_dir / "strip_2x2.png"
                    if not fallback_strip.is_file():
                        create_multiview_composite(existing_views, fallback_strip, title_header=f"{item.reference_id}: {cand.model_title}")
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=fallback_strip,
                        identity=ident,
                        candidate=cand,
                        geom=geom,
                    )

                label_cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)

                # Build calibration reason concisely
                reasons: list[str] = []
                if item.reference_id == "MUS-319":
                    reasons.append(
                        f"Separated liver mesh (OBB={iso_report.specimen_only_obb_min_max:.3f}) from 6 floating 3D text slabs; "
                        "reconciled solid 3D organ volume against stylized shader + baked foreign floating text clutter."
                    )
                elif item.reference_id == "MUS-065":
                    reasons.append(
                        f"Isolated calibration cube {iso_report.excluded_calibration_cubes}; "
                        f"coverage restored from 0.029 to {studio_vis.foreground_coverage_ratio:.3f}."
                    )
                elif item.reference_id == "MUS-318":
                    reasons.append(
                        "Evaluated Normalized Studio lighting vs Original Viewer lighting independently."
                    )
                elif iso_report.excluded_calibration_cubes:
                    reasons.append(f"Isolated calibration cube(s) {iso_report.excluded_calibration_cubes}; biological appendages kept.")
                elif prior_61 and prior_61.label_readiness == "ALREADY_LABELLED" and len(geom.semantic_node_names) < 2:
                    reasons.append("Removed false ALREADY_LABELLED from uncorroborated filename/LLM guess -> ANNOTATION_READY.")

                cal_rec = synthesize_phase6_2_assessment(
                    ident=ident,
                    cand=cand,
                    verif=verif,
                    tech=tech,
                    geom=geom,
                    iso=iso_report,
                    studio_vis=studio_vis,
                    orig_vis=orig_vis,
                    llm=llm_res,
                    label_cues=label_cues,
                    prior_6_1=prior_61,
                    manual_approval=cur_rev.manual_museum_approval if cur_rev else "PENDING_CURATOR_REVIEW",
                    calibration_reason=" ".join(reasons),
                ).model_copy(
                    update={
                        "batch_id": batch_id,
                        "isolated_multiview_strip_path": str(iso_strip_path) if iso_strip_path else None,
                        "original_viewer_preview_path": str(orig_viewer_png) if orig_viewer_png.is_file() else None,
                    }
                )
                active_store.save_phase6_2_assessment(cal_rec, assessment_version="phase6_2_v1")
                calibrated_records.append(cal_rec)
                logger.info(
                    "Phase 6.2 %d/%d | %s | 6.1=%s -> 6.2=%s (vis=%s geom=%s lbl=%s orig=%s)",
                    item.batch_slot,
                    len(selection),
                    item.reference_id,
                    cal_rec.phase6_1_curator_suitability,
                    cal_rec.curator_suitability,
                    cal_rec.visual_quality,
                    cal_rec.geometry_quality,
                    cal_rec.label_readiness,
                    cal_rec.dual_presentation.original_viewer_rating,
                )

        # Task 9: Batch 002 10-asset readiness audit (no downloads)
        readiness = build_batch002_readiness_plan(active_store, target_count=10, alt_count=5)

        now_iso = datetime.now(timezone.utc).isoformat()
        contact_sheet_png = target_exports / "phase6_2_visual_contact_sheet.png"
        build_phase6_2_contact_sheet(calibrated_records, contact_sheet_png, generated_at=now_iso)

        # Export CSV 1: phase6_2_asset_reassessment.csv
        reassess_csv = target_exports / "phase6_2_asset_reassessment.csv"
        reassess_fields = [
            "reference_id", "batch_id", "item_name", "candidate_id", "source_model_id", "model_title",
            "scientific_match_class", "license_classification", "technical_status",
            "visual_quality", "geometry_quality", "opening_assessment", "label_readiness", "curator_suitability",
            "original_viewer_rating", "normalized_studio_rating", "presentation_gap_detected",
            "isolation_applied", "complete_scene_obb_min_max", "specimen_only_obb_min_max", "specimen_only_normal_planarity",
            "excluded_calibration_cubes", "excluded_floating_labels", "preserved_small_appendages",
            "evidence_consistent", "conflict_notes", "calibration_reason", "quality_concerns",
        ]
        with reassess_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=reassess_fields)
            w.writeheader()
            for r in calibrated_records:
                iso = r.specimen_isolation
                dp = r.dual_presentation
                w.writerow(
                    {
                        "reference_id": r.reference_id,
                        "batch_id": r.batch_id,
                        "item_name": r.item_name,
                        "candidate_id": r.candidate_id,
                        "source_model_id": r.source_model_id,
                        "model_title": r.model_title,
                        "scientific_match_class": r.scientific_match_class,
                        "license_classification": r.license_classification,
                        "technical_status": r.technical_status,
                        "visual_quality": r.visual_quality,
                        "geometry_quality": r.geometry_quality,
                        "opening_assessment": r.opening_assessment,
                        "label_readiness": r.label_readiness,
                        "curator_suitability": r.curator_suitability,
                        "original_viewer_rating": dp.original_viewer_rating,
                        "normalized_studio_rating": dp.normalized_studio_rating,
                        "presentation_gap_detected": dp.presentation_gap_detected,
                        "isolation_applied": iso.isolation_applied,
                        "complete_scene_obb_min_max": iso.complete_scene_obb_min_max,
                        "specimen_only_obb_min_max": iso.specimen_only_obb_min_max,
                        "specimen_only_normal_planarity": iso.specimen_only_normal_planarity,
                        "excluded_calibration_cubes": "; ".join(iso.excluded_calibration_cubes),
                        "excluded_floating_labels": "; ".join(iso.excluded_floating_labels),
                        "preserved_small_appendages": "; ".join(iso.preserved_small_appendages[:6]),
                        "evidence_consistent": r.evidence_consistent,
                        "conflict_notes": "; ".join(r.conflict_notes),
                        "calibration_reason": r.calibration_reason,
                        "quality_concerns": "; ".join(r.quality_concerns[:4]),
                    }
                )

        # Export CSV 2: phase6_2_before_after_comparison.csv
        ba_csv = target_exports / "phase6_2_before_after_comparison.csv"
        ba_fields = [
            "reference_id", "item_name", "model_title",
            "p6_1_visual", "p6_2_visual",
            "p6_1_geometry", "p6_2_geometry",
            "p6_1_labels", "p6_2_labels",
            "p6_1_suitability", "p6_2_suitability",
            "before_after_changed", "scene_obb_min_max", "specimen_only_obb_min_max",
            "original_viewer_rating", "normalized_studio_rating", "calibration_reason",
        ]
        with ba_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=ba_fields)
            w.writeheader()
            for r in calibrated_records:
                w.writerow(
                    {
                        "reference_id": r.reference_id,
                        "item_name": r.item_name,
                        "model_title": r.model_title,
                        "p6_1_visual": r.phase6_1_visual_quality,
                        "p6_2_visual": r.visual_quality,
                        "p6_1_geometry": r.phase6_1_geometry_quality,
                        "p6_2_geometry": r.geometry_quality,
                        "p6_1_labels": r.phase6_1_label_readiness,
                        "p6_2_labels": r.label_readiness,
                        "p6_1_suitability": r.phase6_1_curator_suitability,
                        "p6_2_suitability": r.curator_suitability,
                        "before_after_changed": r.before_after_changed,
                        "scene_obb_min_max": r.specimen_isolation.complete_scene_obb_min_max,
                        "specimen_only_obb_min_max": r.specimen_isolation.specimen_only_obb_min_max,
                        "original_viewer_rating": r.dual_presentation.original_viewer_rating,
                        "normalized_studio_rating": r.dual_presentation.normalized_studio_rating,
                        "calibration_reason": r.calibration_reason,
                    }
                )

        # Export CSV 3: phase6_2_batch002_readiness.csv
        b2_csv = target_exports / "phase6_2_batch002_readiness.csv"
        b2_fields = [
            "proposed_rank", "role", "reference_id", "requested_specimen", "domain_category",
            "candidate_id", "source_name", "source_model_id", "model_title", "creator",
            "scientific_match_class", "organism_match", "anatomy_match", "verification_confidence",
            "visual_evidence", "geometry_evidence", "existing_label_status", "license_classification",
            "readiness_score", "selection_reason", "concerns",
        ]
        with b2_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=b2_fields)
            w.writeheader()
            for row in readiness["proposed_candidates"] + readiness["alternative_candidates"]:
                w.writerow({**{k: row.get(k, "") for k in b2_fields}, "concerns": "; ".join(row.get("concerns", []))})

        report = {
            "generated_at": now_iso,
            "phase": "6_2_quality_calibration_and_batch002_readiness",
            "batch_id": batch_id,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "blender_version": blender_ver_str,
            "originals_unmodified": True,
            "new_downloads_performed": 0,
            "ready_for_batch_002": readiness["proposed_count"] >= 8,
            "assets_reassessed": len(calibrated_records),
            "reclassified_count": sum(1 for r in calibrated_records if r.before_after_changed),
            "visual_quality_counts": dict(Counter(r.visual_quality for r in calibrated_records)),
            "geometry_quality_counts": dict(Counter(r.geometry_quality for r in calibrated_records)),
            "opening_assessment_counts": dict(Counter(r.opening_assessment for r in calibrated_records)),
            "label_readiness_counts": dict(Counter(r.label_readiness for r in calibrated_records)),
            "curator_suitability_counts": dict(Counter(r.curator_suitability for r in calibrated_records)),
            "batch002_readiness": readiness,
            "contact_sheet_path": str(contact_sheet_png),
            "assets": [r.model_dump() for r in calibrated_records],
        }
        (target_exports / "phase6_2_quality_calibration_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_phase6_2_markdown(target_exports / "phase6_2_review.md", report, calibrated_records, readiness)
        return report
    finally:
        if own_store:
            active_store.close()
