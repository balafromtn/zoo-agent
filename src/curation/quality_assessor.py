"""Phase 6.1 Multimodal Museum Visual Quality Assessor combining Blender renders, trimesh, and Qwen Vision."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import re
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_models import (
    CuratorSuitabilityClass,
    DualPresentationMetrics,
    GeometryQualityClass,
    GeometryQualityMetrics,
    LabelReadinessClass,
    MatchDecision,
    MultimodalQualityLLMResult,
    MuseumQualityAssessmentRecord,
    OpeningAssessment,
    Phase62CalibratedAssessmentRecord,
    RenderVisibilityMetrics,
    SpecimenIsolationReport,
    VisualQualityRating,
)
from src.curation.stage5_models import TechnicalValidationResult
from src.curation.verification_models import CandidateVerificationRecord
from src.llm_client import query_ollama_json

QUALITY_PROMPT_VERSION = "quality_v2"


class QualityLLMOutput(BaseModel):
    """Constrained JSON schema expected from Phase 6 multimodal quality checks."""

    visible_object: str
    is_recognizable: bool
    is_genuinely_3d: bool
    consistent_with_requested_specimen: bool
    anatomical_parts_distinguishable: bool
    suitable_for_educational_exploration: bool
    visual_defects: list[str] = Field(default_factory=list)
    labels_already_present: bool
    organism_match: MatchDecision
    anatomy_match: MatchDecision
    suggested_visual_rating: VisualQualityRating
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

_EDUCATIONAL_LABEL_KEYWORDS: tuple[str, ...] = (
    "anatomical labels",
    "labeled anatomy",
    "labelled anatomy",
    "with labels",
    "annotated",
    "annotation",
    "dissection",
    "internal structure",
    "anatomical parts",
    "educational model",
    "anatomy",
    "cross section",
    "cross-section",
    "cutaway",
)

_QUALITY_VISION_SYSTEM = (
    "You are an expert zoological & anatomical museum curator evaluating a 2x2 studio render sheet "
    "(Three-Quarter, Side, Rear, Close-Up) of a candidate 3D GLB asset. Inspect ALL FOUR views carefully:\n"
    "- Side and Rear views reveal flat 2D illustrations converted to GLB, missing backs, or hollow cards.\n"
    "- Genuine 3D fossils, shells, bones, or uniform-toned specimens shown across Front/Side/Rear angles are 3D (is_genuinely_3d=true).\n"
    "- Close-Up reveals anatomical detail, textures, surface defects, or baked/floating text labels.\n"
    "- Assess organism identity and anatomical correspondence SEPARATELY.\n"
    "- Do NOT reject unlabelled realistic models if anatomy is clear and annotation-ready.\n"
    "- Set is_genuinely_3d=false ONLY if the object looks like a flat plaque/illustration, extruded 2D card, or floating text slide.\n"
    "Reply ONLY with valid JSON."
)


def extract_educational_label_cues(title: str, description: str | None = None, tags: list[str] | None = None) -> list[str]:
    """Detect non-overriding educational & anatomical-labelling cues in metadata."""
    blob = f"{title} {description or ''} {' '.join(tags or [])}".lower()
    hits: list[str] = []
    for kw in _EDUCATIONAL_LABEL_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", blob):
            hits.append(kw)
    return list(dict.fromkeys(hits))


def create_multiview_composite(
    views_rendered: dict[str, str],
    out_strip_path: Path,
    title_header: str = "",
) -> Path | None:
    """Stitch [Three-Quarter, Side, Rear, Close-Up] into one crisp 1024x1056 composite for Qwen Vision."""
    order = [
        ("Three-Quarter", views_rendered.get("three_quarter")),
        ("Side Profile", views_rendered.get("side")),
        ("Rear View", views_rendered.get("rear")),
        ("Close-Up", views_rendered.get("close_up")),
    ]
    if not any(p and Path(p).is_file() for _, p in order):
        return None

    cell = 512
    hdr = 36 if title_header else 0
    canvas = Image.new("RGB", (cell * 2, cell * 2 + hdr), (36, 40, 46))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    if title_header:
        draw.text((12, 10), title_header[:95], fill=(235, 240, 246), font=font)

    positions = [(0, hdr), (cell, hdr), (0, hdr + cell), (cell, hdr + cell)]
    for (label, p_str), (x0, y0) in zip(order, positions):
        if p_str and Path(p_str).is_file():
            with Image.open(p_str) as im:
                tile = im.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x0, y0))
        else:
            draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=(48, 52, 58))
            draw.text((x0 + 20, y0 + 240), f"{label} unavailable", fill=(200, 120, 120), font=font)
        draw.rectangle([x0 + 8, y0 + 8, x0 + 135, y0 + 28], fill=(18, 22, 28))
        draw.text((x0 + 14, y0 + 12), label, fill=(240, 244, 248), font=font)

    out_strip_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_strip_path, format="PNG")
    return out_strip_path


def _build_quality_vision_prompt(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    geom: GeometryQualityMetrics,
) -> str:
    target = identity.anatomical_target or "whole organism"
    sci = identity.accepted_scientific_name or identity.scientific_name or "not established"
    return (
        f"REQUESTED MUSEUM SPECIMEN:\n"
        f"- Item Name: {identity.original_name}\n"
        f"- Expected Organism: {identity.normalized_common_name or identity.original_name} ({sci})\n"
        f"- Expected Anatomical Target: {target}\n"
        f"- Candidate Title: {candidate.model_title}\n"
        f"- Mesh Hints: tris={geom.submesh_count} submeshes, obb_min_max_ratio={geom.obb_flatness_min_max_ratio}, "
        f"materials={geom.material_count}, textures={geom.texture_count}, semantic_parts={geom.has_semantic_part_names}\n\n"
        "Inspect the 4-view studio sheet (Three-Quarter, Side Profile, Rear View, Close-Up). Return ONLY JSON:\n"
        "{\n"
        '  "visible_object": "concise description of what is visible",\n'
        '  "is_recognizable": true | false,\n'
        '  "is_genuinely_3d": true | false,\n'
        '  "consistent_with_requested_specimen": true | false,\n'
        '  "anatomical_parts_distinguishable": true | false,\n'
        '  "suitable_for_educational_exploration": true | false,\n'
        '  "visual_defects": ["flat_card", "floating_text", "missing_back", "low_detail", "poor_lighting", etc. or empty],\n'
        '  "labels_already_present": true | false,\n'
        '  "organism_match": "EXACT" | "RELATED" | "MISMATCH" | "GENERIC" | "UNKNOWN",\n'
        '  "anatomy_match": "EXACT" | "RELATED" | "MISMATCH" | "GENERIC" | "UNKNOWN",\n'
        '  "suggested_visual_rating": "EXCELLENT" | "GOOD" | "ACCEPTABLE" | "POOR",\n'
        '  "confidence": 0.0_to_1.0,\n'
        '  "evidence": ["max 3 concrete visual observations from the 4 views"],\n'
        '  "reasons": ["max 2 concise reasons for suitability/defect judgment"]\n'
        "}"
    )


def _encode_composite_for_qwen(
    composite_path: Path,
    *,
    use_jpeg: bool = True,
    jpeg_quality: int = 90,
) -> bytes:
    """Encode a lossless composite render to full-resolution JPEG q=90 in memory for Qwen inference."""
    raw_bytes = composite_path.read_bytes()
    if not use_jpeg:
        return raw_bytes
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            return buf.getvalue()
    except Exception:
        return raw_bytes


async def run_qwen_multiview_quality_check(
    ollama_client: httpx.AsyncClient,
    composite_png: Path,
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    geom: GeometryQualityMetrics,
    *,
    store: Any | None = None,
    cache_stats: dict[str, int] | None = None,
    use_jpeg: bool = True,
) -> MultimodalQualityLLMResult:
    """Invoke Qwen Vision on the 4-view studio composite with schema validation & caching."""
    if not composite_png.is_file():
        return MultimodalQualityLLMResult(executed=False, error="Composite studio PNG missing")

    raw_bytes = _encode_composite_for_qwen(composite_png, use_jpeg=use_jpeg)
    img_b64 = base64.b64encode(raw_bytes).decode("ascii")
    img_hash = hashlib.sha256(raw_bytes).hexdigest()
    prompt = _build_quality_vision_prompt(identity, candidate, geom)
    try:
        raw = await query_ollama_json(
            client=ollama_client,
            prompt=prompt,
            system_prompt=_QUALITY_VISION_SYSTEM,
            images_b64=[img_b64],
            temperature=0.1,
            num_predict=640,
            response_model=QualityLLMOutput,
            store=store,
            cache_task="phase6_quality",
            prompt_version=QUALITY_PROMPT_VERSION,
            image_hashes=[img_hash],
            cache_stats=cache_stats,
        )
        raw["executed"] = True
        return MultimodalQualityLLMResult.model_validate(raw)
    except Exception as exc:
        return MultimodalQualityLLMResult(
            executed=False,
            suggested_visual_rating="UNVERIFIED",
            reasons=[f"Multimodal quality check failed: {type(exc).__name__}"],
            error=f"{type(exc).__name__}: {exc}"[:220],
        )


def synthesize_quality_classifications(
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
    verif: CandidateVerificationRecord,
    tech: TechnicalValidationResult,
    geom: GeometryQualityMetrics,
    vis: RenderVisibilityMetrics,
    llm: MultimodalQualityLLMResult,
    label_cues: list[str],
    manual_approval: str = "PENDING_CURATOR_REVIEW",
) -> MuseumQualityAssessmentRecord:
    """Combine geometry, render visibility, and Qwen vision evidence into independent museum classifications."""
    concerns: list[str] = list(geom.geometry_flags) + list(vis.visibility_flags) + list(tech.warnings)
    strengths: list[str] = []

    # 1. Geometry quality (deterministic facts + multi-view corroboration)
    geometry_quality = geom.geometry_quality
    if llm.executed and llm.is_genuinely_3d is False and geometry_quality == "GENUINE_3D":
        if geom.obb_flatness_min_max_ratio < 0.25:
            geometry_quality = "THIN_OR_FLAT"
            concerns.append("vision_confirmed_thin_or_planar_extrusion")
        else:
            geometry_quality = "POSSIBLE_DEFECT"
            concerns.append("vision_flagged_non_3d_or_planar_presentation")

    if geometry_quality == "GENUINE_3D":
        strengths.append(f"Volumetric 3D geometry (OBB ratio={geom.obb_flatness_min_max_ratio:.2f})")

    # Ignore uncleaned Blender object names when evaluating semantic parts cleanly
    if not geom.has_semantic_part_names or len(geom.semantic_node_names) < 2:
        effective_sem_names = False
    else:
        effective_sem_names = True

    # 2. Label readiness (do NOT punish good unlabelled annotation-ready models)
    explicit_text_in_mesh = bool(geom.floating_label_suspected and "explicit_floating_text_or_label_meshes" in geom.geometry_flags)
    if (
        (llm.labels_already_present is True and not geom.thin_or_flat_suspected and not explicit_text_in_mesh)
        or (effective_sem_names and (len(geom.semantic_node_names) >= 2 or any(c in ("labeled anatomy", "labelled anatomy", "anatomical labels", "annotated") for c in label_cues)))
    ):
        label_readiness: LabelReadinessClass = "ALREADY_LABELLED"
        strengths.append("Named/labelled anatomical parts or structured hierarchy present")
    elif not llm.executed and geometry_quality == "UNVERIFIED":
        label_readiness = "UNVERIFIED"
    elif (
        geometry_quality == "GENUINE_3D"
        and not vis.low_visibility_suspected
        and not explicit_text_in_mesh
        and llm.is_recognizable is not False
        and tech.triangle_count >= 5000
    ):
        label_readiness = "ANNOTATION_READY"
        strengths.append("Clean volumetric mesh suitable for interactive museum annotations")
    else:
        label_readiness = "DIFFICULT_TO_ANNOTATE"
        concerns.append("Geometry/visibility limitations hinder clean educational annotation")

    # 3. Visual quality rating (never upgraded on weak geometry or inconsistent specimen)
    defect_tokens = {d.lower().strip() for d in llm.visual_defects}
    has_severe_defect = bool(defect_tokens & {"flat_card", "floating_text", "missing_back", "wrong_object", "unrecognizable"})

    if not llm.executed:
        if geometry_quality in ("THIN_OR_FLAT", "INCOMPLETE") or vis.low_visibility_suspected:
            visual_quality: VisualQualityRating = "POOR"
        else:
            visual_quality = "UNVERIFIED"
    elif (
        geometry_quality in ("THIN_OR_FLAT", "INCOMPLETE")
        or llm.is_genuinely_3d is False
        or llm.is_recognizable is False
        or llm.consistent_with_requested_specimen is False
        or has_severe_defect
    ):
        visual_quality = "POOR"
    elif vis.low_visibility_suspected or llm.suitable_for_educational_exploration is False:
        critically_invisible = (vis.foreground_coverage_ratio < 0.04) or (vis.mean_luminance < 40.0)
        visual_quality = "ACCEPTABLE" if (llm.is_recognizable is True and not critically_invisible) else "POOR"
    else:
        # Respect LLM visual assessment calibrated by real render/mesh traits
        suggested = llm.suggested_visual_rating
        has_rich_surface = (geom.texture_count > 0 or geom.material_count > 1 or vis.color_saturation_mean >= 0.08)
        if suggested == "EXCELLENT" and (
            llm.is_recognizable is True
            and llm.anatomical_parts_distinguishable is True
            and has_rich_surface
            and not vis.visibility_flags
        ):
            visual_quality = "EXCELLENT"
        elif suggested in ("EXCELLENT", "GOOD"):
            if tech.triangle_count < 15_000 and geom.texture_count == 0 and geom.material_count <= 1:
                visual_quality = "ACCEPTABLE"
                concerns.append("low_polygon_untextured_simplified_mesh")
            elif vis.color_saturation_mean < 0.04 and geom.texture_count == 0:
                visual_quality = "GOOD" if llm.anatomical_parts_distinguishable else "ACCEPTABLE"
            else:
                visual_quality = "GOOD"
        else:
            visual_quality = suggested

    if geom.texture_count > 0 or geom.material_count > 1:
        strengths.append(f"Materials={geom.material_count}, Textures={geom.texture_count}")

    # 4. Separate organism & anatomy assessments
    org_match = llm.organism_match if (llm.executed and llm.organism_match != "UNKNOWN") else verif.organism_match
    anat_match = llm.anatomy_match if (llm.executed and llm.anatomy_match != "UNKNOWN") else verif.anatomy_match

    # 5. Final curator suitability (keeps scientific, legal, technical & quality clear)
    if (
        geometry_quality in ("THIN_OR_FLAT", "INCOMPLETE")
        or visual_quality == "POOR"
        or llm.consistent_with_requested_specimen is False
        or llm.is_genuinely_3d is False
        or org_match == "MISMATCH"
        or anat_match == "MISMATCH"
    ):
        suitability: CuratorSuitabilityClass = "REJECT"
    elif (
        visual_quality == "UNVERIFIED"
        or geometry_quality in ("POSSIBLE_DEFECT", "UNVERIFIED")
        or geom.opening_assessment in ("POSSIBLE_SCAN_DEFECT", "UNCERTAIN_MANUAL_REVIEW")
        or llm.confidence < 0.70
    ):
        suitability = "NEEDS_MANUAL_REVIEW"
    elif (
        geom.excessive_poly_complexity
        or tech.technical_status == "TECHNICAL_WARN"
        or vis.low_visibility_suspected
        or "achromatic_uncolored_surface:sat=0.000" in " ".join(vis.visibility_flags)
        or visual_quality == "ACCEPTABLE"
    ):
        suitability = "NEEDS_OPTIMIZATION"
    else:
        suitability = "MUSEUM_READY_CANDIDATE"

    for r in llm.reasons:
        if r and r not in concerns:
            concerns.append(f"vision:{r}")

    summary = (
        f"Visual={visual_quality}, Geometry={geometry_quality} ({geom.opening_assessment}), "
        f"Labels={label_readiness} -> {suitability}"
    )

    return MuseumQualityAssessmentRecord(
        candidate_id=cand.candidate_id,
        reference_id=ident.reference_id,
        batch_id="",  # populated by caller
        item_name=ident.original_name,
        source_name=cand.source_name,
        source_model_id=cand.source_model_id,
        model_title=cand.model_title,
        scientific_match_class=verif.scientific_match_class,
        scientific_verification_status=verif.verification_status,
        organism_match=org_match,
        anatomy_match=anat_match,
        license_classification=verif.license_classification,
        technical_status=tech.technical_status,
        manual_museum_approval=manual_approval,  # type: ignore[arg-type]
        visual_quality=visual_quality,
        geometry_quality=geometry_quality,
        opening_assessment=geom.opening_assessment,
        label_readiness=label_readiness,
        curator_suitability=suitability,
        geometry_metrics=geom,
        render_visibility=vis,
        multimodal_review=llm,
        educational_label_cues=label_cues,
        quality_concerns=list(dict.fromkeys(concerns)),
        quality_strengths=list(dict.fromkeys(strengths)),
        assessment_summary=summary,
        assessed_at=datetime.now(timezone.utc).isoformat(),
    )


def evaluate_presentation_rating(
    vis: RenderVisibilityMetrics,
    texture_count: int = 0,
    material_count: int = 0,
    is_monochrome_scan: bool = False,
) -> VisualQualityRating:
    """Rate one render presentation mode purely from measured framing, lighting, contrast & surface."""
    if not vis.views_rendered:
        return "UNVERIFIED"
    if vis.foreground_coverage_ratio < 0.04 or vis.mean_luminance < 38.0 or vis.luminance_contrast_std < 9.0:
        return "POOR"
    if vis.low_visibility_suspected or (vis.luminance_contrast_std < 18.0 and (texture_count == 0 or vis.color_saturation_mean < 0.04)):
        return "ACCEPTABLE"
    if vis.luminance_contrast_std >= 22.0 and (texture_count > 0 or material_count > 1 or vis.color_saturation_mean >= 0.08):
        return "EXCELLENT" if vis.luminance_contrast_std >= 28.0 else "GOOD"
    return "ACCEPTABLE" if is_monochrome_scan else "GOOD"


def synthesize_phase6_2_assessment(
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
    verif: CandidateVerificationRecord,
    tech: TechnicalValidationResult,
    geom: GeometryQualityMetrics,
    iso: SpecimenIsolationReport,
    studio_vis: RenderVisibilityMetrics,
    orig_vis: RenderVisibilityMetrics,
    llm: MultimodalQualityLLMResult,
    label_cues: list[str],
    prior_6_1: MuseumQualityAssessmentRecord | None = None,
    manual_approval: str = "PENDING_CURATOR_REVIEW",
    calibration_reason: str = "",
) -> Phase62CalibratedAssessmentRecord:
    """Phase 6.2 calibrated synthesis: reconciles specimen-only depth, dual renders & Qwen conflicts."""
    concerns: list[str] = list(geom.geometry_flags) + list(studio_vis.visibility_flags) + list(tech.warnings)
    strengths: list[str] = []
    conflict_notes: list[str] = []
    evidence_consistent = True

    # 1. Geometry classification evaluated on ISOLATED specimen geometry (not cubes/floating text!)
    spec_flat = iso.specimen_only_obb_min_max if iso.specimen_only_obb_dims else geom.obb_flatness_min_max_ratio
    spec_plan = iso.specimen_only_normal_planarity if iso.specimen_only_obb_dims else geom.dominant_normal_planarity
    opening_assess: OpeningAssessment = geom.opening_assessment

    if iso.uncertain_isolation:
        geometry_quality: GeometryQualityClass = "UNVERIFIED"
        conflict_notes.append("Specimen isolation uncertain; complete scene retained for manual review.")
        evidence_consistent = False
    elif geom.geometry_quality in ("INCOMPLETE", "POSSIBLE_DEFECT"):
        geometry_quality = geom.geometry_quality
    else:
        # Check specimen-only flatness against biological shape allowances
        title_blob = f"{ident.original_name} {cand.model_title}".lower()
        allows_flat = any(
            k in title_blob
            for k in ("butterfly", "moth", "wing", "feather", "leaf", "stingray", "ray", "oyster", "mussel", "clam", "bivalve", "starfish", "patiria")
        )
        if not allows_flat and (spec_flat < 0.095 or (spec_flat < 0.18 and spec_plan >= 0.78)):
            geometry_quality = "THIN_OR_FLAT"
            concerns.append(f"specimen_thin_or_flat:obb={spec_flat:.3f},plan={spec_plan:.2f}")
        else:
            geometry_quality = "GENUINE_3D"
            strengths.append(f"Specimen-only geometry is volumetric 3D (OBB={spec_flat:.3f}, plan={spec_plan:.2f})")

    # Check Qwen vs Geometry consistency WITHOUT blindly letting Qwen flip solid volumetric depth
    if llm.executed:
        ev_text = " ".join(llm.evidence + llm.reasons).lower()
        llm_claims_solid_in_prose = ("solid volume" in ev_text or "solid 3d" in ev_text or "genuine 3d" in ev_text)
        if llm.is_genuinely_3d is False and geometry_quality == "GENUINE_3D":
            evidence_consistent = False
            if spec_flat >= 0.22 and spec_plan < 0.72:
                conflict_notes.append(
                    f"Qwen set is_genuinely_3d=false despite volumetric specimen OBB={spec_flat:.3f}"
                    + (" (and Qwen prose itself described a solid 3D volume)" if llm_claims_solid_in_prose else "")
                )
            else:
                geometry_quality = "THIN_OR_FLAT"
                conflict_notes.append("Qwen and flat specimen geometry agree model lacks 3D volume.")
        elif llm.is_genuinely_3d is True and geometry_quality == "THIN_OR_FLAT":
            evidence_consistent = False
            conflict_notes.append(f"Qwen set is_genuinely_3d=true despite thin specimen OBB={spec_flat:.3f}.")

    # 2. Dual presentation metrics (Normalized Studio vs Original Viewer)
    studio_rating = evaluate_presentation_rating(
        studio_vis,
        texture_count=geom.texture_count,
        material_count=geom.material_count,
        is_monochrome_scan=(geom.texture_count == 0 and studio_vis.color_saturation_mean < 0.04),
    )
    orig_rating = (
        evaluate_presentation_rating(
            orig_vis,
            texture_count=geom.texture_count,
            material_count=geom.material_count,
            is_monochrome_scan=(geom.texture_count == 0 and orig_vis.color_saturation_mean < 0.04),
        )
        if orig_vis.views_rendered
        else "UNVERIFIED"
    )
    pres_notes: list[str] = []
    pres_gap = False
    rank_val = {"POOR": 0, "ACCEPTABLE": 1, "GOOD": 2, "EXCELLENT": 3, "UNVERIFIED": -1}
    if orig_rating != "UNVERIFIED" and rank_val[studio_rating] > rank_val[orig_rating]:
        pres_gap = True
        pres_notes.append(
            f"Normalized studio lighting ({studio_rating}, std={studio_vis.luminance_contrast_std:.1f}) outperforms "
            f"original viewer presentation ({orig_rating}, std={orig_vis.luminance_contrast_std:.1f}, luma={orig_vis.mean_luminance:.1f})."
        )
    if iso.excluded_calibration_cubes:
        pres_notes.append(
            f"Camera framing improved by isolating calibration cube(s) {iso.excluded_calibration_cubes} "
            f"(scene OBB={iso.complete_scene_obb_min_max:.3f} -> specimen OBB={iso.specimen_only_obb_min_max:.3f})."
        )
    if iso.excluded_floating_labels:
        pres_notes.append(
            f"Floating text/callout meshes detected in raw scene {iso.excluded_floating_labels}."
        )

    dual = DualPresentationMetrics(
        normalized_studio=studio_vis,
        original_viewer=orig_vis,
        original_viewer_rating=orig_rating,
        normalized_studio_rating=studio_rating,
        presentation_gap_detected=pres_gap,
        presentation_notes=pres_notes,
    )

    # 3. Visual Quality Synthesis (never let studio lighting alone upgrade raw poor viewer presentation to EXCELLENT)
    defect_tokens = {d.lower().strip() for d in llm.visual_defects}
    has_floating_text_clutter = bool(iso.excluded_floating_labels) or ("floating_text" in defect_tokens)
    rep_name_mismatch_only = bool(
        llm.consistent_with_requested_specimen is False
        and llm.is_recognizable is True
        and llm.is_genuinely_3d is True
        and llm.suitable_for_educational_exploration is True
        and llm.organism_match != "MISMATCH"
        and llm.anatomy_match != "MISMATCH"
        and verif.verification_status == "VERIFIED_RELEVANT"
        and verif.scientific_match_class in ("REPRESENTATIVE", "SAME_GENUS", "SAME_HIGHER_TAXON")
    )
    if rep_name_mismatch_only:
        concerns.append("vision_broad_catalog_vs_representative_taxon_name")
    specimen_inconsistent = bool(llm.consistent_with_requested_specimen is False and not rep_name_mismatch_only)

    if geometry_quality in ("THIN_OR_FLAT", "INCOMPLETE"):
        visual_quality: VisualQualityRating = "POOR"
    elif not llm.executed:
        visual_quality = "POOR" if studio_rating == "POOR" else "UNVERIFIED"
    elif llm.is_recognizable is False or specimen_inconsistent:
        visual_quality = "POOR"
    elif studio_rating == "POOR":
        visual_quality = "POOR"
    elif pres_gap and orig_rating in ("POOR", "ACCEPTABLE"):
        # e.g., MUS-318 Larynx looks clear in normalized 3-point lighting, weak in raw default viewer
        visual_quality = "ACCEPTABLE" if (orig_rating == "POOR" or studio_vis.color_saturation_mean < 0.05) else "GOOD"
        concerns.append("original_viewer_presentation_needs_enhancement")
    elif studio_rating == "ACCEPTABLE" or llm.suggested_visual_rating == "ACCEPTABLE" or has_floating_text_clutter:
        visual_quality = "ACCEPTABLE"
        if has_floating_text_clutter:
            concerns.append("baked_floating_text_clutter_in_source_glb")
    else:
        visual_quality = "EXCELLENT" if (studio_rating == "EXCELLENT" and llm.suggested_visual_rating == "EXCELLENT" and not pres_gap) else "GOOD"

    # 4. Label Readiness (corroborated evidence; do not hallucinate ALREADY_LABELLED on plain scans)
    clean_sem_names = [n for n in geom.semantic_node_names if not n.lower().endswith((".fbx", ".obj", ".stl", ".ply"))]
    has_real_part_hierarchy = len(clean_sem_names) >= 2
    title_desc_label_cue = any(
        c in ("anatomical labels", "labeled anatomy", "labelled anatomy", "with labels", "annotated")
        for c in label_cues
    )
    if has_floating_text_clutter:
        # Unremovable baked/floating 3D text slabs interfere with clickable viewer annotations
        label_readiness: LabelReadinessClass = "DIFFICULT_TO_ANNOTATE"
        concerns.append("floating_3d_text_meshes_obstruct_clean_annotations")
    elif has_real_part_hierarchy or (llm.labels_already_present is True and title_desc_label_cue):
        label_readiness = "ALREADY_LABELLED"
        strengths.append(f"Corroborated multi-part/labelled structure ({len(clean_sem_names)} semantic parts)")
    elif geometry_quality == "UNVERIFIED" or not llm.executed:
        label_readiness = "UNVERIFIED"
    elif (
        geometry_quality == "GENUINE_3D"
        and visual_quality in ("EXCELLENT", "GOOD", "ACCEPTABLE")
        and llm.is_recognizable is True
        and tech.triangle_count >= 5_000
    ):
        label_readiness = "ANNOTATION_READY"
        strengths.append("Genuine volumetric specimen suitable for interactive museum annotations")
    else:
        label_readiness = "DIFFICULT_TO_ANNOTATE"

    org_match = llm.organism_match if (llm.executed and llm.organism_match != "UNKNOWN") else verif.organism_match
    anat_match = llm.anatomy_match if (llm.executed and llm.anatomy_match != "UNKNOWN") else verif.anatomy_match

    # 5. Final Curator Suitability (conflict -> NEEDS_MANUAL_REVIEW; high poly alone does NOT reject!)
    if (
        geometry_quality in ("THIN_OR_FLAT", "INCOMPLETE")
        or visual_quality == "POOR"
        or llm.is_recognizable is False
        or specimen_inconsistent
        or org_match == "MISMATCH"
        or anat_match == "MISMATCH"
    ):
        suitability: CuratorSuitabilityClass = "REJECT"
    elif (
        not evidence_consistent
        or iso.uncertain_isolation
        or geometry_quality in ("POSSIBLE_DEFECT", "UNVERIFIED")
        or visual_quality == "UNVERIFIED"
        or opening_assess in ("POSSIBLE_SCAN_DEFECT", "UNCERTAIN_MANUAL_REVIEW")
        or llm.confidence < 0.70
    ):
        suitability = "NEEDS_MANUAL_REVIEW"
    elif (
        pres_gap
        or has_floating_text_clutter
        or iso.excluded_calibration_cubes
        or geom.excessive_poly_complexity
        or visual_quality == "ACCEPTABLE"
        or "achromatic_uncolored_surface" in " ".join(studio_vis.visibility_flags)
    ):
        # Genuine 3D specimen needing visual/material/decimation/cropping derivative (never modifies original!)
        suitability = "NEEDS_OPTIMIZATION"
    else:
        suitability = "MUSEUM_READY_CANDIDATE"

    p61_vis = prior_6_1.visual_quality if prior_6_1 else "UNVERIFIED"
    p61_geom = prior_6_1.geometry_quality if prior_6_1 else "UNVERIFIED"
    p61_open = prior_6_1.opening_assessment if prior_6_1 else "UNCERTAIN_MANUAL_REVIEW"
    p61_lbl = prior_6_1.label_readiness if prior_6_1 else "UNVERIFIED"
    p61_suit = prior_6_1.curator_suitability if prior_6_1 else "NEEDS_MANUAL_REVIEW"

    changed = (
        prior_6_1 is not None
        and (
            visual_quality != p61_vis
            or geometry_quality != p61_geom
            or label_readiness != p61_lbl
            or suitability != p61_suit
        )
    )

    return Phase62CalibratedAssessmentRecord(
        candidate_id=cand.candidate_id,
        reference_id=ident.reference_id,
        batch_id="",
        item_name=ident.original_name,
        source_name=cand.source_name,
        source_model_id=cand.source_model_id,
        model_title=cand.model_title,
        scientific_match_class=verif.scientific_match_class,
        scientific_verification_status=verif.verification_status,
        organism_match=org_match,
        anatomy_match=anat_match,
        license_classification=verif.license_classification,
        technical_status=tech.technical_status,
        manual_museum_approval=manual_approval,  # type: ignore[arg-type]
        phase6_1_visual_quality=p61_vis,
        phase6_1_geometry_quality=p61_geom,
        phase6_1_opening_assessment=p61_open,
        phase6_1_label_readiness=p61_lbl,
        phase6_1_curator_suitability=p61_suit,
        visual_quality=visual_quality,
        geometry_quality=geometry_quality,
        opening_assessment=opening_assess,
        label_readiness=label_readiness,
        curator_suitability=suitability,
        geometry_metrics=geom,
        specimen_isolation=iso,
        dual_presentation=dual,
        multimodal_review=llm,
        educational_label_cues=label_cues,
        evidence_consistent=evidence_consistent,
        conflict_notes=conflict_notes,
        quality_concerns=list(dict.fromkeys(concerns)),
        quality_strengths=list(dict.fromkeys(strengths)),
        before_after_changed=changed,
        calibration_reason=calibration_reason,
        assessed_at=datetime.now(timezone.utc).isoformat(),
    )
