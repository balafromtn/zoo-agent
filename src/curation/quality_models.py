"""Phase 6.1 Pydantic schemas for independent museum-grade visual, geometry, and label quality."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .stage5_models import ManualApprovalStatus, TechnicalStatus
from .verification_models import MatchDecision

VisualQualityRating = Literal["EXCELLENT", "GOOD", "ACCEPTABLE", "POOR", "UNVERIFIED"]
GeometryQualityClass = Literal[
    "GENUINE_3D",
    "THIN_OR_FLAT",
    "INCOMPLETE",
    "POSSIBLE_DEFECT",
    "UNVERIFIED",
]
OpeningAssessment = Literal[
    "NONE_OR_WATERTIGHT",
    "ANATOMICALLY_EXPECTED_OPENINGS",
    "POSSIBLE_SCAN_DEFECT",
    "MISSING_GEOMETRY_SUSPECTED",
    "UNCERTAIN_MANUAL_REVIEW",
]
LabelReadinessClass = Literal[
    "ALREADY_LABELLED",
    "ANNOTATION_READY",
    "DIFFICULT_TO_ANNOTATE",
    "UNVERIFIED",
]
CuratorSuitabilityClass = Literal[
    "MUSEUM_READY_CANDIDATE",
    "NEEDS_OPTIMIZATION",
    "NEEDS_MANUAL_REVIEW",
    "REJECT",
]


class GeometryQualityMetrics(BaseModel):
    """Deterministic volumetric, topological, and floating-fragment inspection metrics."""

    obb_dimensions: list[float] = Field(default_factory=list)
    obb_flatness_min_max_ratio: float = 0.0
    obb_flatness_min_mid_ratio: float = 0.0
    dominant_normal_planarity: float = 0.0
    watertight_mesh_share: float = 0.0
    open_boundary_edge_ratio: float = 0.0
    non_manifold_edge_count: int = 0
    degenerate_face_ratio: float = 0.0
    connected_component_count: int = 0
    submesh_count: int = 0
    tiny_fragment_count: int = 0
    largest_component_area_share: float = 0.0
    floating_label_suspected: bool = False
    thin_or_flat_suspected: bool = False
    excessive_poly_complexity: bool = False
    semantic_node_names: list[str] = Field(default_factory=list)
    has_semantic_part_names: bool = False
    material_count: int = 0
    texture_count: int = 0
    opening_assessment: OpeningAssessment = "UNCERTAIN_MANUAL_REVIEW"
    geometry_quality: GeometryQualityClass = "UNVERIFIED"
    geometry_flags: list[str] = Field(default_factory=list)


class RenderVisibilityMetrics(BaseModel):
    """Measured studio render readability metrics (non-destructive check)."""

    views_rendered: dict[str, str] = Field(default_factory=dict)
    mean_luminance: float = 0.0
    luminance_contrast_std: float = 0.0
    foreground_coverage_ratio: float = 0.0
    color_saturation_mean: float = 0.0
    low_visibility_suspected: bool = False
    visibility_flags: list[str] = Field(default_factory=list)


class MultimodalQualityLLMResult(BaseModel):
    """Structured Qwen vision assessment across standardized multi-angle Blender studio renders."""

    executed: bool = False
    visible_object: str = ""
    is_recognizable: bool | None = None
    is_genuinely_3d: bool | None = None
    consistent_with_requested_specimen: bool | None = None
    anatomical_parts_distinguishable: bool | None = None
    suitable_for_educational_exploration: bool | None = None
    visual_defects: list[str] = Field(default_factory=list)
    labels_already_present: bool | None = None
    organism_match: MatchDecision = "UNKNOWN"
    anatomy_match: MatchDecision = "UNKNOWN"
    suggested_visual_rating: VisualQualityRating = "UNVERIFIED"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    error: str | None = None


class MuseumQualityAssessmentRecord(BaseModel):
    """Complete independent Phase 6.1 quality record for one staged 3D asset."""

    candidate_id: str
    reference_id: str
    batch_id: str
    item_name: str
    source_name: str
    source_model_id: str
    model_title: str

    # Preserved independent upstream statuses (NEVER collapsed together)
    scientific_match_class: str
    scientific_verification_status: str
    organism_match: MatchDecision
    anatomy_match: MatchDecision
    license_classification: str
    technical_status: TechnicalStatus
    manual_museum_approval: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"

    # Phase 6.1 independent quality classifications
    visual_quality: VisualQualityRating = "UNVERIFIED"
    geometry_quality: GeometryQualityClass = "UNVERIFIED"
    opening_assessment: OpeningAssessment = "UNCERTAIN_MANUAL_REVIEW"
    label_readiness: LabelReadinessClass = "UNVERIFIED"
    curator_suitability: CuratorSuitabilityClass = "NEEDS_MANUAL_REVIEW"

    # Detailed sub-assessments & evidence
    geometry_metrics: GeometryQualityMetrics
    render_visibility: RenderVisibilityMetrics
    multimodal_review: MultimodalQualityLLMResult = Field(default_factory=MultimodalQualityLLMResult)
    multiview_strip_path: str | None = None
    educational_label_cues: list[str] = Field(default_factory=list)
    quality_concerns: list[str] = Field(default_factory=list)
    quality_strengths: list[str] = Field(default_factory=list)
    assessment_summary: str = ""
    assessed_at: str


class SpecimenIsolationReport(BaseModel):
    """Conservative separation between biological specimen meshes and auxiliary cubes/labels."""

    isolation_applied: bool = False
    uncertain_isolation: bool = False
    total_scene_instances: int = 0
    specimen_mesh_names: list[str] = Field(default_factory=list)
    preserved_small_appendages: list[str] = Field(default_factory=list)
    excluded_calibration_cubes: list[str] = Field(default_factory=list)
    excluded_floating_labels: list[str] = Field(default_factory=list)
    excluded_auxiliary_meshes: list[str] = Field(default_factory=list)

    complete_scene_obb_dims: list[float] = Field(default_factory=list)
    complete_scene_obb_min_max: float = 0.0
    specimen_only_obb_dims: list[float] = Field(default_factory=list)
    specimen_only_obb_min_max: float = 0.0
    specimen_only_normal_planarity: float = 0.0
    individual_substantial_mesh_ratios: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DualPresentationMetrics(BaseModel):
    """Independent evaluation of Normalized Studio vs Original-Material Viewer presentations."""

    normalized_studio: RenderVisibilityMetrics = Field(default_factory=RenderVisibilityMetrics)
    original_viewer: RenderVisibilityMetrics = Field(default_factory=RenderVisibilityMetrics)
    original_viewer_rating: VisualQualityRating = "UNVERIFIED"
    normalized_studio_rating: VisualQualityRating = "UNVERIFIED"
    presentation_gap_detected: bool = False
    presentation_notes: list[str] = Field(default_factory=list)


class Phase62CalibratedAssessmentRecord(BaseModel):
    """Additive Phase 6.2 calibrated quality record with before/after comparison."""

    candidate_id: str
    reference_id: str
    batch_id: str
    item_name: str
    source_name: str
    source_model_id: str
    model_title: str

    # Independent upstream statuses
    scientific_match_class: str
    scientific_verification_status: str
    organism_match: MatchDecision
    anatomy_match: MatchDecision
    license_classification: str
    technical_status: TechnicalStatus
    manual_museum_approval: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"

    # Prior Phase 6.1 snapshot (preserved for before/after trace)
    phase6_1_visual_quality: VisualQualityRating = "UNVERIFIED"
    phase6_1_geometry_quality: GeometryQualityClass = "UNVERIFIED"
    phase6_1_opening_assessment: OpeningAssessment = "UNCERTAIN_MANUAL_REVIEW"
    phase6_1_label_readiness: LabelReadinessClass = "UNVERIFIED"
    phase6_1_curator_suitability: CuratorSuitabilityClass = "NEEDS_MANUAL_REVIEW"

    # Calibrated Phase 6.2 classifications
    visual_quality: VisualQualityRating = "UNVERIFIED"
    geometry_quality: GeometryQualityClass = "UNVERIFIED"
    opening_assessment: OpeningAssessment = "UNCERTAIN_MANUAL_REVIEW"
    label_readiness: LabelReadinessClass = "UNVERIFIED"
    curator_suitability: CuratorSuitabilityClass = "NEEDS_MANUAL_REVIEW"

    geometry_metrics: GeometryQualityMetrics
    specimen_isolation: SpecimenIsolationReport = Field(default_factory=SpecimenIsolationReport)
    dual_presentation: DualPresentationMetrics = Field(default_factory=DualPresentationMetrics)
    multimodal_review: MultimodalQualityLLMResult = Field(default_factory=MultimodalQualityLLMResult)
    isolated_multiview_strip_path: str | None = None
    original_viewer_preview_path: str | None = None

    evidence_consistent: bool = True
    conflict_notes: list[str] = Field(default_factory=list)
    quality_concerns: list[str] = Field(default_factory=list)
    quality_strengths: list[str] = Field(default_factory=list)
    before_after_changed: bool = False
    calibration_reason: str = ""
    assessed_at: str

