"""Pydantic schemas for Phase 5 controlled 3D downloading, staging manifest, and technical validation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DownloadStatus = Literal[
    "DOWNLOADED",
    "SKIPPED_EXISTING",
    "BLOCKED_LICENSE",
    "BLOCKED_UNVERIFIED",
    "FAILED_AUTH",
    "FAILED_RATE_LIMIT",
    "FAILED_OVERSIZED",
    "FAILED_DISK_SPACE",
    "FAILED_HTTP",
    "FAILED_NETWORK",
    "FAILED_CHECKSUM",
    "UNAVAILABLE",
]

TechnicalStatus = Literal[
    "TECHNICAL_PASS",
    "TECHNICAL_WARN",
    "TECHNICAL_FAIL",
    "NOT_VALIDATED",
]

PolyComplexityTier = Literal["LOW", "MEDIUM", "HIGH", "EXCESSIVE", "UNKNOWN"]

ManualApprovalStatus = Literal["PENDING_CURATOR_REVIEW", "APPROVED", "REJECTED"]


class PilotSelectionEntry(BaseModel):
    """One manually curated candidate selected in Stage A for the 10-asset pilot."""

    pilot_slot: int
    pilot_category: str
    reference_id: str
    additional_reference_ids: list[str] = Field(default_factory=list)
    item_name: str
    identity_type: str
    anatomical_target: str | None = None

    candidate_id: str
    source_name: str
    source_model_id: str
    model_title: str
    creator: str | None = None
    model_url: str

    scientific_match_class: str
    verification_status: str
    verification_confidence: float
    license_classification: str
    original_license: str | None = None
    license_url: str | None = None
    downloadable_status: str
    vertex_count_meta: int | None = None
    face_count_meta: int | None = None
    selection_rationale: str


class DownloadAttemptRecord(BaseModel):
    """SQLite-persisted Stage B/C download and staging record (never modifies models_3d)."""

    candidate_id: str
    reference_id: str
    source_name: str
    source_model_id: str
    download_status: DownloadStatus
    download_url: str | None = None
    resolved_format: str | None = None
    declared_byte_size: int = 0
    byte_size: int = 0
    sha256: str | None = None
    local_path: str | None = None
    extracted_mesh_path: str | None = None
    http_status: int | None = None
    resumed_partial_bytes: int = 0
    retry_count: int = 0
    error_message: str | None = None
    downloaded_at: str
    provenance: dict[str, Any] = Field(default_factory=dict)


class TechnicalValidationResult(BaseModel):
    """Stage D geometry inspection result from trimesh + Blender 5.3.1 headless."""

    candidate_id: str
    reference_id: str
    staged_file_path: str | None = None
    inspected_mesh_path: str | None = None
    file_integrity_ok: bool = False
    supported_format: bool = False
    gltf_glb_valid: bool | None = None
    trimesh_loaded: bool = False
    blender_loaded: bool = False

    mesh_count: int = 0
    scene_node_count: int = 0
    vertex_count: int = 0
    triangle_count: int = 0
    is_empty_or_degenerate: bool = True
    bounding_box_min: list[float] = Field(default_factory=list)
    bounding_box_max: list[float] = Field(default_factory=list)
    bounding_box_dimensions: list[float] = Field(default_factory=list)

    material_count: int = 0
    texture_count: int = 0
    missing_textures_count: int = 0
    has_duplicate_geometry_hint: bool = False
    excessive_poly_complexity: bool = False
    poly_complexity_tier: PolyComplexityTier = "UNKNOWN"

    rendered_preview_path: str | None = None
    blender_version: str | None = None
    technical_status: TechnicalStatus = "NOT_VALIDATED"
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    validation_duration_seconds: float = 0.0
    validated_at: str


class PilotAssetReviewRecord(BaseModel):
    """Combined Stage E summary strictly separating scientific, legal, download, technical, and manual status."""

    pilot_slot: int
    pilot_category: str
    reference_id: str
    additional_reference_ids: list[str] = Field(default_factory=list)
    item_name: str
    candidate_id: str
    source_name: str
    source_model_id: str
    model_title: str
    creator: str | None = None
    model_url: str

    # 1. Scientific verification (preserved verbatim — REPRESENTATIVE never upgraded to EXACT_SPECIES)
    scientific_verification_status: str
    scientific_match_class: str
    # 2. License eligibility & provenance
    license_classification: str
    original_license: str | None = None
    license_url: str | None = None
    attribution_required: bool = True
    source_attribution: str = ""
    license_eligible_for_auto_download: bool = True
    # 3. Download status & file metadata
    download_status: DownloadStatus
    local_staged_path: str | None = None
    inspected_mesh_path: str | None = None
    file_format: str | None = None
    byte_size: int = 0
    sha256: str | None = None
    downloaded_at: str | None = None
    # 4. Technical validation
    technical_status: TechnicalStatus
    mesh_count: int = 0
    vertex_count: int = 0
    triangle_count: int = 0
    material_count: int = 0
    texture_count: int = 0
    missing_textures_count: int = 0
    rendered_preview_path: str | None = None
    technical_warnings: list[str] = Field(default_factory=list)
    technical_errors: list[str] = Field(default_factory=list)
    # 5. Manual museum approval (NEVER auto-approved)
    manual_museum_approval: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"
