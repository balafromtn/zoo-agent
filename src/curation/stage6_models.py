"""Pydantic schemas for Phase 6 curator approvals, pool reconciliation, and batch expansion."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .stage5_models import DownloadStatus, ManualApprovalStatus, TechnicalStatus


class CuratorReviewRecord(BaseModel):
    """Persistent manual museum curator decision and presentation limitations."""

    candidate_id: str
    reference_id: str
    source_name: str
    source_model_id: str
    batch_id: str
    manual_museum_approval: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"
    presentation_limitations: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""
    reviewed_at: str


class ExpansionReconciliationSummary(BaseModel):
    """Authoritative SQLite reconciliation of eligible 3D assets before batch selection."""

    reconciled_at: str
    verified_relevant_candidate_rows: int
    eligible_auto_download_candidate_rows: int
    unique_eligible_assets_total: int
    already_downloaded_unique_assets: int
    excluded_unresolved_duplicate_assets: int
    excluded_missing_provenance_or_url_assets: int
    excluded_non_downloadable_assets: int
    remaining_eligible_unique_assets: int
    remaining_by_source: dict[str, int] = Field(default_factory=dict)
    remaining_by_match_class: dict[str, int] = Field(default_factory=dict)
    remaining_by_license: dict[str, int] = Field(default_factory=dict)
    duplicate_conflict_details: list[str] = Field(default_factory=list)
    prior_audit_expected_total: int = 106
    prior_audit_expected_remaining: int = 96
    reconciliation_delta_note: str = ""


class BatchSelectionEntry(BaseModel):
    """One prioritized unique eligible candidate selected for a Phase 6 staging batch."""

    batch_id: str
    batch_slot: int
    selection_priority_tier: str
    selection_reason: str
    reference_id: str
    additional_reference_ids: list[str] = Field(default_factory=list)
    covers_new_reference: bool = True

    item_name: str
    identity_type: str
    anatomical_target: str | None = None
    candidate_id: str
    source_name: str
    source_model_id: str
    model_title: str
    creator: str | None = None
    model_url: str

    # Organism & anatomical dimensions kept separate (Rule 5)
    organism_match: str
    anatomy_match: str
    scientific_match_class: str
    specimen_presentation_label: str
    partial_or_isolated_structure: str | None = None
    verification_status: str
    verification_confidence: float

    license_classification: str
    original_license: str | None = None
    license_url: str | None = None
    downloadable_status: str
    vertex_count_meta: int | None = None
    face_count_meta: int | None = None


class BatchAssetReviewRecord(BaseModel):
    """Combined Phase 6 batch review record keeping scientific, license, download, technical & manual states separate."""

    batch_id: str
    batch_slot: int
    selection_priority_tier: str
    reference_id: str
    additional_reference_ids: list[str] = Field(default_factory=list)
    item_name: str
    candidate_id: str
    source_name: str
    source_model_id: str
    model_title: str
    creator: str | None = None
    model_url: str

    # 1. Scientific identity & anatomical correspondence kept strictly separate
    organism_match: str
    anatomy_match: str
    scientific_match_class: str
    specimen_presentation_label: str
    partial_or_isolated_structure: str | None = None
    scientific_verification_status: str

    # 2. License eligibility & provenance
    license_classification: str
    original_license: str | None = None
    license_url: str | None = None
    attribution_required: bool = True
    source_attribution: str = ""
    license_eligible_for_auto_download: bool = True

    # 3. Download status & file integrity metadata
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

    # 5. Manual museum approval
    manual_museum_approval: ManualApprovalStatus = "PENDING_CURATOR_REVIEW"
    presentation_limitations: list[str] = Field(default_factory=list)
