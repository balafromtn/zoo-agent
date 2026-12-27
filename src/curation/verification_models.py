"""Validated Pydantic schemas for Phase 4 semantic, visual, licensing, and duplicate verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ScientificMatchClass = Literal[
    "EXACT_SPECIES",
    "SAME_GENUS",
    "SAME_HIGHER_TAXON",
    "REPRESENTATIVE",
    "ANATOMY_MATCH",
    "GENERIC",
    "WRONG_IDENTITY",
    "UNVERIFIED",
]

LicenseClassification = Literal[
    "PUBLIC_DOMAIN",
    "CC0",
    "CC_BY",
    "CC_BY_SA",
    "CC_BY_NC",
    "CC_BY_NC_SA",
    "CC_BY_ND",
    "STANDARD_LICENSE",
    "EDITORIAL_RESTRICTED",
    "UNKNOWN",
    "NOT_APPLICABLE",
]

VerificationStatus = Literal[
    "VERIFIED_RELEVANT",
    "NEEDS_MANUAL_REVIEW",
    "REJECTED_MISMATCH",
    "EXTERNAL_RESEARCH_REFERENCE",
    "UNVERIFIED_NO_PREVIEW",
    "VERIFICATION_ERROR",
]

MatchDecision = Literal["EXACT", "RELATED", "MISMATCH", "GENERIC", "UNKNOWN"]

ScreeningTier = Literal[
    "STRONG_MATCH",
    "POSSIBLE_MATCH",
    "WEAK_MATCH",
    "OBVIOUS_MISMATCH",
    "EXTERNAL_RESEARCH_REFERENCE",
]

PreviewStatus = Literal[
    "VERIFIED",
    "UNAVAILABLE",
    "FETCH_FAILED",
    "UNSUPPORTED_FORMAT",
    "VISION_ERROR",
    "SKIPPED_NOT_SHORTLISTED",
]

DuplicateStatus = Literal["CONFIRMED_DUPLICATE", "POSSIBLE_DUPLICATE", "UNIQUE"]


class MetadataScreeningResult(BaseModel):
    """Stage A deterministic metadata screening output."""

    screening_tier: ScreeningTier
    deterministic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    organism_signal: MatchDecision = "UNKNOWN"
    anatomy_signal: MatchDecision = "UNKNOWN"
    matched_terms: list[str] = Field(default_factory=list)
    mismatch_flags: list[str] = Field(default_factory=list)
    shortlisted_for_semantic: bool = False
    shortlisted_for_vision: bool = False
    educational_label_cues: list[str] = Field(default_factory=list)
    label_priority_tier: int = 4
    notes: str = ""


class SemanticVerificationResult(BaseModel):
    """Stage B Qwen semantic verification validated via Pydantic."""

    executed: bool = False
    organism_match: MatchDecision = "UNKNOWN"
    taxonomic_specificity: Literal[
        "EXACT_SPECIES",
        "SAME_GENUS",
        "SAME_HIGHER_TAXON",
        "REPRESENTATIVE",
        "GENERIC",
        "WRONG",
        "UNKNOWN",
    ] = "UNKNOWN"
    anatomy_match: MatchDecision = "UNKNOWN"
    is_whole_organism_for_organ_request: bool = False
    is_genuine_3d_anatomical_model: bool = True
    is_decorative_or_entertainment: bool = False
    has_misleading_metadata: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    reasoning: str = ""
    error: str | None = None


class VisualVerificationResult(BaseModel):
    """Stage C Qwen Vision preview verification validated via Pydantic."""

    executed: bool = False
    preview_available: bool = False
    preview_status: PreviewStatus = "SKIPPED_NOT_SHORTLISTED"
    preview_url: str | None = None
    image_sha256: str | None = None
    perceptual_hash: str | None = None
    is_biological_asset: bool | None = None
    is_actual_3d_preview: bool | None = None
    is_decorative_or_game_asset: bool | None = None
    is_slide_poster_or_2d: bool | None = None
    visible_subject: str = ""
    visible_anatomy: str = ""
    matches_requested_organism: bool | None = None
    matches_requested_anatomy: bool | None = None
    preview_sufficient_evidence: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    reasoning: str = ""
    error: str | None = None


class CandidateVerificationRecord(BaseModel):
    """Complete additive Phase 4 verification record for one discovered candidate."""

    candidate_id: str
    reference_id: str
    source_name: str
    source_model_id: str
    model_title: str
    model_url: str
    downloadable_status: str

    metadata_screening: MetadataScreeningResult
    metadata_verification: SemanticVerificationResult = Field(
        default_factory=SemanticVerificationResult
    )
    visual_verification: VisualVerificationResult = Field(
        default_factory=VisualVerificationResult
    )

    organism_match: MatchDecision = "UNKNOWN"
    anatomy_match: MatchDecision = "UNKNOWN"
    scientific_match_class: ScientificMatchClass = "UNVERIFIED"
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "UNVERIFIED_NO_PREVIEW"

    license_classification: LicenseClassification = "UNKNOWN"
    original_license: str | None = None
    license_url: str | None = None

    verification_timestamp: str
    model_name: str
    model_version: str = "ollama-local"
    errors: list[str] = Field(default_factory=list)


class PreviewCacheEntry(BaseModel):
    """Cached preview image fetch/hashing record (never downloads 3D geometry)."""

    preview_url: str
    fetch_status: Literal["OK", "UNAVAILABLE", "FETCH_FAILED", "UNSUPPORTED_FORMAT", "TOO_LARGE"]
    http_status: int | None = None
    content_type: str | None = None
    byte_size: int = 0
    width: int | None = None
    height: int | None = None
    image_sha256: str | None = None
    perceptual_hash: str | None = None
    cached_image_path: str | None = None
    error_message: str | None = None
    fetched_at: str


class DuplicateGroupRecord(BaseModel):
    """Additive cross-source duplicate group preserving every source provenance."""

    group_id: str
    duplicate_status: DuplicateStatus
    match_basis: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    reference_ids: list[str] = Field(default_factory=list)
    source_names: list[str] = Field(default_factory=list)
    source_model_ids: list[str] = Field(default_factory=list)
    provenance: list[dict[str, Any]] = Field(default_factory=list)
