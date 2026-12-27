"""Validated Pydantic schemas for Phase 3 multi-source 3D model discovery."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SourceName = Literal["sketchfab", "morphosource", "smithsonian_3d", "morphomuseum"]

DownloadableStatus = Literal[
    "downloadable",
    "not_downloadable",
    "external_dataset_reference",
    "unknown",
]

CandidateStatus = Literal[
    "RETAINED_FOR_VERIFICATION",
    "FILTERED_OUT_INITIAL",
    "NEEDS_MANUAL_REVIEW",
]


def make_candidate_id(reference_id: str, source_name: str, source_model_id: str) -> str:
    """Deterministic unique candidate ID scoped to (reference_id, source_name, source_model_id)."""
    raw = f"{reference_id}::{source_name}::{source_model_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


class DiscoveredCandidate(BaseModel):
    """Normalized 3D asset discovery candidate (DISCOVERY ONLY — no downloaded files)."""

    candidate_id: str
    reference_id: str
    source_name: SourceName
    source_model_id: str
    model_title: str
    model_description: str | None = None
    creator: str | None = None
    model_url: str
    preview_image_url: str | None = None
    license: str | None = None
    downloadable_status: DownloadableStatus = "unknown"
    source_category: str | None = None
    source_tags: list[str] = Field(default_factory=list)
    source_taxonomy: dict[str, Any] = Field(default_factory=dict)

    matched_common_name: str | None = None
    matched_scientific_name: str | None = None
    matched_anatomical_target: str | None = None
    identity_type: str
    asset_class: str
    query_used: str
    discovery_timestamp: str
    metadata_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    initial_match_signals: dict[str, Any] = Field(default_factory=dict)
    candidate_status: CandidateStatus = "RETAINED_FOR_VERIFICATION"

    @field_validator("reference_id", "source_model_id", "model_title", "model_url", mode="before")
    @classmethod
    def _require_non_empty(cls, v: Any) -> str:
        s = str(v or "").strip()
        if not s:
            raise ValueError("Required candidate field must not be empty")
        return s

    @field_validator("source_tags", mode="after")
    @classmethod
    def _dedupe_tags(cls, tags: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in tags:
            cleaned = str(t or "").strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                out.append(cleaned)
        return out


class SourceSearchError(BaseModel):
    """Structured record of an API/source error without crashing discovery."""

    reference_id: str
    source_name: SourceName
    query_used: str
    error_type: str
    status_code: int | None = None
    message: str
    timestamp: str
