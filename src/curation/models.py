"""Validated Pydantic schemas for Phase 2 scientific identity resolution."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ResolutionStatus = Literal[
    "RESOLVED",
    "PARTIALLY_RESOLVED",
    "AMBIGUOUS",
    "UNRESOLVED",
    "NOT_APPLICABLE",
]

RoutingAction = Literal[
    "identity_resolution",
    "exclude_3d",
    "manual_inspection_queue",
    "unsupported_target",
]

IdentityType = Literal[
    "zoological_species",
    "zoological_higher_taxon",
    "zoological_anatomy",
    "human_anatomy",
    "educational_concept",
    "collection_asset",
    "chart_reference",
    "unresolved",
]

AssetClass = Literal[
    "whole_organism",
    "skeleton",
    "skull",
    "jaw",
    "bone",
    "skeletal_structure",
    "internal_organ",
    "external_organ",
    "anatomical_organ",
    "anatomical_cross_section",
    "educational_model",
    "fossil",
    "other_biological_structure",
]


class ExcelReferenceRow(BaseModel):
    """Raw validated row ingested from Museum_Ready_to_Scrape_Reference.xlsx."""

    reference_id: str
    asset_type: str
    category: str
    item_name: str
    scrape_target: str
    search_reference: str
    routing_action: RoutingAction
    validation_flags: list[str] = Field(default_factory=list)


class NormalizedSpecimenRecord(BaseModel):
    """Normalized scientific search specification produced by Phase 2."""

    model_config = ConfigDict(populate_by_name=True)

    reference_id: str
    asset_type: str = ""
    original_name: str
    original_category: str
    scrape_target: str = ""
    search_reference: str = ""
    routing_action: RoutingAction = "identity_resolution"

    normalized_common_name: str | None = None
    scientific_name: str | None = None
    accepted_scientific_name: str | None = None
    taxonomic_rank: str | None = None
    kingdom: str | None = None
    phylum: str | None = None
    taxon_class: str | None = Field(default=None, alias="class")
    order: str | None = None
    family: str | None = None
    genus: str | None = None
    gbif_usage_key: int | None = None
    gbif_accepted_key: int | None = None

    anatomical_target: str | None = None
    asset_class: AssetClass = "whole_organism"
    identity_type: IdentityType = "unresolved"

    synonyms: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    excluded_concepts: list[str] = Field(default_factory=list)

    identity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    ambiguity_flags: list[str] = Field(default_factory=list)
    resolution_status: ResolutionStatus = "UNRESOLVED"

    @field_validator("reference_id", mode="before")
    @classmethod
    def _non_empty_ref(cls, v: Any) -> str:
        s = str(v or "").strip()
        if not s:
            raise ValueError("reference_id must not be empty")
        return s

    @field_validator("synonyms", "search_queries", "excluded_concepts", "ambiguity_flags", mode="after")
    @classmethod
    def _dedupe_str_list(cls, items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            cleaned = str(item or "").strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                out.append(cleaned)
        return out
