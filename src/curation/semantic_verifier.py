"""Stage B: Qwen text semantic verification of shortlisted candidate metadata."""

from __future__ import annotations

from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord
from src.curation.verification_models import MatchDecision, SemanticVerificationResult
from src.llm_client import query_ollama_json

SEMANTIC_PROMPT_VERSION = "semantic_v2"


class SemanticLLMOutput(BaseModel):
    """Constrained JSON schema expected from Stage B semantic verification."""

    organism_match: MatchDecision
    taxonomic_specificity: Literal[
        "EXACT_SPECIES",
        "SAME_GENUS",
        "SAME_HIGHER_TAXON",
        "REPRESENTATIVE",
        "GENERIC",
        "WRONG",
        "UNKNOWN",
    ]
    anatomy_match: MatchDecision
    depicts_entire_body_without_requested_organ: bool
    is_genuine_3d_anatomical_model: bool
    is_decorative_or_entertainment: bool
    has_misleading_metadata: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    reasoning: str = ""


_SEMANTIC_SYSTEM = (
    "You are a scientific museum curator evaluating 3D model metadata for a university zoology museum. "
    "Evaluate ONLY what is supported by the candidate metadata provided. NEVER invent taxonomy or biological "
    "facts not present in the metadata. Reject decorative objects, game assets, cyberpunk characters, "
    "jewelry, presentation slides, and beginner practice models ONLY when explicit cues appear in title, "
    "description, tags, or category — do NOT mark is_decorative_or_entertainment=true merely because "
    "the source is Sketchfab or metadata is concise. Distinguish whole organisms from isolated organs, "
    "isolated skulls from complete skeletons (reject skull-only when skeleton is requested), human anatomy "
    "from animal anatomy, and species-level matches from representative higher taxa. Only set "
    "is_whole_organism_for_organ_request=true when a specific organ/skull/jaw/bone (NOT embryo or full-body) "
    "was requested and the candidate depicts an un-dissected whole animal. Reply ONLY with valid JSON matching the schema."
)


def _build_semantic_prompt(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> str:
    target = identity.anatomical_target or "whole organism"
    sci = identity.accepted_scientific_name or identity.scientific_name or "not established"
    desc = (candidate.model_description or "").strip()[:700] or "(none)"
    tags = ", ".join(candidate.source_tags[:20]) or "(none)"
    cat = candidate.source_category or "(none)"
    return (
        f"MUSEUM CATALOGUE REQUIREMENT:\n"
        f"- Original Name: {identity.original_name}\n"
        f"- Category: {identity.original_category}\n"
        f"- Identity Type: {identity.identity_type}\n"
        f"- Asset Class: {identity.asset_class}\n"
        f"- Normalized Organism/Common Name: {identity.normalized_common_name or 'N/A'}\n"
        f"- Accepted Scientific Name: {sci} (rank: {identity.taxonomic_rank or 'N/A'})\n"
        f"- Required Anatomical Target: {target}\n"
        f"- Ambiguity Flags: {', '.join(identity.ambiguity_flags) or 'none'}\n\n"
        f"CANDIDATE 3D MODEL METADATA:\n"
        f"- Source: {candidate.source_name}\n"
        f"- Title: {candidate.model_title}\n"
        f"- Creator: {candidate.creator or 'unknown'}\n"
        f"- Category: {cat}\n"
        f"- Tags: {tags}\n"
        f"- Description: {desc}\n\n"
        "Answer concisely (reasoning under 18 words, max 2 items per list) and return ONLY JSON:\n"
        "{\n"
        '  "organism_match": "EXACT" | "RELATED" | "MISMATCH" | "GENERIC" | "UNKNOWN",\n'
        '  "taxonomic_specificity": "EXACT_SPECIES" | "SAME_GENUS" | "SAME_HIGHER_TAXON" | "REPRESENTATIVE" | "GENERIC" | "WRONG" | "UNKNOWN",\n'
        '  "anatomy_match": "EXACT" | "RELATED" | "MISMATCH" | "GENERIC" | "UNKNOWN",\n'
        '  "depicts_entire_body_without_requested_organ": true | false,\n'
        '  "is_genuine_3d_anatomical_model": true | false,\n'
        '  "is_decorative_or_entertainment": true | false,\n'
        '  "has_misleading_metadata": true | false,\n'
        '  "confidence": 0.0_to_1.0,\n'
        '  "evidence": ["short grounded evidence"],\n'
        '  "concerns": ["short concerns if any"],\n'
        '  "reasoning": "concise 1-sentence explanation"\n'
        "}\n"
        "Set depicts_entire_body_without_requested_organ=false if the asset IS an isolated skull, bone, jaw, or organ."
    )


async def verify_candidate_semantics(
    client: httpx.AsyncClient,
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    *,
    store: Any | None = None,
    cache_stats: dict[str, int] | None = None,
    bypass_cache: bool = False,
) -> SemanticVerificationResult:
    """Run Stage B semantic metadata evaluation via local Qwen with schema validation & caching."""
    prompt = _build_semantic_prompt(identity, candidate)
    try:
        raw = await query_ollama_json(
            client=client,
            prompt=prompt,
            system_prompt=_SEMANTIC_SYSTEM,
            temperature=0.1,
            num_predict=512,
            response_model=SemanticLLMOutput,
            store=store,
            cache_task="phase4_semantic",
            prompt_version=SEMANTIC_PROMPT_VERSION,
            cache_stats=cache_stats,
            bypass_cache=bypass_cache,
        )
        raw["executed"] = True
        if "depicts_entire_body_without_requested_organ" in raw:
            raw["is_whole_organism_for_organ_request"] = bool(
                raw.pop("depicts_entire_body_without_requested_organ")
            )
        return SemanticVerificationResult.model_validate(raw)
    except Exception as exc:
        return SemanticVerificationResult(
            executed=False,
            organism_match="UNKNOWN",
            taxonomic_specificity="UNKNOWN",
            anatomy_match="UNKNOWN",
            confidence=0.0,
            concerns=["semantic_verification_failed"],
            reasoning="",
            error=f"{type(exc).__name__}: {exc}"[:220],
        )
