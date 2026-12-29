"""Stage C: Qwen Vision preview verification using cached preview images only (never 3D files)."""

from __future__ import annotations

import httpx
from pydantic import BaseModel, Field

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord
from src.curation.preview_cache import (
    PREVIEWS_CACHE_DIR,
    fetch_or_get_cached_preview,
    load_cached_image_base64,
)
from src.curation.store import CurationStore
from src.curation.verification_models import PreviewCacheEntry, VisualVerificationResult
from src.llm_client import query_ollama_json

VISION_PROMPT_VERSION = "vision_v2"


class VisualLLMOutput(BaseModel):
    """Constrained JSON schema expected from Stage C visual verification."""

    is_biological_asset: bool
    is_actual_3d_preview: bool
    is_decorative_or_game_asset: bool
    is_slide_poster_or_2d: bool
    visible_subject: str
    visible_anatomy: str
    matches_requested_organism: bool | None
    matches_requested_anatomy: bool | None
    preview_sufficient_evidence: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    reasoning: str = ""


_VISION_SYSTEM = (
    "You are a scientific museum curator inspecting a single preview thumbnail of a candidate 3D model. "
    "Evaluate strictly what is visible in the image. Note that real museum photogrammetry thumbnails often show "
    "top-down specimen photographs on white or studio backgrounds — set is_actual_3d_preview=true for genuine "
    "3D model renders and specimen photogrammetry thumbnails, and set is_slide_poster_or_2d=true ONLY for "
    "2D PowerPoint slides, posters, text charts, or flat illustrations. Do NOT set matches_requested_organism=false "
    "merely because an unlabeled CT skull/bone scan lacks fur or depicts a valid subspecies; set true or null with "
    "preview_sufficient_evidence=false if uncertain. Reject decorative jewelry, cyberpunk/game characters, cartoons, "
    "slides, and clearly mismatched anatomy/species. Never claim hidden organs are visible. Reply ONLY with valid JSON."
)


def _build_vision_prompt(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> str:
    target = identity.anatomical_target or "whole organism"
    sci = identity.accepted_scientific_name or identity.scientific_name or "not established"
    return (
        f"REQUESTED MUSEUM SPECIMEN:\n"
        f"- Original Item Name: {identity.original_name}\n"
        f"- Identity Type: {identity.identity_type}\n"
        f"- Asset Class: {identity.asset_class}\n"
        f"- Expected Organism: {identity.normalized_common_name or identity.original_name} ({sci})\n"
        f"- Expected Anatomical Structure: {target}\n\n"
        f"CANDIDATE METADATA CONTEXT:\n"
        f"- Source: {candidate.source_name}\n"
        f"- Candidate Title: {candidate.model_title}\n\n"
        "Inspect the preview image (keep reasoning under 18 words, max 2 items per list) and return ONLY JSON:\n"
        "{\n"
        '  "is_biological_asset": true | false,\n'
        '  "is_actual_3d_preview": true | false,\n'
        '  "is_decorative_or_game_asset": true | false,\n'
        '  "is_slide_poster_or_2d": true | false,\n'
        '  "visible_subject": "what organism or object is actually visible",\n'
        '  "visible_anatomy": "whole organism, skull, heart, eye, jaw, bone, prop, slide, etc.",\n'
        '  "matches_requested_organism": true | false | null,\n'
        '  "matches_requested_anatomy": true | false | null,\n'
        '  "preview_sufficient_evidence": true | false,\n'
        '  "confidence": 0.0_to_1.0,\n'
        '  "evidence": ["concise visual observations"],\n'
        '  "concerns": ["visual concerns or mismatches"],\n'
        '  "reasoning": "1-2 sentence explanation grounded in the visible image"\n'
        "}"
    )


async def verify_candidate_visual(
    http_client: httpx.AsyncClient,
    ollama_client: httpx.AsyncClient,
    store: CurationStore,
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
    preview_entry: PreviewCacheEntry | None = None,
    *,
    cache_stats: dict[str, int] | None = None,
    bypass_cache: bool = False,
) -> VisualVerificationResult:
    """Safely fetch preview image and inspect it with local Qwen vision."""
    if not candidate.preview_image_url:
        return VisualVerificationResult(
            executed=False,
            preview_available=False,
            preview_status="UNAVAILABLE",
            preview_sufficient_evidence=False,
            concerns=["no_preview_url"],
            reasoning="No preview image URL available from source repository.",
        )

    entry = preview_entry or await fetch_or_get_cached_preview(
        http_client, store, candidate.preview_image_url, cache_dir=PREVIEWS_CACHE_DIR
    )
    if entry.fetch_status != "OK":
        status_map = {
            "UNAVAILABLE": "UNAVAILABLE",
            "FETCH_FAILED": "FETCH_FAILED",
            "UNSUPPORTED_FORMAT": "UNSUPPORTED_FORMAT",
            "TOO_LARGE": "UNSUPPORTED_FORMAT",
        }
        return VisualVerificationResult(
            executed=False,
            preview_available=False,
            preview_status=status_map.get(entry.fetch_status, "FETCH_FAILED"),  # type: ignore[arg-type]
            preview_url=entry.preview_url,
            concerns=[f"preview_{entry.fetch_status.lower()}"],
            reasoning=entry.error_message or "Preview retrieval failed.",
            error=entry.error_message,
        )

    img_b64 = load_cached_image_base64(entry)
    if not img_b64:
        return VisualVerificationResult(
            executed=False,
            preview_available=False,
            preview_status="FETCH_FAILED",
            preview_url=entry.preview_url,
            concerns=["preview_cache_file_missing"],
            reasoning="Cached preview file missing on disk.",
            error="Cached preview file missing on disk.",
        )

    prompt = _build_vision_prompt(identity, candidate)
    try:
        raw = await query_ollama_json(
            client=ollama_client,
            prompt=prompt,
            system_prompt=_VISION_SYSTEM,
            images_b64=[img_b64],
            temperature=0.1,
            num_predict=512,
            response_model=VisualLLMOutput,
            store=store,
            cache_task="phase4_visual",
            prompt_version=VISION_PROMPT_VERSION,
            image_hashes=[entry.image_sha256] if entry.image_sha256 else None,
            cache_stats=cache_stats,
            bypass_cache=bypass_cache,
        )
        raw["executed"] = True
        raw["preview_available"] = True
        raw["preview_status"] = "VERIFIED"
        raw["preview_url"] = entry.preview_url
        raw["image_sha256"] = entry.image_sha256
        raw["perceptual_hash"] = entry.perceptual_hash
        return VisualVerificationResult.model_validate(raw)
    except Exception as exc:
        return VisualVerificationResult(
            executed=False,
            preview_available=True,
            preview_status="VISION_ERROR",
            preview_url=entry.preview_url,
            image_sha256=entry.image_sha256,
            perceptual_hash=entry.perceptual_hash,
            preview_sufficient_evidence=False,
            concerns=["vision_inference_failed"],
            reasoning="",
            error=f"{type(exc).__name__}: {exc}"[:220],
        )
