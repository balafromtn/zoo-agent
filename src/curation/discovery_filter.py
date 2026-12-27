"""Conservative initial relevance filter and preliminary classification (Phase 3)."""

from __future__ import annotations

import re
from typing import Any

from src.curation.discovery_models import CandidateStatus, DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# High-confidence non-biological / junk indicators (only applied when matched in context)
_NON_BIO_PHRASES = (
    "ford mustang",
    "mustang cobra",
    "svt cobra",
    "ascari kz1r",
    "westland wasp",
    "grumman j2f",
    "de havilland",
    "vipera one",
    "thermo water bottle",
    "tsunami buoy",
    "letter opener",
    "stirrup-spout vessel",
    "pubg mobile",
    "chrome syndicate",
    "cyberpunk 2077",
    "earthworm jim",
    "20th century fox",
    "powerpoint",
    "ppt slide",
    "keynote slide",
    "infographic slide",
    "ben10",
    "ben 10",
    "minecraft",
    "fortnite",
    "roblox",
    "valorant",
    "overwatch",
    "league of legends",
)

_NON_BIO_SINGLE_TOKENS = {
    "radiator",
    "helicopter",
    "airplane",
    "biplane",
    "supercar",
    "spaceship",
    "statuette",
    "netsuke",
    "cutlery",
    "spoon",
    "widelec",
    "bottle",
    "buoy",
    "cyberpunk",
    "vtuber",
    "waifu",
    "funko",
    "lego",
    "keynote",
    "powerpoint",
}

# Anatomical mismatches: if target is X, explicitly named unrelated body part Y in title
# without X present indicates wrong bone/organ (e.g., calcaneus for skeleton, mandible for placenta)
_UNRELATED_PARTS_MAP: dict[str, set[str]] = {
    "skeleton": {"calcaneus", "heel bone"},
    "placenta": {"mandible", "jawbone", "cranium", "femur"},
    "embryo": {"mandible", "femur", "tibia"},
    "ear": {"cranium", "skull"},
    "eye": {"skull", "cranium", "skeleton"},
    "air bladder": {"jaw", "mandible", "skull"},
    "brain": {"foot", "calcaneus", "femur"},
    "appendix": {"foot", "calcaneus", "femur"},
}

_BIOLOGICAL_CONTEXT_TOKENS = {
    "anatomy", "anatomical", "specimen", "museum", "ct", "microct", "dicect",
    "scan", "zoology", "biology", "biological", "skull", "skeleton", "osteology",
    "heart", "organ", "marine", "fish", "bird", "reptile", "amphibian", "mammal",
    "insect", "crustacean", "mollusc", "cnidaria", "echinoderm", "sponge", "holotype",
    "vertebrate", "invertebrate", "species", "scientific", "taxonomic", "3d",
}


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(str(text or "").lower()) if len(t) >= 3}


def compute_metadata_completeness(candidate: DiscoveredCandidate) -> float:
    """Compute fraction (0.0–1.0) of essential discovery metadata fields populated."""
    checks = [
        bool(candidate.model_title.strip()),
        bool((candidate.model_description or "").strip()),
        bool((candidate.creator or "").strip()),
        bool((candidate.preview_image_url or "").strip()),
        bool((candidate.license or "").strip()),
        bool(candidate.source_tags or candidate.source_taxonomy),
    ]
    return round(sum(checks) / len(checks), 3)


def classify_preliminary_match(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> str:
    """Preliminary classification: EXACT vs REPRESENTATIVE vs GENERIC (not final approval)."""
    title_low = candidate.model_title.lower()
    desc_low = (candidate.model_description or "").lower()
    tax_blob = " ".join(str(v).lower() for v in candidate.source_taxonomy.values() if v)
    haystack = f"{title_low} {desc_low} {tax_blob}"
    hay_toks = _tokens(haystack)

    target = (identity.anatomical_target or "").lower()
    has_target = True
    if target:
        target_toks = _tokens(target)
        has_target = bool(target_toks & hay_toks)

    acc_sci = (identity.accepted_scientific_name or "").lower().strip()
    has_sci = False
    if acc_sci:
        sci_toks = _tokens(acc_sci)
        has_sci = acc_sci in haystack or (len(sci_toks) > 0 and sci_toks.issubset(hay_toks))

    if identity.identity_type in ("zoological_species", "human_anatomy"):
        if has_sci and has_target:
            return "EXACT"
        if identity.identity_type == "human_anatomy" and "human" in hay_toks and has_target:
            return "EXACT"
        if has_sci or has_target:
            return "REPRESENTATIVE"
        return "GENERIC"

    if identity.identity_type in ("zoological_higher_taxon", "zoological_anatomy"):
        if has_sci or has_target:
            return "REPRESENTATIVE"
        return "GENERIC"

    return "GENERIC"


def apply_initial_filter(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> tuple[CandidateStatus, dict[str, Any]]:
    """Conservative initial relevance filter; retains uncertain biological candidates."""
    title_low = candidate.model_title.lower()
    desc_low = (candidate.model_description or "").lower()
    tags_low = " ".join(t.lower() for t in candidate.source_tags)
    combined_text = f"{title_low} {desc_low} {tags_low}"
    title_toks = _tokens(title_low)
    all_toks = _tokens(combined_text)

    # 1. High-confidence non-biological phrase check (cars, planes, games, hardware)
    for phrase in _NON_BIO_PHRASES:
        if phrase in combined_text:
            return "FILTERED_OUT_INITIAL", {
                "filter_reason": f"non_biological_phrase:{phrase}",
                "preliminary_classification": "GENERIC",
            }

    # 2. High-confidence non-biological single-token check in title/tags (unless biology context overrides)
    bad_hits = _NON_BIO_SINGLE_TOKENS & (title_toks | _tokens(tags_low))
    if bad_hits and not (_BIOLOGICAL_CONTEXT_TOKENS & title_toks):
        return "FILTERED_OUT_INITIAL", {
            "filter_reason": f"non_biological_token:{sorted(bad_hits)[0]}",
            "preliminary_classification": "GENERIC",
        }

    # 3. Context-aware check against Phase 2 excluded concepts in title/description
    for excl in identity.excluded_concepts:
        ex_low = excl.lower().strip()
        if ex_low in ("powerpoint slide", "2d infographic", "game character"):
            if ex_low in combined_text:
                return "FILTERED_OUT_INITIAL", {
                    "filter_reason": f"excluded_concept:{ex_low}",
                    "preliminary_classification": "GENERIC",
                }
        elif ex_low in title_low or ex_low in desc_low:
            return "FILTERED_OUT_INITIAL", {
                "filter_reason": f"excluded_concept:{ex_low}",
                "preliminary_classification": "GENERIC",
            }

    # 4. Obvious incompatible anatomical-part check in title
    target_low = (identity.anatomical_target or "").lower()
    if target_low in _UNRELATED_PARTS_MAP:
        target_toks = _tokens(target_low)
        wrong_parts = _UNRELATED_PARTS_MAP[target_low] & title_toks
        if wrong_parts and not (target_toks & title_toks):
            return "FILTERED_OUT_INITIAL", {
                "filter_reason": f"incompatible_anatomical_part:{sorted(wrong_parts)[0]}",
                "preliminary_classification": "GENERIC",
            }

    # 5. Compute preliminary classification and match signals (retain uncertain candidates!)
    prelim = classify_preliminary_match(identity, candidate)
    subj_toks = _tokens(
        f"{identity.normalized_common_name or ''} {identity.accepted_scientific_name or ''} "
        f"{identity.anatomical_target or ''} {identity.original_name}"
    )
    title_overlap = sorted(subj_toks & title_toks)
    all_overlap = sorted(subj_toks & all_toks)

    signals = {
        "preliminary_classification": prelim,
        "title_token_overlap": title_overlap,
        "metadata_token_overlap": all_overlap,
        "has_preview_image": bool(candidate.preview_image_url),
        "has_biological_context": bool(_BIOLOGICAL_CONTEXT_TOKENS & all_toks),
        "filter_reason": None,
    }
    return "RETAINED_FOR_VERIFICATION", signals
