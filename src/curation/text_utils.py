"""Shared text tokenization and identity signature utilities across curation stages."""

from __future__ import annotations

import re

from src.curation.models import NormalizedSpecimenRecord

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(
    text: str,
    *,
    min_len: int = 3,
    stopwords: frozenset[str] | set[str] | None = None,
) -> set[str]:
    """Return lowercase alphanumeric tokens of length >= min_len, optionally excluding stopwords."""
    tokens = {t for t in _WORD_RE.findall(str(text or "").lower()) if len(t) >= min_len}
    if stopwords:
        return tokens - set(stopwords)
    return tokens


def identity_signature(
    identity: NormalizedSpecimenRecord,
    *,
    include_asset_class: bool = False,
) -> tuple[str, ...]:
    """Build a canonical deduplication signature for a normalized specimen identity."""
    if include_asset_class:
        return (
            identity.identity_type,
            identity.asset_class,
            (identity.normalized_common_name or "").lower(),
            (identity.accepted_scientific_name or "").lower(),
            (identity.anatomical_target or "").lower(),
            identity.original_name.lower().strip(),
        )
    return (
        identity.identity_type,
        (identity.normalized_common_name or "").lower(),
        (identity.accepted_scientific_name or "").lower(),
        (identity.anatomical_target or "").lower(),
        identity.original_name.lower().strip(),
    )
