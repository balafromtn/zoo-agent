"""Deterministic licensing classification and strict eligibility policy."""

from __future__ import annotations

import re
from typing import Any

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.verification_models import LicenseClassification

AUTO_DOWNLOAD_ELIGIBLE_LICENSES: frozenset[LicenseClassification] = frozenset(
    {
        "PUBLIC_DOMAIN",
        "CC0",
        "CC_BY",
        "CC_BY_SA",
        "CC_BY_NC",
        "CC_BY_NC_SA",
    }
)

MANUAL_LEGAL_HOLD_LICENSES: frozenset[LicenseClassification] = frozenset(
    {
        "CC_BY_ND",
        "STANDARD_LICENSE",
        "EDITORIAL_RESTRICTED",
        "UNKNOWN",
        "NOT_APPLICABLE",
    }
)


def classify_license(candidate: DiscoveredCandidate) -> tuple[LicenseClassification, str | None, str | None]:
    """Classify source license without inferring reuse rights from UNKNOWN or downloadable status.

    Returns (license_classification, original_license, license_url).
    """
    orig = (candidate.license or "").strip() or None
    lic_url = str(candidate.initial_match_signals.get("license_url") or "").strip() or None

    # MorphoMuseuM Crossref records are journal article references, not verified 3D model files
    if candidate.source_name == "morphomuseum" or candidate.downloadable_status == "external_dataset_reference":
        return "NOT_APPLICABLE", orig, lic_url

    if not orig:
        return "UNKNOWN", None, lic_url

    low = orig.lower()
    norm = re.sub(r"[\s_\-]+", " ", low).strip()

    if "cc0" in norm or "cc zero" in norm or "universal 1.0" in norm:
        return "CC0", orig, lic_url
    if "public domain" in norm:
        return "PUBLIC_DOMAIN", orig, lic_url

    if ("noncommercial" in norm or "by nc nd" in norm or "by-nc-nd" in low) and (
        "noderivs" in norm or "no deriv" in norm or "nd" in norm.split()
    ):
        return "CC_BY_NC_SA" if "sharealike" in norm else "CC_BY_ND", orig, lic_url
    if "noncommercial" in norm or "by nc" in norm or "by-nc" in low:
        if "sharealike" in norm or "sa" in norm.split():
            return "CC_BY_NC_SA", orig, lic_url
        return "CC_BY_NC", orig, lic_url
    if "noderivs" in norm or "no deriv" in norm or "by nd" in norm or "by-nd" in low:
        return "CC_BY_ND", orig, lic_url
    if "sharealike" in norm or "by sa" in norm or "by-sa" in low:
        return "CC_BY_SA", orig, lic_url
    if "cc attribution" in norm or norm == "cc by" or "by 4.0" in norm or "by 3.0" in norm:
        return "CC_BY", orig, lic_url

    if "editorial" in norm:
        return "EDITORIAL_RESTRICTED", orig, lic_url
    if "standard" in norm or "free standard" in norm or "royalty free" in norm:
        return "STANDARD_LICENSE", orig, lic_url
    if "by permission" in norm or "restricted" in norm or "all rights reserved" in norm:
        return "EDITORIAL_RESTRICTED", orig, lic_url

    return "UNKNOWN", orig, lic_url


def evaluate_license_eligibility(
    license_classification: LicenseClassification,
    downloadable_status: str,
) -> dict[str, Any]:
    """Enforce non-commercial educational licensing policy strictly.

    Downloadable status NEVER overrides license eligibility: UNKNOWN, STANDARD_LICENSE,
    EDITORIAL_RESTRICTED, unreviewed CC_BY_ND, and NOT_APPLICABLE are always held out
    of automatic downloading.
    """
    is_dl = downloadable_status == "downloadable"
    is_open_edu = license_classification in AUTO_DOWNLOAD_ELIGIBLE_LICENSES
    eligible_auto = bool(is_dl and is_open_edu)
    hold_legal = license_classification in MANUAL_LEGAL_HOLD_LICENSES

    return {
        "eligible_for_auto_download": eligible_auto,
        "hold_for_manual_legal_review": hold_legal,
        "download_available": is_dl,
        "requires_attribution": license_classification not in ("PUBLIC_DOMAIN", "CC0", "NOT_APPLICABLE"),
        "requires_sharealike": license_classification in ("CC_BY_SA", "CC_BY_NC_SA"),
        "non_commercial_only": license_classification in ("CC_BY_NC", "CC_BY_NC_SA"),
        "no_derivatives": license_classification == "CC_BY_ND",
        "legal_hold_reason": (
            None
            if not hold_legal
            else f"Held for manual legal review: license_classification={license_classification}"
        ),
    }


def build_provenance_metadata(
    candidate: DiscoveredCandidate,
    license_classification: LicenseClassification,
    original_license: str | None,
    license_url: str | None,
) -> dict[str, Any]:
    """Build full source attribution and licensing provenance without fabricating fields."""
    creator = (candidate.creator or "").strip() or None
    creator_url = str(candidate.initial_match_signals.get("creator_url") or "").strip() or None
    lic_label = original_license or license_classification
    if creator:
        attribution = f"{candidate.model_title} by {creator} via {candidate.source_name} ({lic_label})"
    else:
        attribution = f"{candidate.model_title} via {candidate.source_name} ({lic_label})"

    return {
        "source_name": candidate.source_name,
        "source_model_id": candidate.source_model_id,
        "model_title": candidate.model_title,
        "model_url": candidate.model_url,
        "creator": creator,
        "creator_url": creator_url,
        "original_license": original_license,
        "license_classification": license_classification,
        "license_url": license_url,
        "source_attribution": attribution,
    }
