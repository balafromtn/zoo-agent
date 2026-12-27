"""MorphoMuseuM discovery adapter via Crossref REST API (prefix 10.18563)."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

import httpx

from src.config import CONTACT_EMAIL
from src.curation.discovery_models import (
    DiscoveredCandidate,
    SourceSearchError,
    make_candidate_id,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.query_builder import build_adapter_queries
from .base import SourceAdapter

CROSSREF_URL = "https://api.crossref.org/works"
_HTML_RE = re.compile(r"<[^>]+>")


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _HTML_RE.sub("", str(text or ""))).strip()


class MorphoMuseuMAdapter(SourceAdapter):
    """Discover peer-reviewed MorphoMuseuM 3D dataset publications via Crossref API."""

    source_name = "morphomuseum"

    def __init__(self, rows_per_query: int = 5) -> None:
        super().__init__(concurrency=2, min_delay=0.25, max_delay=0.5)
        self.rows_per_query = rows_per_query

    async def discover(
        self,
        client: httpx.AsyncClient,
        identity: NormalizedSpecimenRecord,
    ) -> tuple[list[DiscoveredCandidate], list[SourceSearchError]]:
        # MorphoMuseuM focuses on biological / anatomical 3D datasets
        if identity.identity_type in ("educational_concept", "chart_reference"):
            return [], []

        queries = build_adapter_queries(identity, self.source_name)
        candidates: list[DiscoveredCandidate] = []
        errors: list[SourceSearchError] = []
        seen_dois: set[str] = set()
        now = datetime.now(timezone.utc).isoformat()

        for query in queries:
            params = {
                "filter": "prefix:10.18563,type:journal-article",
                "query": query,
                "rows": str(self.rows_per_query),
                "mailto": CONTACT_EMAIL,
                "select": "DOI,title,author,abstract,URL,license,published-print,published-online,container-title",
            }
            data, err, _ = await self._get_json(client, CROSSREF_URL, params=params, timeout=18.0)
            if err is not None:
                err.reference_id = identity.reference_id
                err.query_used = query
                errors.append(err)
                continue
            if not data:
                continue

            items = (data.get("message") or {}).get("items") or []
            for work in items:
                doi = str(work.get("DOI") or "").strip()
                if not doi or not doi.lower().startswith("10.18563/journal.m3.") or doi in seen_dois:
                    continue
                seen_dois.add(doi)

                titles = work.get("title") or []
                title = _strip_tags(titles[0]) if titles else ""
                if not title:
                    continue

                authors_list = work.get("author") or []
                creator = None
                if authors_list:
                    first = authors_list[0]
                    fam = str(first.get("family") or first.get("name") or "").strip()
                    if fam:
                        creator = f"{fam} et al." if len(authors_list) > 1 else fam

                lics = work.get("license") or []
                license_url = str(lics[0].get("URL") or "").strip() if lics and isinstance(lics[0], dict) else None
                license_label = "CC BY 4.0 (MorphoMuseuM)" if (license_url and "creativecommons.org/licenses/by" in license_url) else license_url

                abstract = _strip_tags(work.get("abstract") or "") or None
                model_url = str(work.get("URL") or f"https://doi.org/{doi}").strip()

                candidates.append(
                    DiscoveredCandidate(
                        candidate_id=make_candidate_id(identity.reference_id, self.source_name, doi),
                        reference_id=identity.reference_id,
                        source_name=self.source_name,
                        source_model_id=doi,
                        model_title=title,
                        model_description=abstract[:1500] if abstract else None,
                        creator=creator,
                        model_url=model_url,
                        preview_image_url=None,
                        license=license_label,
                        downloadable_status="external_dataset_reference",
                        source_category="MorphoMuseuM Peer-Reviewed 3D Dataset",
                        source_tags=["morphomuseum", "peer-reviewed", "3d-dataset"],
                        source_taxonomy={},
                        matched_common_name=identity.normalized_common_name,
                        matched_scientific_name=identity.accepted_scientific_name,
                        matched_anatomical_target=identity.anatomical_target,
                        identity_type=identity.identity_type,
                        asset_class=identity.asset_class,
                        query_used=query,
                        discovery_timestamp=now,
                        initial_match_signals={
                            "institution": "MorphoMuseuM",
                            "doi": doi,
                            "license_url": license_url,
                        },
                    )
                )

        return candidates, errors
