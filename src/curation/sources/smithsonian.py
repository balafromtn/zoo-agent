"""Smithsonian 3D API discovery adapter (DISCOVERY ONLY — never downloads binaries)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from src.curation.discovery_models import (
    DiscoveredCandidate,
    SourceSearchError,
    make_candidate_id,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.query_builder import build_adapter_queries
from .base import SourceAdapter

SMITHSONIAN_SEARCH_URL = "https://3d-api.si.edu/api/v1.0/content/file/search"


class Smithsonian3DAdapter(SourceAdapter):
    """Discover CC0 GLB objects via Smithsonian 3D API (grouped per unique model_url)."""

    source_name = "smithsonian_3d"

    def __init__(self, max_pages: int = 2, rows_per_page: int = 12) -> None:
        super().__init__(concurrency=2, min_delay=0.2, max_delay=0.45)
        self.max_pages = max_pages
        self.rows_per_page = rows_per_page

    async def discover(
        self,
        client: httpx.AsyncClient,
        identity: NormalizedSpecimenRecord,
    ) -> tuple[list[DiscoveredCandidate], list[SourceSearchError]]:
        queries = build_adapter_queries(identity, self.source_name)
        grouped: dict[str, dict[str, Any]] = {}
        errors: list[SourceSearchError] = []
        now = datetime.now(timezone.utc).isoformat()

        for query in queries:
            for page_idx in range(self.max_pages):
                start = page_idx * self.rows_per_page
                params = {
                    "q": query,
                    "file_type": "glb",
                    "rows": str(self.rows_per_page),
                    "start": str(start),
                }
                data, err, _ = await self._get_json(client, SMITHSONIAN_SEARCH_URL, params=params, timeout=18.0)
                if err is not None:
                    err.reference_id = identity.reference_id
                    err.query_used = query
                    errors.append(err)
                    break
                if not data:
                    break

                rows = data.get("rows") or []
                for row in rows:
                    title = str(row.get("title") or "").strip()
                    content = row.get("content") or {}
                    model_pkg = str(content.get("model_url") or "").strip()
                    uri = str(content.get("uri") or "").strip()
                    model_id = model_pkg or uri
                    if not model_id:
                        continue

                    quality = str(content.get("quality") or "").strip()
                    entry = grouped.setdefault(
                        model_id,
                        {
                            "title": title or f"Smithsonian 3D {model_id}",
                            "model_pkg": model_pkg,
                            "qualities": [],
                            "uris": {},
                            "query": query,
                            "draco": content.get("draco_compressed"),
                        },
                    )
                    if quality and quality not in entry["qualities"]:
                        entry["qualities"].append(quality)
                    if uri:
                        entry["uris"][quality or "default"] = uri

                if len(rows) < self.rows_per_page:
                    break

        candidates: list[DiscoveredCandidate] = []
        for model_id, info in grouped.items():
            pkg = info["model_pkg"]
            page_url = f"https://3d.si.edu/object/{pkg}" if pkg else next(iter(info["uris"].values()))
            candidates.append(
                DiscoveredCandidate(
                    candidate_id=make_candidate_id(identity.reference_id, self.source_name, model_id),
                    reference_id=identity.reference_id,
                    source_name=self.source_name,
                    source_model_id=model_id,
                    model_title=info["title"],
                    model_description=None,
                    creator="Smithsonian Institution",
                    model_url=page_url,
                    preview_image_url=None,  # Smithsonian file/search omits preview PNG; never fabricate one
                    license="CC0 Public Domain",
                    downloadable_status="downloadable",
                    source_category="Smithsonian 3D Digitization",
                    source_tags=["smithsonian", "cc0", "glb"],
                    source_taxonomy={},
                    matched_common_name=identity.normalized_common_name,
                    matched_scientific_name=identity.accepted_scientific_name,
                    matched_anatomical_target=identity.anatomical_target,
                    identity_type=identity.identity_type,
                    asset_class=identity.asset_class,
                    query_used=info["query"],
                    discovery_timestamp=now,
                    initial_match_signals={
                        "institution": "Smithsonian Institution",
                        "qualities": info["qualities"],
                        "file_formats": ["glb"],
                        "draco_compressed": info["draco"],
                        "download_uris": info["uris"],
                    },
                )
            )

        return candidates, errors
