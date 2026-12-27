"""MorphoSource REST API discovery adapter (DISCOVERY ONLY — never downloads zips)."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

import httpx

from src.config import MORPHOSOURCE_API_KEY
from src.curation.discovery_models import (
    DiscoveredCandidate,
    DownloadableStatus,
    SourceSearchError,
    make_candidate_id,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.query_builder import build_adapter_queries
from .base import SourceAdapter

MORPHOSOURCE_MEDIA_URL = "https://www.morphosource.org/api/media"


def _unwrap(val: Any) -> str:
    if isinstance(val, list):
        return str(val[0]).strip() if val else ""
    return str(val or "").strip()


def _unwrap_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(v).strip() for v in val if v is not None and str(v).strip()]
    s = str(val or "").strip()
    return [s] if s else []


def _extract_id(raw_id: Any) -> str:
    s = _unwrap(raw_id)
    m = re.search(r"[A-Za-z0-9_-]+", s)
    return m.group(0) if m else s


class MorphoSourceAdapter(SourceAdapter):
    """Discover Mesh candidates via MorphoSource REST API (/api/media)."""

    source_name = "morphosource"

    def __init__(self, max_pages: int = 2, per_page: int = 8) -> None:
        super().__init__(concurrency=2, min_delay=0.3, max_delay=0.6)
        self.max_pages = max_pages
        self.per_page = per_page

    async def discover(
        self,
        client: httpx.AsyncClient,
        identity: NormalizedSpecimenRecord,
    ) -> tuple[list[DiscoveredCandidate], list[SourceSearchError]]:
        queries = build_adapter_queries(identity, self.source_name)
        headers: dict[str, str] = {"Accept": "application/json"}
        if MORPHOSOURCE_API_KEY:
            headers["Authorization"] = MORPHOSOURCE_API_KEY

        candidates: list[DiscoveredCandidate] = []
        errors: list[SourceSearchError] = []
        seen_ids: set[str] = set()
        now = datetime.now(timezone.utc).isoformat()

        for query in queries:
            for page in range(1, self.max_pages + 1):
                params: dict[str, Any] = {
                    "q": query,
                    "f.media_type": "Mesh",
                    "per_page": str(self.per_page),
                    "page": str(page),
                }
                data, err, _ = await self._get_json(
                    client, MORPHOSOURCE_MEDIA_URL, params=params, headers=headers, timeout=18.0
                )
                if err is not None:
                    err.reference_id = identity.reference_id
                    err.query_used = query
                    errors.append(err)
                    break
                if not data:
                    break

                media_list = (data.get("response") or {}).get("media") or []
                for media in media_list:
                    mid = _extract_id(media.get("id"))
                    if not mid or mid in seen_ids:
                        continue
                    seen_ids.add(mid)

                    title = _unwrap(media.get("title")) or f"MorphoSource Media {mid}"
                    part = _unwrap(media.get("part"))
                    modality = _unwrap_list(media.get("modality"))
                    media_type = _unwrap(media.get("media_type")) or "Mesh"
                    pub_status = _unwrap(media.get("publication_status") or media.get("visibility"))
                    rights = _unwrap(media.get("rights_statement")) or None
                    creator = _unwrap(media.get("creator")) or None
                    inst = _unwrap(media.get("owning_institution") or media.get("institution")) or None

                    thumb_rel = _unwrap(media.get("file_thumbnail_url"))
                    if thumb_rel.startswith("http"):
                        preview_url: str | None = thumb_rel
                    elif thumb_rel.startswith("/"):
                        preview_url = f"https://www.morphosource.org{thumb_rel}"
                    else:
                        preview_url = None

                    if "open" in pub_status.lower():
                        dl_status: DownloadableStatus = "downloadable"
                    elif "restricted" in pub_status.lower():
                        dl_status = "not_downloadable"
                    else:
                        dl_status = "unknown"

                    taxonomy_raw = media.get("taxonomy") or {}
                    src_tax: dict[str, Any] = {}
                    if isinstance(taxonomy_raw, dict):
                        src_tax = taxonomy_raw
                    elif isinstance(taxonomy_raw, list) and taxonomy_raw:
                        src_tax = {"labels": taxonomy_raw}
                    elif taxonomy_raw:
                        src_tax = {"label": str(taxonomy_raw)}

                    desc_parts = [p for p in (_unwrap(media.get("description")), part, _unwrap(media.get("physical_object"))) if p]
                    tags = [t for t in (*modality, media_type, part) if t]

                    candidates.append(
                        DiscoveredCandidate(
                            candidate_id=make_candidate_id(identity.reference_id, self.source_name, mid),
                            reference_id=identity.reference_id,
                            source_name=self.source_name,
                            source_model_id=mid,
                            model_title=title,
                            model_description=" | ".join(desc_parts)[:1500] if desc_parts else None,
                            creator=creator,
                            model_url=f"https://www.morphosource.org/concern/media/{mid}",
                            preview_image_url=preview_url,
                            license=rights,
                            downloadable_status=dl_status,
                            source_category=media_type,
                            source_tags=tags,
                            source_taxonomy=src_tax,
                            matched_common_name=identity.normalized_common_name,
                            matched_scientific_name=identity.accepted_scientific_name,
                            matched_anatomical_target=identity.anatomical_target,
                            identity_type=identity.identity_type,
                            asset_class=identity.asset_class,
                            query_used=query,
                            discovery_timestamp=now,
                            initial_match_signals={
                                "institution": inst,
                                "publication_status": pub_status,
                                "physical_object_id": _unwrap(media.get("physical_object_id")) or None,
                                "file_formats": [media_type],
                            },
                        )
                    )

                pages_info = (data.get("response") or {}).get("pages") or {}
                total_pages = int(pages_info.get("total_pages") or 1)
                if not media_list or page >= total_pages:
                    break

        return candidates, errors
