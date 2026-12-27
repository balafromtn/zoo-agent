"""Sketchfab Data API v3 discovery adapter (DISCOVERY ONLY — never downloads binaries)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from src.config import SKETCHFAB_API_TOKEN
from src.curation.discovery_models import (
    DiscoveredCandidate,
    DownloadableStatus,
    SourceSearchError,
    make_candidate_id,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.query_builder import build_adapter_queries
from .base import SourceAdapter

SKETCHFAB_SEARCH_URL = "https://api.sketchfab.com/v3/search"


def _best_thumbnail_url(model: dict[str, Any]) -> str | None:
    images = ((model.get("thumbnails") or {}).get("images")) or []
    if not images:
        return None
    # Pick medium-high resolution preview (~600-1024px) for Phase 5 vision inspection
    valid = [im for im in images if isinstance(im, dict) and im.get("url")]
    if not valid:
        return None
    valid.sort(key=lambda im: abs(int(im.get("width") or 0) - 720))
    return str(valid[0]["url"])


def _clean_sketchfab_url(model: dict[str, Any], uid: str) -> str:
    viewer_url = str(model.get("viewerUrl") or "").strip()
    if viewer_url:
        return viewer_url
    return f"https://sketchfab.com/3d-models/{uid}"


class SketchfabAdapter(SourceAdapter):
    """Discover candidates via Sketchfab Data API v3 with cursor pagination."""

    source_name = "sketchfab"

    def __init__(self, max_pages: int = 2, per_page: int = 12) -> None:
        super().__init__(concurrency=1, min_delay=1.2, max_delay=2.0)
        self.max_pages = max_pages
        self.per_page = per_page

    async def discover(
        self,
        client: httpx.AsyncClient,
        identity: NormalizedSpecimenRecord,
    ) -> tuple[list[DiscoveredCandidate], list[SourceSearchError]]:
        queries = build_adapter_queries(identity, self.source_name)
        headers: dict[str, str] = {}
        if SKETCHFAB_API_TOKEN:
            headers["Authorization"] = f"Token {SKETCHFAB_API_TOKEN}"

        candidates: list[DiscoveredCandidate] = []
        errors: list[SourceSearchError] = []
        seen_ids: set[str] = set()
        now = datetime.now(timezone.utc).isoformat()

        hit_rate_limit = False
        for query in queries:
            if hit_rate_limit:
                break
            cursor: str | None = None
            for _page in range(self.max_pages):
                params: dict[str, Any] = {
                    "type": "models",
                    "q": query,
                    "count": str(self.per_page),
                    "sort_by": "-relevance",
                }
                if cursor:
                    params["cursor"] = cursor

                data, err, _ = await self._get_json(client, SKETCHFAB_SEARCH_URL, params=params, headers=headers)
                if err is not None:
                    err.reference_id = identity.reference_id
                    err.query_used = query
                    errors.append(err)
                    if err.status_code == 429:
                        hit_rate_limit = True
                    break
                if not data:
                    break

                results = data.get("results") or []
                for model in results:
                    uid = str(model.get("uid") or "").strip()
                    if not uid or uid in seen_ids:
                        continue
                    seen_ids.add(uid)

                    if model.get("isAgeRestricted") or model.get("isProtected"):
                        continue

                    lic = model.get("license") or {}
                    license_str = str(
                        lic.get("label") or lic.get("fullName") or lic.get("slug") or ""
                    ).strip() or None

                    user = model.get("user") or {}
                    creator_name = str(user.get("displayName") or user.get("username") or "").strip() or None

                    cats = [str(c.get("name") or "").strip() for c in (model.get("categories") or []) if isinstance(c, dict)]
                    cats = [c for c in cats if c]
                    tags = [str(t.get("name") or "").strip() for t in (model.get("tags") or []) if isinstance(t, dict)]

                    is_dl = model.get("isDownloadable")
                    dl_status: DownloadableStatus = (
                        "downloadable" if is_dl is True else ("not_downloadable" if is_dl is False else "unknown")
                    )

                    title = str(model.get("name") or "").strip() or f"Sketchfab Model {uid}"
                    desc = str(model.get("description") or "").strip() or None
                    url = _clean_sketchfab_url(model, uid)

                    candidates.append(
                        DiscoveredCandidate(
                            candidate_id=make_candidate_id(identity.reference_id, self.source_name, uid),
                            reference_id=identity.reference_id,
                            source_name=self.source_name,
                            source_model_id=uid,
                            model_title=title,
                            model_description=desc[:1500] if desc else None,
                            creator=creator_name,
                            model_url=url,
                            preview_image_url=_best_thumbnail_url(model),
                            license=license_str,
                            downloadable_status=dl_status,
                            source_category=", ".join(cats) if cats else None,
                            source_tags=tags,
                            source_taxonomy={},
                            matched_common_name=identity.normalized_common_name,
                            matched_scientific_name=identity.accepted_scientific_name,
                            matched_anatomical_target=identity.anatomical_target,
                            identity_type=identity.identity_type,
                            asset_class=identity.asset_class,
                            query_used=query,
                            discovery_timestamp=now,
                            initial_match_signals={
                                "embed_url": f"https://sketchfab.com/models/{uid}/embed",
                                "license_url": lic.get("url") or None,
                                "creator_url": user.get("profileUrl") or None,
                                "like_count": model.get("likeCount"),
                                "view_count": model.get("viewCount"),
                                "vertex_count": model.get("vertexCount"),
                                "face_count": model.get("faceCount"),
                            },
                        )
                    )

                next_cursor = (data.get("cursors") or {}).get("next")
                if not next_cursor or not results:
                    break
                cursor = str(next_cursor)

        return candidates, errors
