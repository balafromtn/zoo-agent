"""MorphoSource download adapter (strictly verifies API key & open rights)."""

from __future__ import annotations

import httpx

from src.config import MORPHOSOURCE_API_KEY
from src.curation.discovery_models import DiscoveredCandidate
from .base import DownloadResolution, SourceDownloadAdapter


class MorphoSourceDownloadAdapter(SourceDownloadAdapter):
    """Resolve MorphoSource open Mesh downloads via pyMorphoSource when explicitly permitted."""

    source_name = "morphosource"

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else MORPHOSOURCE_API_KEY).strip()

    async def resolve_download(
        self,
        client: httpx.AsyncClient,
        candidate: DiscoveredCandidate,
        max_bytes: int,
    ) -> DownloadResolution:
        if not self._api_key:
            return DownloadResolution(
                ok=False,
                error_status="FAILED_AUTH",
                error_message="MORPHOSOURCE_API_KEY is missing.",
            )
        # Note: MorphoSource download requires DownloadConfig + educational use_statement.
        # Currently all verified MorphoSource items in Phase 4 lack an explicit license (UNKNOWN)
        # and are blocked before reaching this adapter unless legally approved.
        return DownloadResolution(
            ok=False,
            error_status="UNAVAILABLE",
            error_message="MorphoSource zip resolution reserved for legally cleared open-license items.",
        )
