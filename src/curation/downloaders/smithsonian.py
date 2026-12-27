"""Smithsonian 3D CC0 GLB download adapter."""

from __future__ import annotations

import httpx

from src.curation.discovery_models import DiscoveredCandidate
from .base import DownloadResolution, SourceDownloadAdapter, is_safe_http_url


class SmithsonianDownloadAdapter(SourceDownloadAdapter):
    """Resolve direct CC0 GLB URLs preserved from Smithsonian 3D discovery signals."""

    source_name = "smithsonian_3d"

    async def resolve_download(
        self,
        client: httpx.AsyncClient,
        candidate: DiscoveredCandidate,
        max_bytes: int,
    ) -> DownloadResolution:
        uris = candidate.initial_match_signals.get("uris") or {}
        for quality in ("medium", "low", "high", "default"):
            dl = uris.get(quality)
            if isinstance(dl, str) and is_safe_http_url(dl):
                return DownloadResolution(ok=True, download_url=dl, file_ext="glb")
        for val in uris.values() if isinstance(uris, dict) else ():
            if isinstance(val, str) and is_safe_http_url(val):
                return DownloadResolution(ok=True, download_url=val, file_ext="glb")
        return DownloadResolution(
            ok=False,
            error_status="UNAVAILABLE",
            error_message="No valid GLB URI recorded in Smithsonian metadata.",
        )
