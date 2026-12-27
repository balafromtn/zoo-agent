"""Base source download adapter interface with safe URL validation."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from src.curation.discovery_models import DiscoveredCandidate


@dataclass
class DownloadResolution:
    """Resolved signed download URL + format + declared size or explicit permission error."""

    ok: bool
    download_url: str | None = None
    file_ext: str = ""
    declared_size: int = 0
    http_status: int | None = None
    error_status: str = "UNAVAILABLE"
    error_message: str | None = None
    retry_count: int = 0


def is_safe_http_url(url: str | None) -> bool:
    s = str(url or "").strip()
    if not s:
        return False
    parsed = urlparse(s)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


class SourceDownloadAdapter:
    """Abstract base for verifying download authorization and obtaining download URLs."""

    source_name: str

    async def resolve_download(
        self,
        client: httpx.AsyncClient,
        candidate: DiscoveredCandidate,
        max_bytes: int,
    ) -> DownloadResolution:
        raise NotImplementedError
