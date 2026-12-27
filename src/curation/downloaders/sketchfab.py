"""Sketchfab v3 Download API adapter (verifies token authorization & size before streaming)."""

from __future__ import annotations

import asyncio
import logging

import httpx

from src.config import SKETCHFAB_API_TOKEN
from src.curation.discovery_models import DiscoveredCandidate
from .base import DownloadResolution, SourceDownloadAdapter, is_safe_http_url

logger = logging.getLogger(__name__)
SKETCHFAB_DOWNLOAD_META_URL = "https://api.sketchfab.com/v3/models/{uid}/download"


class SketchfabDownloadAdapter(SourceDownloadAdapter):
    """Resolve signed download URLs via Sketchfab /v3/models/{uid}/download."""

    source_name = "sketchfab"

    def __init__(self, token: str | None = None, max_retries: int = 3) -> None:
        self._token = (token if token is not None else SKETCHFAB_API_TOKEN).strip()
        self.max_retries = max_retries

    async def resolve_download(
        self,
        client: httpx.AsyncClient,
        candidate: DiscoveredCandidate,
        max_bytes: int,
    ) -> DownloadResolution:
        if not self._token:
            return DownloadResolution(
                ok=False,
                error_status="FAILED_AUTH",
                error_message="SKETCHFAB_API_TOKEN is missing; cannot request download URL.",
            )

        url = SKETCHFAB_DOWNLOAD_META_URL.format(uid=candidate.source_model_id)
        headers = {"Authorization": f"Token {self._token}"}
        last_status: int | None = None
        last_msg = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await client.get(url, headers=headers, timeout=25.0)
                last_status = resp.status_code
                if resp.status_code == 429:
                    raw_ra = resp.headers.get("Retry-After")
                    sleep_s = min(60, int(str(raw_ra).strip())) if raw_ra and str(raw_ra).strip().isdigit() else 15 * attempt
                    logger.warning("Sketchfab download meta 429 for %s; sleeping %ds (%d/%d)", candidate.source_model_id, sleep_s, attempt, self.max_retries)
                    await asyncio.sleep(sleep_s)
                    last_msg = "HTTP 429 rate limited"
                    continue
                if resp.status_code in (401, 403):
                    return DownloadResolution(
                        ok=False,
                        http_status=resp.status_code,
                        error_status="FAILED_AUTH",
                        error_message=f"Sketchfab download unauthorized or restricted (HTTP {resp.status_code}).",
                        retry_count=attempt - 1,
                    )
                if resp.status_code >= 500:
                    last_msg = f"HTTP {resp.status_code}"
                    await asyncio.sleep(2.0 * attempt)
                    continue
                if resp.status_code >= 400:
                    return DownloadResolution(
                        ok=False,
                        http_status=resp.status_code,
                        error_status="FAILED_HTTP",
                        error_message=f"HTTP {resp.status_code}: {resp.text[:160]}",
                        retry_count=attempt - 1,
                    )

                formats = resp.json()
                oversized_seen = False
                for fmt_key, ext in (("glb", "glb"), ("gltf", "zip"), ("source", "zip"), ("usdz", "usdz")):
                    info = formats.get(fmt_key)
                    if isinstance(info, dict) and info.get("url"):
                        dl_url = str(info["url"]).strip()
                        if not is_safe_http_url(dl_url):
                            continue
                        size = int(info.get("size") or 0)
                        if max_bytes > 0 and size > max_bytes:
                            oversized_seen = True
                            continue
                        return DownloadResolution(
                            ok=True,
                            download_url=dl_url,
                            file_ext=ext,
                            declared_size=size,
                            http_status=200,
                            retry_count=attempt - 1,
                        )
                return DownloadResolution(
                    ok=False,
                    http_status=200,
                    error_status="FAILED_OVERSIZED" if oversized_seen else "UNAVAILABLE",
                    error_message=(
                        f"All downloadable formats exceed max_bytes ({max_bytes})"
                        if oversized_seen
                        else "No supported downloadable format returned by Sketchfab API."
                    ),
                    retry_count=attempt - 1,
                )
            except httpx.RequestError as exc:
                last_msg = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(2.0 * attempt)

        err_st = "FAILED_RATE_LIMIT" if last_status == 429 else "FAILED_NETWORK"
        return DownloadResolution(
            ok=False,
            http_status=last_status,
            error_status=err_st,
            error_message=last_msg or err_st,
            retry_count=self.max_retries,
        )
