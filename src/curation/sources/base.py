"""Base adapter with rate-limiting, retries, and error capture (never downloads binaries)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import random
from typing import Any

import httpx

from src.curation.discovery_models import DiscoveredCandidate, SourceName, SourceSearchError
from src.curation.models import NormalizedSpecimenRecord

logger = logging.getLogger(__name__)


class SourceAdapter:
    """Abstract base class for independent 3D repository discovery adapters."""

    source_name: SourceName

    def __init__(self, concurrency: int = 2, min_delay: float = 0.2, max_delay: float = 0.5) -> None:
        self._sem = asyncio.Semaphore(concurrency)
        self._min_delay = min_delay
        self._max_delay = max_delay

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
        max_retries: int = 3,
    ) -> tuple[dict[str, Any] | None, SourceSearchError | None, str]:
        """Bounded JSON GET with 429 Retry-After + transient error retries (no file downloads)."""
        last_err_type = ""
        last_status: int | None = None
        last_msg = ""

        async with self._sem:
            for attempt in range(1, max_retries + 1):
                await asyncio.sleep(random.uniform(self._min_delay, self._max_delay))
                try:
                    resp = await client.get(url, params=params, headers=headers, timeout=timeout)
                    if resp.status_code == 429:
                        last_status = 429
                        last_err_type = "RateLimit429"
                        last_msg = "HTTP 429 Too Many Requests"
                        raw_ra = resp.headers.get("Retry-After")
                        if raw_ra is not None and str(raw_ra).strip().isdigit():
                            retry_after = min(120, int(str(raw_ra).strip()))
                        else:
                            retry_after = min(60, 15 * (2 ** (attempt - 1)))
                        logger.warning("%s rate limited (429); sleeping %ds (attempt %d/%d)",
                                       self.source_name, retry_after, attempt, max_retries)
                        await asyncio.sleep(retry_after)
                        continue
                    if resp.status_code >= 500:
                        last_status = resp.status_code
                        last_err_type = f"ServerHTTP{resp.status_code}"
                        last_msg = f"HTTP {resp.status_code}"
                        await asyncio.sleep(1.5 * attempt)
                        continue
                    if resp.status_code >= 400:
                        last_status = resp.status_code
                        last_err_type = f"ClientHTTP{resp.status_code}"
                        last_msg = f"HTTP {resp.status_code}: {resp.text[:160]}"
                        return None, SourceSearchError(
                            reference_id="",
                            source_name=self.source_name,
                            query_used="",
                            error_type=last_err_type,
                            status_code=last_status,
                            message=last_msg,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                        ), ""
                    return resp.json(), None, ""
                except httpx.TimeoutException as exc:
                    last_err_type = type(exc).__name__
                    last_msg = str(exc) or "Request timed out"
                    await asyncio.sleep(1.0 * attempt)
                except Exception as exc:
                    last_err_type = type(exc).__name__
                    last_msg = str(exc) or last_err_type
                    await asyncio.sleep(1.0 * attempt)

        return None, SourceSearchError(
            reference_id="",
            source_name=self.source_name,
            query_used="",
            error_type=last_err_type or "UnknownError",
            status_code=last_status,
            message=last_msg,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ), ""

    async def discover(
        self,
        client: httpx.AsyncClient,
        identity: NormalizedSpecimenRecord,
    ) -> tuple[list[DiscoveredCandidate], list[SourceSearchError]]:
        raise NotImplementedError
