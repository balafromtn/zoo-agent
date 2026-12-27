"""Shared local Ollama async client (Semaphore(1), think=False, 6GB VRAM safe)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx

from .config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_THINK,
    OLLAMA_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

# Strictly serialize GPU inference so 6GB VRAM never thrashes.
OLLAMA_SEMAPHORE = asyncio.Semaphore(1)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


async def check_ollama_health(client: httpx.AsyncClient) -> bool:
    """Verify Ollama is reachable and the target model is pulled."""
    url = f"{OLLAMA_BASE_URL}/api/tags"
    try:
        resp = await client.get(url, timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.error("Ollama health check failed at %s: %s", url, exc)
        return False

    models = [m.get("name", "") for m in data.get("models", [])]
    if OLLAMA_MODEL in models:
        logger.info("Ollama ready: model '%s' is available.", OLLAMA_MODEL)
        return True

    # Accept exact base name match when Ollama appends :latest
    base_matches = [m for m in models if m.split(":")[0] == OLLAMA_MODEL.split(":")[0] and m == f"{OLLAMA_MODEL}:latest"]
    if base_matches:
        logger.info("Ollama ready: matched '%s' for requested '%s'.", base_matches[0], OLLAMA_MODEL)
        return True

    logger.error(
        "Model '%s' not found in Ollama. Available models: %s",
        OLLAMA_MODEL,
        models,
    )
    return False


def _strip_think_tags(text: str) -> str:
    return _THINK_TAG_RE.sub("", text or "").strip()


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from Ollama output, tolerating markdown code fences."""
    cleaned = _strip_think_tags(raw_text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Ollama response did not contain a valid JSON object.")


async def query_ollama(
    client: httpx.AsyncClient,
    prompt: str,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_retries: int = 3,
) -> str:
    """Query the local Ollama chat endpoint with Semaphore(1) and think=False."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": OLLAMA_THINK,
        "keep_alive": "15m",
        "options": {
            "temperature": OLLAMA_TEMPERATURE if temperature is None else temperature,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": 220,
        },
    }

    url = f"{OLLAMA_BASE_URL}/api/chat"
    last_error: Exception | None = None

    async with OLLAMA_SEMAPHORE:
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.post(
                    url,
                    json=payload,
                    timeout=max(OLLAMA_TIMEOUT_SECONDS, 120.0),
                )
                resp.raise_for_status()
                body = resp.json()
                content = (body.get("message") or {}).get("content", "")
                cleaned = _strip_think_tags(content)
                if cleaned:
                    return cleaned
                raise ValueError("Ollama returned an empty message content.")
            except Exception as exc:
                last_error = exc
                wait = 1.5 * (2 ** (attempt - 1))
                logger.warning(
                    "Ollama call failed (attempt %d/%d): %s: %s. Retrying in %.1fs...",
                    attempt,
                    max_retries,
                    type(exc).__name__,
                    exc,
                    wait,
                )
                await asyncio.sleep(wait)

    raise RuntimeError(f"Ollama query failed after {max_retries} attempts: {last_error}")


async def query_ollama_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_prompt: str | None = None,
    images_b64: list[str] | None = None,
    temperature: float | None = None,
    num_predict: int = 420,
    format_schema: dict[str, Any] | str = "json",
    max_retries: int = 2,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Query local Ollama /api/chat with optional base64 images and validated JSON output."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
    if images_b64:
        user_msg["images"] = [b for b in images_b64 if b]
    messages.append(user_msg)

    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": OLLAMA_THINK,
        "format": format_schema,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.1 if temperature is None else temperature,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": num_predict,
        },
    }

    url = f"{OLLAMA_BASE_URL}/api/chat"
    req_timeout = timeout or max(OLLAMA_TIMEOUT_SECONDS, 120.0)
    last_error: Exception | None = None

    async with OLLAMA_SEMAPHORE:
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.post(url, json=payload, timeout=req_timeout)
                resp.raise_for_status()
                body = resp.json()
                content = (body.get("message") or {}).get("content", "")
                return _parse_json_object(content)
            except Exception as exc:
                last_error = exc
                wait = 1.0 * attempt
                logger.warning(
                    "Ollama JSON/vision call failed (attempt %d/%d, images=%d): %s: %s",
                    attempt,
                    max_retries,
                    len(images_b64 or []),
                    type(exc).__name__,
                    exc,
                )
                if attempt < max_retries:
                    await asyncio.sleep(wait)

    raise RuntimeError(f"Ollama JSON query failed after {max_retries} attempts: {last_error}")
