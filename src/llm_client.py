"""Shared local Ollama async client (loop-safe Semaphore(1), structured validation & caching)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import Any
import weakref

import httpx
from pydantic import BaseModel, ValidationError

from .config import (
    OLLAMA_BASE_URL,
    OLLAMA_JSON_TIMEOUT_SECONDS,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_THINK,
    OLLAMA_TIMEOUT_SECONDS,
    get_effective_ollama_model_version,
    set_resolved_ollama_digest,
)

logger = logging.getLogger(__name__)

# Strictly serialize GPU inference (1 slot per event loop) so 6GB VRAM never thrashes.
_LOOP_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class PermanentLLMError(RuntimeError):
    """Non-retryable client/configuration error (401/403/404 or unsupported schema)."""


class StructuredOutputError(ValueError):
    """Raised when Ollama returns malformed JSON or violates the required Pydantic schema."""


def get_ollama_semaphore() -> asyncio.Semaphore:
    """Return a per-event-loop Semaphore(1) safe across sequential asyncio.run() loops."""
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(1)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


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

    models = data.get("models", []) or []
    matched_entry: dict[str, Any] | None = None
    for m in models:
        name = str(m.get("name", ""))
        if name == OLLAMA_MODEL:
            matched_entry = m
            break
    if matched_entry is None:
        for m in models:
            name = str(m.get("name", ""))
            if name.split(":")[0] == OLLAMA_MODEL.split(":")[0] and name == f"{OLLAMA_MODEL}:latest":
                matched_entry = m
                break

    if matched_entry is not None:
        digest = str(matched_entry.get("digest") or "").strip()
        if digest:
            effective = set_resolved_ollama_digest(digest, model_name=OLLAMA_MODEL)
            logger.info("Ollama ready: model '%s' identity='%s'.", matched_entry.get("name"), effective)
        else:
            logger.warning(
                "Ollama model '%s' found without digest; cache uses reduced fallback '%s'.",
                matched_entry.get("name"),
                get_effective_ollama_model_version(),
            )
        return True

    model_names = [m.get("name", "") for m in models]
    logger.error(
        "Model '%s' not found in Ollama. Available models: %s",
        OLLAMA_MODEL,
        model_names,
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
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(f"Malformed JSON object from Ollama: {exc}") from exc
    raise StructuredOutputError("Ollama response did not contain a valid JSON object.")


def build_llm_cache_key(
    *,
    task_type: str,
    model_name: str,
    model_version: str,
    prompt_version: str,
    system_prompt: str | None,
    prompt: str,
    image_hashes: list[str] | None,
    temperature: float,
    num_ctx: int,
    num_predict: int,
    think: bool,
    schema_tag: str,
) -> tuple[str, str, str]:
    """Build deterministic cache_key plus separate input_hash and params_hash."""
    img_part = ",".join(image_hashes or [])
    input_material = f"{system_prompt or ''}\n\x00{prompt}\n\x00{img_part}"
    input_hash = hashlib.sha256(input_material.encode("utf-8")).hexdigest()

    params_payload = json.dumps(
        {
            "temperature": round(float(temperature), 4),
            "num_ctx": int(num_ctx),
            "num_predict": int(num_predict),
            "think": bool(think),
            "schema_tag": schema_tag,
        },
        sort_keys=True,
    )
    params_hash = hashlib.sha256(params_payload.encode("utf-8")).hexdigest()

    key_material = "|".join(
        [task_type, model_name, model_version, prompt_version, input_hash, params_hash]
    )
    cache_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    return cache_key, input_hash, params_hash


async def query_ollama(
    client: httpx.AsyncClient,
    prompt: str,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_retries: int = 3,
    timeout: float | None = None,
) -> str:
    """Query local Ollama chat endpoint with per-loop Semaphore(1) and sleep outside lock."""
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
    req_timeout = timeout or max(OLLAMA_TIMEOUT_SECONDS, 120.0)
    sem = get_ollama_semaphore()
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        wait_seconds = 0.0
        try:
            async with sem:
                resp = await client.post(url, json=payload, timeout=req_timeout)
            if resp.status_code in (400, 401, 403, 404, 422):
                raise PermanentLLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:180]}")
            resp.raise_for_status()
            body = resp.json()
            content = (body.get("message") or {}).get("content", "")
            cleaned = _strip_think_tags(content)
            if cleaned:
                return cleaned
            raise StructuredOutputError("Ollama returned an empty message content.")
        except PermanentLLMError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                wait_seconds = min(30.0, 1.5 * (2 ** (attempt - 1)))
                logger.warning(
                    "Ollama call failed (attempt %d/%d): %s: %s. Retrying in %.1fs...",
                    attempt,
                    max_retries,
                    type(exc).__name__,
                    exc,
                    wait_seconds,
                )
        if wait_seconds > 0:
            # Backoff sleep happens strictly outside the GPU semaphore!
            await asyncio.sleep(wait_seconds)

    raise RuntimeError(f"Ollama query failed after {max_retries} attempts: {last_error}")


async def query_ollama_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_prompt: str | None = None,
    images_b64: list[str] | None = None,
    temperature: float | None = None,
    num_predict: int = 420,
    format_schema: dict[str, Any] | str = "json",
    response_model: type[BaseModel] | None = None,
    use_structured_schema: bool = True,
    max_retries: int = 2,
    timeout: float | None = None,
    store: Any | None = None,
    cache_task: str | None = None,
    prompt_version: str = "v1",
    model_version: str | None = None,
    image_hashes: list[str] | None = None,
    cache_stats: dict[str, int] | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Query local Ollama /api/chat with optional schema validation, retry separation, and persistent SQLite cache."""
    effective_temp = 0.1 if temperature is None else float(temperature)
    effective_model_version = model_version or get_effective_ollama_model_version()
    clean_images = [b for b in (images_b64 or []) if b]

    if (
        response_model is not None
        and format_schema == "json"
        and use_structured_schema
    ):
        effective_format: dict[str, Any] | str = response_model.model_json_schema()
    else:
        effective_format = format_schema

    schema_tag = (
        response_model.__name__
        if response_model is not None
        else (hashlib.sha256(json.dumps(effective_format, sort_keys=True).encode("utf-8")).hexdigest()[:12]
              if isinstance(effective_format, dict) else str(effective_format))
    )

    computed_image_hashes = (
        list(image_hashes)
        if image_hashes is not None
        else [hashlib.sha256(b.encode("ascii")).hexdigest() for b in clean_images]
    )

    cache_key: str | None = None
    input_hash = ""
    params_hash = ""
    if store is not None and cache_task:
        cache_key, input_hash, params_hash = build_llm_cache_key(
            task_type=cache_task,
            model_name=OLLAMA_MODEL,
            model_version=effective_model_version,
            prompt_version=prompt_version,
            system_prompt=system_prompt,
            prompt=prompt,
            image_hashes=computed_image_hashes,
            temperature=effective_temp,
            num_ctx=OLLAMA_NUM_CTX,
            num_predict=num_predict,
            think=OLLAMA_THINK,
            schema_tag=schema_tag,
        )
        cached = None if bypass_cache else store.get_llm_cache(cache_key)
        if cached is not None:
            try:
                if response_model is not None:
                    cached = response_model.model_validate(cached).model_dump()
                if cache_stats is not None:
                    cache_stats["hits"] = cache_stats.get("hits", 0) + 1
                return cached
            except ValidationError:
                # Corrupt/outdated cache payload falls through to live inference
                pass
        if cache_stats is not None:
            cache_stats["misses"] = cache_stats.get("misses", 0) + 1

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
    if clean_images:
        user_msg["images"] = clean_images
    messages.append(user_msg)

    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": OLLAMA_THINK,
        "format": effective_format,
        "keep_alive": "15m",
        "options": {
            "temperature": effective_temp,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": num_predict,
        },
    }

    url = f"{OLLAMA_BASE_URL}/api/chat"
    req_timeout = timeout or max(OLLAMA_TIMEOUT_SECONDS, OLLAMA_JSON_TIMEOUT_SECONDS)
    sem = get_ollama_semaphore()
    last_error: Exception | None = None
    validation_attempts = 0
    schema_fallback_used = False

    for attempt in range(1, max_retries + 1):
        wait_seconds = 0.0
        try:
            async with sem:
                resp = await client.post(url, json=payload, timeout=req_timeout)

            # Fallback cleanly to unconstrained JSON mode within the SAME logical attempt
            if (
                resp.status_code in (400, 422)
                and isinstance(payload.get("format"), dict)
                and not schema_fallback_used
            ):
                logger.warning(
                    "Ollama rejected JSON schema format (HTTP %d); falling back to format='json'.",
                    resp.status_code,
                )
                payload["format"] = "json"
                schema_fallback_used = True
                async with sem:
                    resp = await client.post(url, json=payload, timeout=req_timeout)

            if resp.status_code in (400, 401, 403, 404, 422):
                raise PermanentLLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:180]}")

            resp.raise_for_status()
            body = resp.json()
            content = (body.get("message") or {}).get("content", "")
            parsed = _parse_json_object(content)

            if response_model is not None:
                try:
                    parsed = response_model.model_validate(parsed).model_dump()
                except ValidationError as exc:
                    raise StructuredOutputError(f"Schema validation failed: {exc}") from exc

            if store is not None and cache_task and cache_key:
                store.save_llm_cache(
                    cache_key,
                    task_type=cache_task,
                    model_name=OLLAMA_MODEL,
                    model_version=effective_model_version,
                    prompt_version=prompt_version,
                    input_hash=input_hash,
                    params_hash=params_hash,
                    response=parsed,
                )
            return parsed

        except PermanentLLMError:
            raise
        except StructuredOutputError as exc:
            last_error = exc
            validation_attempts += 1
            logger.warning(
                "Ollama structured output error (attempt %d/%d, images=%d): %s",
                attempt,
                max_retries,
                len(clean_images),
                exc,
            )
            # Never retry validation failures indefinitely or sleep long backoff on permanent schema errors
            if validation_attempts >= min(max_retries, 2):
                break
            wait_seconds = 0.05
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Ollama JSON/vision call failed (attempt %d/%d, images=%d): %s: %s",
                attempt,
                max_retries,
                len(clean_images),
                type(exc).__name__,
                exc,
            )
            if attempt < max_retries:
                wait_seconds = min(30.0, 1.0 * (2 ** (attempt - 1)))

        if wait_seconds > 0:
            # Retry delay happens strictly outside the GPU semaphore!
            await asyncio.sleep(wait_seconds)

    raise RuntimeError(f"Ollama JSON query failed after {attempt} attempts: {last_error}")
