"""3D Model retrieval agent: Sketchfab Data/Download API v3 + MorphoSource fallback."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx

from .config import (
    DOWNLOAD_TIMEOUT_SECONDS,
    MODELS_3D_DIR,
    MORPHOSOURCE_API_KEY,
    SKETCHFAB_API_TOKEN,
    ensure_directories,
)

logger = logging.getLogger(__name__)

SKETCHFAB_SEARCH_URL = "https://api.sketchfab.com/v3/search"
SKETCHFAB_DOWNLOAD_URL = "https://api.sketchfab.com/v3/models/{uid}/download"
MORPHOSOURCE_SEARCH_URL = "https://www.morphosource.org/api/media"

# Generic/modifier words that must NEVER satisfy a relevance check by themselves
_STOP_WORDS = {
    "anatomy",
    "anatomical",
    "model",
    "models",
    "specimen",
    "system",
    "ventral",
    "dorsal",
    "anterior",
    "posterior",
    "lateral",
    "collection",
    "male",
    "female",
    "adult",
    "free",
    "scan",
    "type",
    "part",
    "animals",
    "animal",
    "structure",
    "comparative",
    "study",
    "life",
    "cycle",
    "the",
    "and",
    "for",
    "with",
    "from",
}

_POSITIVE_HINTS = {
    "anatomy",
    "anatomical",
    "skull",
    "skeleton",
    "osteology",
    "specimen",
    "biology",
    "biological",
    "zoology",
    "science",
    "scientific",
    "medical",
    "scan",
    "ct",
    "museum",
    "organ",
    "cell",
    "division",
    "chromosome",
    "mitosis",
    "jellyfish",
    "medusa",
    "cnidaria",
    "sponge",
    "porifera",
    "siphonophore",
    "heart",
    "cardiac",
    "digestive",
    "viscera",
    "snakehead",
    "fish",
    "bird",
    "avian",
    "beak",
}

_NEGATIVE_HINTS = {
    "anime",
    "manga",
    "minecraft",
    "roblox",
    "fortnite",
    "pokemon",
    "waifu",
    "vtuber",
    "chibi",
    "cartoon",
    "cute",
    "logo",
    "icon",
    "weapon",
    "sword",
    "gun",
    "car",
    "spaceship",
    "furniture",
    "chair",
    "castle",
    "schloss",
    "building",
    "architecture",
    "house",
    "temple",
    "palace",
    "tree",
    "trunk",
    "plant",
    "flower",
    "sofa",
    "shoe",
    "guitar",
    "spongebob",
    "zombie",
    "terror",
    "rotten",
    "horror",
    "monster",
    "demon",
    "undead",
    "fantasy",
    "dragon",
    "alien",
    "sci-fi",
    "scifi",
    "morse",
    "meme",
    "toy",
    "plush",
    "lego",
    "funko",
}

# Semantic guardrails ensuring anatomical/concept queries hit the RIGHT structure
_REQUIRED_PART_GROUPS: dict[str, set[str]] = {
    "skeleton": {"skeleton", "skeletal", "full"},
    "digestive": {"digestive", "gastrointestinal", "intestine", "stomach", "viscera", "crop", "gizzard", "tract"},
    "heart": {"heart", "cardiac", "ventricle", "atrium"},
    "beak": {"beak", "beaks", "bill", "rhamphotheca"},
    "skull": {"skull", "cranium", "cranial"},
}

_MITOSIS_CONTEXT_WORDS = {
    "cell",
    "cells",
    "division",
    "chromosome",
    "chromosomes",
    "prophase",
    "metaphase",
    "anaphase",
    "telophase",
    "interphase",
    "cytokinesis",
    "biology",
    "biological",
    "science",
    "scientific",
    "diagram",
    "cycle",
    "spindle",
    "nucleus",
    "nuclear",
    "meiosis",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3}


def _core_tokens(query: str) -> set[str]:
    tokens = _tokenize(query)
    core = {t for t in tokens if t not in _STOP_WORDS}
    return core or tokens


def _token_stem_match(term: str, haystack_tokens: set[str]) -> bool:
    if term in haystack_tokens:
        return True
    if term.endswith("s") and len(term) > 4 and term[:-1] in haystack_tokens:
        return True
    if f"{term}s" in haystack_tokens:
        return True
    return False


def _score_sketchfab_result(
    result: dict[str, Any],
    core_terms: set[str],
    item_name_l: str,
) -> float | None:
    name = str(result.get("name", "")).lower()
    desc = str(result.get("description", "")).lower()
    tags = " ".join(
        str(t.get("name", "")).lower()
        for t in (result.get("tags") or [])
        if isinstance(t, dict)
    )
    name_tokens = _tokenize(name)
    tag_tokens = _tokenize(tags)
    desc_tokens = _tokenize(desc)
    all_tokens = name_tokens | tag_tokens | desc_tokens

    if result.get("isAgeRestricted") or result.get("isProtected"):
        return None
    if _NEGATIVE_HINTS & (name_tokens | tag_tokens):
        return None

    # Reject "by mitosis" (creator/artist name) and require biology context for mitosis queries
    if "mitosis" in item_name_l:
        if "by mitosis" in name or not (_MITOSIS_CONTEXT_WORDS & all_tokens):
            return None

    # Enforce anatomical part integrity (e.g., 'skeleton' query must NOT match a standalone 'skull',
    # 'digestive' query must NOT match a pigeon toe bone 'phalanx', 'beak' must mention beak/bill)
    for part_key, allowed_words in _REQUIRED_PART_GROUPS.items():
        if part_key in item_name_l:
            if not (allowed_words & name_tokens):
                return None
    if "skeleton" in item_name_l and "skull" in name_tokens and "skeleton" not in name_tokens:
        return None

    # Require core subject tokens to match directly in the model title or tags
    title_hits = sum(1 for t in core_terms if _token_stem_match(t, name_tokens))
    tag_hits = sum(1 for t in core_terms if _token_stem_match(t, tag_tokens))
    matched_title_or_tag = sum(1 for t in core_terms if _token_stem_match(t, name_tokens | tag_tokens))

    if len(core_terms) == 1:
        if matched_title_or_tag < 1:
            return None
    else:
        required = min(len(core_terms), 2)
        if matched_title_or_tag < required:
            return None

    pos = len(_POSITIVE_HINTS & all_tokens)
    score = title_hits * 6.0 + tag_hits * 2.5 + pos * 0.8
    if result.get("isDownloadable"):
        score += 1.0
    return score


async def _verify_url_200(client: httpx.AsyncClient, url: str) -> bool:
    if not url:
        return False
    try:
        resp = await client.head(url, follow_redirects=True, timeout=15.0)
        if resp.status_code == 200:
            return True
        if resp.status_code in (403, 405, 406):
            async with client.stream("GET", url, follow_redirects=True, timeout=15.0) as get_resp:
                return get_resp.status_code == 200
    except Exception:
        return False
    return False


async def _search_sketchfab(
    client: httpx.AsyncClient,
    query: str,
    downloadable_only: bool,
) -> list[dict[str, Any]]:
    params: dict[str, str] = {
        "type": "models",
        "q": query,
        "count": "15",
        "sort_by": "-relevance",
    }
    if downloadable_only:
        params["downloadable"] = "true"

    headers: dict[str, str] = {}
    if SKETCHFAB_API_TOKEN:
        headers["Authorization"] = f"Token {SKETCHFAB_API_TOKEN}"

    resp = await client.get(SKETCHFAB_SEARCH_URL, params=params, headers=headers, timeout=20.0)
    resp.raise_for_status()
    return resp.json().get("results") or []


def _rank_results(
    results: list[dict[str, Any]],
    query: str,
    item_name_l: str,
) -> list[dict[str, Any]]:
    if not results:
        return []
    core_terms = _core_tokens(query)
    if not core_terms:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in results:
        sc = _score_sketchfab_result(r, core_terms, item_name_l)
        if sc is not None:
            scored.append((sc, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored]


def _pick_best_result(
    results: list[dict[str, Any]],
    query: str,
    item_name_l: str,
) -> dict[str, Any] | None:
    ranked = _rank_results(results, query, item_name_l)
    return ranked[0] if ranked else None


def _extract_sketchfab_metadata(model: dict[str, Any]) -> dict[str, str]:
    uid = str(model.get("uid", ""))
    viewer_url = str(model.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}")
    embed_url = f"https://sketchfab.com/models/{uid}/embed" if uid else ""
    lic = model.get("license") or {}
    license_label = str(lic.get("label") or lic.get("fullName") or lic.get("slug") or "Standard/Unspecified")
    user = model.get("user") or {}
    author = str(user.get("displayName") or user.get("username") or "Unknown")
    author_url = str(user.get("profileUrl") or "")
    attribution = f"{author} ({author_url})" if author_url else author
    return {
        "uid": uid,
        "name": str(model.get("name", "")),
        "viewer_url": viewer_url,
        "embed_url": embed_url,
        "license": license_label,
        "attribution": attribution,
    }


MAX_MODEL_DOWNLOAD_BYTES = 250 * 1024 * 1024  # 250 MB safety cap per 3D model


async def _download_sketchfab_asset(
    client: httpx.AsyncClient,
    uid: str,
    dest_dir: Path,
    slug: str,
) -> tuple[Path | None, str]:
    if not SKETCHFAB_API_TOKEN:
        return None, "No SKETCHFAB_API_TOKEN configured in .env"

    headers = {"Authorization": f"Token {SKETCHFAB_API_TOKEN}"}
    dl_meta_url = SKETCHFAB_DOWNLOAD_URL.format(uid=uid)
    resp = None
    for attempt in range(1, 4):
        try:
            resp = await client.get(dl_meta_url, headers=headers, timeout=25.0)
        except httpx.RequestError as exc:
            logger.warning("Transient network error on Sketchfab download meta (%s); retry %d/3", exc, attempt)
            import asyncio as _asyncio
            await _asyncio.sleep(2.0 * attempt)
            continue
        if resp.status_code == 429:
            retry_after = min(60, int(resp.headers.get("Retry-After", "15") or "15"))
            logger.warning("Sketchfab download API rate-limited (429); sleeping %ds (attempt %d/3)...", retry_after, attempt)
            import asyncio as _asyncio
            await _asyncio.sleep(retry_after)
            continue
        break
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else 0
        return None, f"Sketchfab download API HTTP {code}"

    formats = resp.json()
    chosen_ext = ""
    chosen_url = ""
    declared_size = 0
    for fmt_key, ext in (("glb", "glb"), ("gltf", "zip"), ("usdz", "usdz"), ("source", "zip")):
        info = formats.get(fmt_key)
        if isinstance(info, dict) and info.get("url"):
            size = int(info.get("size") or 0)
            if size > MAX_MODEL_DOWNLOAD_BYTES:
                continue
            chosen_ext = ext
            chosen_url = str(info["url"])
            declared_size = size
            break

    if not chosen_url:
        return None, "Oversized (> 250 MB cap) or no suitable downloadable format"

    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / f"{slug}_sketchfab.{chosen_ext}"

    total_bytes = 0
    async with client.stream("GET", chosen_url, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as stream:
        stream.raise_for_status()
        with target_path.open("wb") as fh:
            async for chunk in stream.aiter_bytes(chunk_size=65536):
                total_bytes += len(chunk)
                if total_bytes > MAX_MODEL_DOWNLOAD_BYTES:
                    fh.close()
                    target_path.unlink(missing_ok=True)
                    return None, "Aborted oversized download (> 250 MB cap)"
                fh.write(chunk)

    logger.info("Downloaded 3D asset: %s (%.2f MB)", target_path, total_bytes / (1024 * 1024))
    return target_path, f"ok ({total_bytes} bytes)"


async def _search_morphosource(client: httpx.AsyncClient, query: str) -> dict[str, Any] | None:
    params = {"q": query, "per_page": "3"}
    headers = {"Accept": "application/json"}
    if MORPHOSOURCE_API_KEY:
        headers["Authorization"] = f"Bearer {MORPHOSOURCE_API_KEY}"
    try:
        resp = await client.get(MORPHOSOURCE_SEARCH_URL, params=params, headers=headers, timeout=15.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        media_list = (data.get("response") or {}).get("media") or []
        if not media_list:
            return None
        first = media_list[0]
        media_id = first.get("id")
        if not media_id:
            return None
        page_url = f"https://www.morphosource.org/concern/media/{media_id}"
        if not await _verify_url_200(client, page_url):
            return None
        return {
            "name": str(first.get("title") or first.get("id")),
            "viewer_url": page_url,
            "embed_url": "",
            "license": str(first.get("rights_statement") or "See MorphoSource record"),
            "attribution": str(first.get("creator") or "MorphoSource contributor"),
        }
    except Exception as exc:
        logger.debug("MorphoSource fallback failed for '%s': %s", query, exc)
        return None


def _build_search_queries(item: dict[str, Any], canonical_name: str) -> list[str]:
    clean_name = item["Clean_Item_Name"]
    queries: list[str] = []
    for candidate in (canonical_name, clean_name):
        q = re.sub(r"[-_/]+", " ", str(candidate or "")).strip()
        q = re.sub(r"\s+", " ", q)
        if q and q.lower() not in {x.lower() for x in queries}:
            queries.append(q)

    name_l = clean_name.lower()
    if "mitosis" in name_l:
        queries.extend(["mitosis cell division", "mitosis"])
    elif "pigeon" in name_l and "digestive" in name_l:
        queries.extend(["bird digestive system", "avian digestive"])
    elif "collection of beaks" in name_l:
        queries.extend(["bird beak", "avian beak", "toucan beak"])
    elif "fish heart" in name_l:
        queries.extend(["fish heart", "shark heart"])
    elif "human skeleton male" in name_l:
        queries.extend(["human skeleton", "full human skeleton"])
    elif "sycon" in name_l:
        queries.extend(["sycon", "calcareous sponge"])
    elif "physalia" in name_l:
        queries.extend(["physalia physalis", "portuguese man o war"])
    elif "ophiocephalus" in name_l or canonical_name.lower() == "channa":
        queries.append("snakehead fish")
    return queries


async def fetch_3d_model(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    canonical_name: str,
) -> dict[str, Any]:
    """Search Sketchfab v3 (+ MorphoSource fallback) and download asset if token permits."""
    ensure_directories()
    queries = _build_search_queries(item, canonical_name)
    item_name_l = item["Clean_Item_Name"].lower()
    dest_dir = MODELS_3D_DIR / item["Section_Folder"] / item["Phylum_Folder"]
    slug = item["Slug"]

    # 1. Try downloadable Sketchfab models first (try up to 3 top candidates if one is oversized)
    dl_candidates: list[tuple[str, dict[str, Any]]] = []
    for q in queries:
        try:
            results = await _search_sketchfab(client, q, downloadable_only=True)
            for cand in _rank_results(results, q, item_name_l)[:3]:
                dl_candidates.append((q, cand))
            if dl_candidates:
                break
        except Exception as exc:
            logger.warning("Sketchfab downloadable search failed for '%s': %s", q, exc)

    if dl_candidates:
        last_fail_meta: dict[str, str] | None = None
        last_fail_msg = ""
        for cand_query, cand_model in dl_candidates:
            meta = _extract_sketchfab_metadata(cand_model)
            url_ok = await _verify_url_200(client, meta["viewer_url"])
            local_path_str = ""
            model_status = "Embed_Only_No_Token"
            model_note = (
                f"Downloadable match for '{cand_query}'. Add SKETCHFAB_API_TOKEN to .env to auto-download .glb/.gltf."
            )

            if not SKETCHFAB_API_TOKEN:
                return {
                    "Model_Status": model_status,
                    "Model_Source": "Sketchfab",
                    "Model_Title": meta["name"],
                    "Model_Page_URL": meta["viewer_url"] if url_ok else "",
                    "Model_Page_HTTP_200": url_ok,
                    "Model_Embed_URL": meta["embed_url"],
                    "Model_License": meta["license"],
                    "Model_Attribution": meta["attribution"],
                    "Model_Local_Path": "",
                    "Model_Notes": model_note,
                }

            try:
                local_path, dl_msg = await _download_sketchfab_asset(client, meta["uid"], dest_dir, slug)
                if local_path:
                    return {
                        "Model_Status": "Downloaded",
                        "Model_Source": "Sketchfab",
                        "Model_Title": meta["name"],
                        "Model_Page_URL": meta["viewer_url"] if url_ok else "",
                        "Model_Page_HTTP_200": url_ok,
                        "Model_Embed_URL": meta["embed_url"],
                        "Model_License": meta["license"],
                        "Model_Attribution": meta["attribution"],
                        "Model_Local_Path": str(local_path),
                        "Model_Notes": f"Downloaded from Sketchfab ({dl_msg}) using query '{cand_query}'.",
                    }
                last_fail_meta = meta
                last_fail_msg = dl_msg
                logger.info("Trying next Sketchfab candidate for '%s' (skipped: %s)", slug, dl_msg)
            except Exception as exc:
                logger.warning("Sketchfab download failed for '%s': %s", meta["uid"], exc)
                last_fail_meta = meta
                last_fail_msg = str(exc)

        if last_fail_meta is not None:
            url_ok = await _verify_url_200(client, last_fail_meta["viewer_url"])
            return {
                "Model_Status": "Download_Failed",
                "Model_Source": "Sketchfab",
                "Model_Title": last_fail_meta["name"],
                "Model_Page_URL": last_fail_meta["viewer_url"] if url_ok else "",
                "Model_Page_HTTP_200": url_ok,
                "Model_Embed_URL": last_fail_meta["embed_url"],
                "Model_License": last_fail_meta["license"],
                "Model_Attribution": last_fail_meta["attribution"],
                "Model_Local_Path": "",
                "Model_Notes": last_fail_msg,
            }

    # 2. Fallback: non-downloadable Sketchfab models (Embed_Only)
    for q in queries:
        try:
            results = await _search_sketchfab(client, q, downloadable_only=False)
            picked = _pick_best_result(results, q, item_name_l)
            if picked:
                meta = _extract_sketchfab_metadata(picked)
                url_ok = await _verify_url_200(client, meta["viewer_url"])
                if url_ok:
                    return {
                        "Model_Status": "Embed_Only",
                        "Model_Source": "Sketchfab",
                        "Model_Title": meta["name"],
                        "Model_Page_URL": meta["viewer_url"],
                        "Model_Page_HTTP_200": True,
                        "Model_Embed_URL": meta["embed_url"],
                        "Model_License": meta["license"],
                        "Model_Attribution": meta["attribution"],
                        "Model_Local_Path": "",
                        "Model_Notes": f"No downloadable model; embed-only match for '{q}'.",
                    }
        except Exception as exc:
            logger.warning("Sketchfab embed search failed for '%s': %s", q, exc)

    # 3. Fallback: MorphoSource API
    for q in queries[:2]:
        ms = await _search_morphosource(client, q)
        if ms:
            return {
                "Model_Status": "MorphoSource_Ref",
                "Model_Source": "MorphoSource",
                "Model_Title": ms["name"],
                "Model_Page_URL": ms["viewer_url"],
                "Model_Page_HTTP_200": True,
                "Model_Embed_URL": "",
                "Model_License": ms["license"],
                "Model_Attribution": ms["attribution"],
                "Model_Local_Path": "",
                "Model_Notes": "Found via MorphoSource fallback.",
            }

    return {
        "Model_Status": "Not_Found",
        "Model_Source": "",
        "Model_Title": "",
        "Model_Page_URL": "",
        "Model_Page_HTTP_200": False,
        "Model_Embed_URL": "",
        "Model_License": "",
        "Model_Attribution": "",
        "Model_Local_Path": "",
        "Model_Notes": f"No relevant 3D model found for queries: {queries}",
    }
