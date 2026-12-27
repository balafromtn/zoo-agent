"""CLI entrypoint for the Zoology Museum AI Enrichment & 3D Asset Agent."""

from __future__ import annotations

import argparse
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import random
import sys
import time
from typing import Any

import httpx

from src.article_agent import fetch_trusted_article
from src.cache import AgentCache
from src.cleaner import load_and_clean_catalog
from src.config import (
    API_CONCURRENCY,
    API_TIMEOUT_SECONDS,
    LOG_FILE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PILOT_ITEMS,
    RATE_LIMIT_JITTER,
    SKETCHFAB_API_TOKEN,
    USER_AGENT,
    ensure_directories,
)
from src.exporter import export_results
from src.geo_agent import fetch_geo_location
from src.llm_client import check_ollama_health
from src.model_3d_agent import fetch_3d_model
from src.taxonomy import resolve_taxonomy
from src.writer_agent import generate_description


def setup_logging() -> None:
    """Configure console + UTF-8 rotating file logging (10 MB x 5 backups)."""
    ensure_directories()
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Suppress verbose httpx INFO request logs to avoid flooding logs and recording
    # temporary pre-signed S3 download query strings.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger("zoology_agent")


async def _limited_call(sem: asyncio.Semaphore, coro):
    async with sem:
        await asyncio.sleep(random.uniform(*RATE_LIMIT_JITTER))
        return await coro


async def process_item(
    client: httpx.AsyncClient,
    api_sem: asyncio.Semaphore,
    cache: AgentCache,
    item: dict[str, Any],
    refresh: bool = False,
) -> dict[str, Any]:
    key = item["Canonical_Key"]
    if not refresh:
        cached = cache.get(key)
        if cached is not None:
            logger.info("CACHE HIT | %s (%s)", item["Clean_Item_Name"], item["Track"])
            return cached

    t0 = time.perf_counter()
    logger.info("START     | %s | Section=%s | Phylum=%s | Track=%s",
                item["Clean_Item_Name"], item["Section_Type"], item["Clean_Phylum"], item["Track"])

    # Stage 2: Taxonomic anchor
    tax = await resolve_taxonomy(client, item)
    canonical_name = tax["Canonical_Name"] or item["Clean_Item_Name"]
    gbif_key = tax.get("Taxon_GBIF_Key")

    # Stage 3: Parallel external retrieval (bounded by api_sem = 3 + jitter)
    model_res, article_res, geo_res = await asyncio.gather(
        _limited_call(api_sem, fetch_3d_model(client, item, canonical_name)),
        _limited_call(api_sem, fetch_trusted_article(client, item, canonical_name)),
        _limited_call(api_sem, fetch_geo_location(client, item, canonical_name, gbif_key)),
    )

    combined: dict[str, Any] = {**item, **tax, **model_res, **article_res, **geo_res}

    # Stage 4: Strict 95-105 word description via local Ollama (Semaphore(1) inside llm_client)
    desc_res = await generate_description(client, item, combined)
    combined.update(desc_res)

    cache.set(key, combined, status="ok")
    elapsed = time.perf_counter() - t0
    logger.info(
        "DONE %.1fs | %s | Canon=%s | 3D=%s | Art=%s(%s) | Geo=%s | Words=%d(valid=%s)",
        elapsed,
        item["Clean_Item_Name"],
        canonical_name,
        combined["Model_Status"],
        combined["Article_Source"][:14] or "NONE",
        combined["Article_HTTP_Status"],
        combined["Geo_Status"],
        combined["Description_Word_Count"],
        combined["Description_Valid"],
    )
    return combined


def _print_summary(records: list[dict[str, Any]], mode: str, exports: dict[str, Any], elapsed_s: float) -> None:
    total = len(records)
    valid_desc = sum(1 for r in records if r.get("Description_Valid"))
    art_200 = sum(1 for r in records if r.get("Article_HTTP_Status") == 200)
    downloaded_3d = sum(1 for r in records if r.get("Model_Status") == "Downloaded")
    found_any_3d = sum(1 for r in records if r.get("Model_Status") not in ("", "Not_Found"))
    geo_applicable = [r for r in records if r.get("Track") == "Species"]
    geo_found = sum(1 for r in geo_applicable if str(r.get("Geo_Status", "")).startswith("Found"))

    print("\n" + "=" * 92)
    print(f"ZOOLOGY MUSEUM AGENT SUMMARY ({mode.upper()} MODE) — {total} items in {elapsed_s:.1f}s")
    print("=" * 92)
    print(f"  Ollama Model          : {OLLAMA_MODEL} @ {OLLAMA_BASE_URL} (think=False, num_ctx=4096)")
    print(f"  Sketchfab Token       : {'Configured' if SKETCHFAB_API_TOKEN else 'NOT SET (Embed-only mode)'}")
    print(f"  Descriptions 95-105w  : {valid_desc}/{total}")
    print(f"  Articles HTTP 200     : {art_200}/{total}")
    print(f"  3D Models Found       : {found_any_3d}/{total} (Downloaded: {downloaded_3d}/{total})")
    print(f"  Species Geo Located   : {geo_found}/{len(geo_applicable)}")
    print("-" * 92)
    for r in records:
        print(
            f"  * {r['Clean_Item_Name']:<25} | Track={r['Track']:<13} | "
            f"Canon={str(r.get('Canonical_Name','')):<18} | "
            f"3D={r.get('Model_Status',''):<20} | "
            f"Art={r.get('Article_HTTP_Status',0)} | "
            f"Geo={r.get('Geo_Status',''):<17} | "
            f"Words={r.get('Description_Word_Count',0)}"
        )
    print("-" * 92)
    for label, path in exports.items():
        print(f"  Export [{label:<12}] : {path}")
    print(f"  Execution Log         : {LOG_FILE}")
    print("=" * 92 + "\n")


async def run_pipeline(mode: str, refresh: bool, only_keys_file: str | None = None) -> int:
    ensure_directories()
    logger.info("=== Pipeline run started | mode=%s | refresh=%s | only_keys=%s | log=%s ===",
                mode, refresh, only_keys_file or "ALL", LOG_FILE)
    raw_df, unique_df = load_and_clean_catalog()

    only_keys: set[str] | None = None
    if only_keys_file:
        with open(only_keys_file, encoding="utf-8") as fh:
            only_keys = {line.strip().lower() for line in fh if line.strip()}
        logger.info("Targeted refresh enabled for %d keys from %s", len(only_keys), only_keys_file)

    if mode == "pilot":
        pilot_set = {k.lower().strip() for k in PILOT_ITEMS}
        selected_df = unique_df[unique_df["Canonical_Key"].isin(pilot_set)].copy()
        # Preserve the exact prompt order
        order_map = {k.lower().strip(): i for i, k in enumerate(PILOT_ITEMS)}
        selected_df["_ord"] = selected_df["Canonical_Key"].map(order_map)
        selected_df = selected_df.sort_values("_ord").drop(columns=["_ord"])
        missing = pilot_set - set(selected_df["Canonical_Key"])
        if missing:
            logger.error("Pilot items missing from cleaned catalog: %s", sorted(missing))
            return 1
    else:
        selected_df = unique_df.copy()

    items = selected_df.to_dict(orient="records")
    cache = AgentCache()
    api_sem = asyncio.Semaphore(API_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT}
    t_start = time.perf_counter()

    try:
        async with httpx.AsyncClient(headers=headers, timeout=API_TIMEOUT_SECONDS) as client:
            if not await check_ollama_health(client):
                logger.error("Aborting: Ollama server or model '%s' is unavailable.", OLLAMA_MODEL)
                return 2

            results: list[dict[str, Any]] = []
            for idx, item in enumerate(items, start=1):
                item_refresh = refresh or (only_keys is not None and item["Canonical_Key"] in only_keys)
                res = await process_item(client, api_sem, cache, item, refresh=item_refresh)
                results.append(res)
                if mode == "full" and only_keys is None and idx % 25 == 0:
                    export_results(raw_df, results, mode=mode)
                    logger.info("CHECKPOINT | Exported %d/%d items.", idx, len(items))

        exports = export_results(raw_df, results, mode=mode)
        _print_summary(results, mode, exports, time.perf_counter() - t_start)
        logger.info("SQLite cache now contains %d total records.", cache.count())
        return 0
    finally:
        cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Zoology Museum AI Enrichment & 3D Asset Agent")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true", help="Run the 10-item pilot test.")
    group.add_argument("--full", action="store_true", help="Run on all unique catalog items.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cache and re-fetch items.")
    parser.add_argument("--only-keys-file", type=str, default=None, help="File of canonical keys (one per line) to force-refresh.")
    args = parser.parse_args()

    mode = "pilot" if args.pilot else "full"
    exit_code = asyncio.run(run_pipeline(mode=mode, refresh=args.refresh, only_keys_file=args.only_keys_file))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
