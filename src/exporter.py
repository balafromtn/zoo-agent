"""Stage 5: Map enriched canonical entities back to all 519 Record_IDs and export."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .config import EXPORTS_DIR, ensure_directories

logger = logging.getLogger(__name__)

ENRICHED_FIELDS = [
    "Record_IDs",
    "Occurrence_Count",
    "Track",
    "Slug",
    "Canonical_Name",
    "Taxon_GBIF_Key",
    "Match_Type",
    "Taxon_Rank",
    "Taxon_Order",
    "Taxon_Family",
    "LLM_Repaired_Name",
    "Model_Status",
    "Model_Source",
    "Model_Title",
    "Model_Page_URL",
    "Model_Page_HTTP_200",
    "Model_Embed_URL",
    "Model_License",
    "Model_Attribution",
    "Model_Local_Path",
    "Model_Notes",
    "Article_Source",
    "Article_Title",
    "Article_DOI",
    "Article_URL",
    "Article_HTTP_Status",
    "Article_Citation",
    "Geo_Status",
    "Latest_Location_Name",
    "Latitude",
    "Longitude",
    "Observation_Date",
    "Geo_Source",
    "Geo_Source_URL",
    "Geo_HTTP_200",
    "Geo_Citation",
    "Museum_Description",
    "Description_Word_Count",
    "Description_Valid",
    "Description_Attempts",
]


def export_results(
    raw_df: pd.DataFrame,
    unique_records: list[dict[str, Any]],
    mode: str = "full",
) -> dict[str, Path]:
    """Export enriched 519-row CSV/XLSX, unique JSON, and needs_manual_review CSV."""
    ensure_directories()

    by_key = {rec["Canonical_Key"]: rec for rec in unique_records}

    # Build enriched lookup DataFrame from processed unique items
    enriched_rows = []
    for rec in unique_records:
        row: dict[str, Any] = {"Canonical_Key": rec["Canonical_Key"]}
        for field in ENRICHED_FIELDS:
            row[field] = rec.get(field, "")
        enriched_rows.append(row)
    enriched_df = pd.DataFrame(enriched_rows) if enriched_rows else pd.DataFrame(columns=["Canonical_Key", *ENRICHED_FIELDS])

    # Join back onto all 519 original catalog rows via Canonical_Key
    merged_df = raw_df.merge(enriched_df, on="Canonical_Key", how="left")

    # Flag items missing downloaded 3D model or missing verified Article_URL
    model_status_series = merged_df["Model_Status"].fillna("").astype(str)
    article_url_series = merged_df["Article_URL"].fillna("").astype(str).str.strip()
    if mode == "pilot":
        # During pilot mode, scope review export strictly to pilot items so untouched rows don't drown it
        pilot_keys = set(by_key.keys())
        review_source = merged_df[merged_df["Canonical_Key"].isin(pilot_keys)].copy()
    else:
        review_source = merged_df.copy()

    review_mask = (
        (review_source["Model_Status"].fillna("").astype(str) != "Downloaded")
        | (review_source["Article_URL"].fillna("").astype(str).str.strip() == "")
    )
    review_df = review_source[review_mask].copy()

    csv_path = EXPORTS_DIR / "museum_enriched_519_rows.csv"
    xlsx_path = EXPORTS_DIR / "museum_enriched_519_rows.xlsx"
    json_path = EXPORTS_DIR / "museum_unique_426_items.json"
    review_path = EXPORTS_DIR / "needs_manual_review.csv"

    merged_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    merged_df.to_excel(xlsx_path, index=False, engine="openpyxl")

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(unique_records, fh, indent=2, ensure_ascii=False)

    review_df.to_csv(review_path, index=False, encoding="utf-8-sig")

    logger.info(
        "Exports written: %s (%d rows), %s, %s (%d unique items), %s (%d review rows)",
        csv_path.name,
        len(merged_df),
        xlsx_path.name,
        json_path.name,
        len(unique_records),
        review_path.name,
        len(review_df),
    )

    return {
        "csv_519": csv_path,
        "xlsx_519": xlsx_path,
        "json_unique": json_path,
        "needs_review": review_path,
    }
