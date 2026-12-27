"""Real-time Geographical Location Agent (iNaturalist + GBIF Occurrence API fallback)."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import httpx

logger = logging.getLogger(__name__)

INAT_OBS_URL = "https://api.inaturalist.org/v1/observations"
GBIF_OCC_URL = "https://api.gbif.org/v1/occurrence/search"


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


def _taxon_matches_canonical(obs_taxon: dict[str, Any], canonical_name: str) -> bool:
    """Reject cross-taxon homonyms (e.g. moth Antheraea for jellyfish Aurelia)."""
    target_l = canonical_name.lower().strip()
    if not target_l:
        return False
    target_genus = target_l.split()[0]

    obs_name = str(obs_taxon.get("name") or "").lower().strip()
    if not obs_name:
        return False

    # Exact species/genus match or same genus prefix (e.g. 'Physalia physalis' for 'Physalia')
    if obs_name == target_l or obs_name.startswith(f"{target_genus} "):
        return True
    # Also accept if target is a binomial and obs matches the full binomial
    return target_l in obs_name


async def _query_inaturalist(
    client: httpx.AsyncClient,
    canonical_name: str,
    expected_phylum: str = "",
) -> dict[str, Any] | None:
    # Request top 5 observations and pick the first whose taxon genuinely matches canonical_name.
    params = {
        "taxon_name": canonical_name,
        "quality_grade": "research",
        "geo": "true",
        "per_page": "5",
        "order_by": "observed_on",
        "order": "desc",
    }
    try:
        resp = await client.get(INAT_OBS_URL, params=params, timeout=20.0)
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except Exception as exc:
        logger.warning("iNaturalist query failed for '%s': %s", canonical_name, exc)
        return None

    for obs in results:
        taxon = obs.get("taxon") or {}
        if not _taxon_matches_canonical(taxon, canonical_name):
            logger.debug(
                "Skipping mismatched iNaturalist taxon '%s' for '%s'",
                taxon.get("name"),
                canonical_name,
            )
            continue

        obs_id = obs.get("id")
        uri = str(obs.get("uri") or (f"https://www.inaturalist.org/observations/{obs_id}" if obs_id else ""))
        location = str(obs.get("location") or "")
        lat_str, lon_str = "", ""
        if "," in location:
            lat_part, lon_part = location.split(",", 1)
            lat_str, lon_str = lat_part.strip(), lon_part.strip()
        place_name = str(obs.get("place_guess") or "").strip() or "Coordinates recorded (place unnamed)"
        obs_date = str(obs.get("observed_on") or obs.get("observed_on_string") or "").strip()
        taxon_label = str(taxon.get("name") or canonical_name)

        # Verify via live JSON API record (iNaturalist web HTML returns 403 to bots via Cloudflare)
        api_verify_url = f"{INAT_OBS_URL}/{obs_id}" if obs_id else ""
        url_ok = await _verify_url_200(client, api_verify_url) if api_verify_url else await _verify_url_200(client, uri)
        today = date.today().isoformat()
        citation = (
            f"iNaturalist research-grade observation of {taxon_label} at {place_name} "
            f"(observed {obs_date or 'date unlisted'}). Accessed {today}. {uri}"
        )
        return {
            "Geo_Status": "Found_iNaturalist",
            "Latest_Location_Name": place_name,
            "Latitude": lat_str,
            "Longitude": lon_str,
            "Observation_Date": obs_date,
            "Geo_Source": "iNaturalist",
            "Geo_Source_URL": uri,
            "Geo_HTTP_200": url_ok,
            "Geo_Citation": citation,
        }

    return None


async def _query_gbif_occurrence(
    client: httpx.AsyncClient,
    gbif_key: int | None,
    canonical_name: str,
) -> dict[str, Any] | None:
    if not gbif_key:
        return None
    params = {
        "taxonKey": str(gbif_key),
        "hasCoordinate": "true",
        "limit": "3",
    }
    try:
        resp = await client.get(GBIF_OCC_URL, params=params, timeout=20.0)
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except Exception as exc:
        logger.warning("GBIF occurrence query failed for key %s: %s", gbif_key, exc)
        return None

    for occ in results:
        occ_key = occ.get("key")
        occ_url = f"https://www.gbif.org/occurrence/{occ_key}" if occ_key else ""
        lat = occ.get("decimalLatitude")
        lon = occ.get("decimalLongitude")
        if lat is None or lon is None:
            continue
        parts = [
            str(occ.get(k) or "").strip()
            for k in ("locality", "stateProvince", "country")
            if occ.get(k)
        ]
        place_name = ", ".join(parts) if parts else str(occ.get("countryCode") or "GBIF recorded coordinate")
        obs_date = str(occ.get("eventDate") or occ.get("year") or "").strip()
        species_label = str(occ.get("species") or occ.get("scientificName") or canonical_name)
        url_ok = await _verify_url_200(client, occ_url)
        today = date.today().isoformat()
        citation = (
            f"GBIF occurrence record for {species_label} at {place_name} "
            f"(date {obs_date or 'unlisted'}). Accessed {today}. {occ_url}"
        )
        return {
            "Geo_Status": "Found_GBIF",
            "Latest_Location_Name": place_name,
            "Latitude": str(lat),
            "Longitude": str(lon),
            "Observation_Date": obs_date,
            "Geo_Source": "GBIF",
            "Geo_Source_URL": occ_url if url_ok else "",
            "Geo_HTTP_200": url_ok,
            "Geo_Citation": citation,
        }
    return None


async def fetch_geo_location(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    canonical_name: str,
    gbif_key: int | None,
) -> dict[str, Any]:
    """Fetch latest real-time sighting for Species track; skip for Anatomy/Chart tracks."""
    if item["Track"] != "Species":
        return {
            "Geo_Status": "Not_Applicable",
            "Latest_Location_Name": "",
            "Latitude": "",
            "Longitude": "",
            "Observation_Date": "",
            "Geo_Source": "",
            "Geo_Source_URL": "",
            "Geo_HTTP_200": False,
            "Geo_Citation": "",
        }

    inat = await _query_inaturalist(client, canonical_name, item.get("Clean_Phylum", ""))
    if inat:
        return inat

    gbif = await _query_gbif_occurrence(client, gbif_key, canonical_name)
    if gbif:
        return gbif

    return {
        "Geo_Status": "Not_Found",
        "Latest_Location_Name": "",
        "Latitude": "",
        "Longitude": "",
        "Observation_Date": "",
        "Geo_Source": "",
        "Geo_Source_URL": "",
        "Geo_HTTP_200": False,
        "Geo_Citation": "",
    }
