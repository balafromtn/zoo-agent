"""Stage 2: Taxonomic anchoring via GBIF Match + Search API + local Ollama fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from .llm_client import query_ollama

logger = logging.getLogger(__name__)

GBIF_MATCH_URL = "https://api.gbif.org/v1/species/match"
GBIF_SEARCH_URL = "https://api.gbif.org/v1/species/search"

# Map museum Phylum_or_Group labels to canonical GBIF phyla (prevents cross-phylum homonyms)
MUSEUM_TO_GBIF_PHYLUM: dict[str, set[str]] = {
    "PHYLUM PORIFERA": {"Porifera"},
    "PHYLUM COELENTERATA": {"Cnidaria", "Ctenophora"},
    "PHYLUM PLATYHELMINTHES": {"Platyhelminthes"},
    "PHYLUM ASCHELMINTHES": {"Nematoda", "Rotifera", "Acanthocephala"},
    "PHYLUM ANNELIDA": {"Annelida", "Sipuncula", "Echiura"},
    "PHYLUM ARTHROPODA": {"Arthropoda"},
    "PHYLUM MOLLUSCA": {"Mollusca"},
    "PHYLUM ECHINODERMATA": {"Echinodermata"},
    "PROCHORDATA": {"Chordata", "Hemichordata"},
    "PHYLUM PISCES": {"Chordata"},
    "PHYLUM AMPHIBIA": {"Chordata"},
    "PHYLUM REPTILIA": {"Chordata"},
    "PHYLUM AVES": {"Chordata"},
    "SPECIMEN OF AVES": {"Chordata"},
    "SPECIMEN OF MAMMALS": {"Chordata"},
    "LARGE SPECIMEN": {"Chordata", "Mollusca", "Arthropoda", "Cnidaria"},
}

# Verified museum label typos & common names -> canonical scientific taxa
KNOWN_TAXON_FIXES: dict[str, str] = {
    "adosia coronosa": "Adocia",
    "amphystoma": "Ambystoma",
    "antenna rius": "Antennarius",
    "babler": "Turdoides",
    "bat": "Chiroptera",
    "boleopthalamus": "Boleophthalmus",
    "bull frog": "Hoplobatrachus",
    "butterfly": "Rhopalocera",
    "caebasu": "Labeo calbasu",
    "cat fish (murrel)": "Channa",
    "centipede": "Chilopoda",
    "chetopterus": "Chaetopterus",
    "chondrichthyes (zyganea)": "Sphyrna",
    "crab": "Brachyura",
    "crow": "Corvus",
    "dendalium shell": "Dentalium",
    "drago": "Draco",
    "dragon fly": "Anisoptera",
    "entroplus": "Etroplus",
    "eurasian hoope": "Upupa epops",
    "geomyda atrijuca": "Melanochelys trijuga",
    "grylotalpa": "Gryllotalpa",
    "hemirampus": "Hemiramphus",
    "histlophorus": "Istiophorus",
    "horpodon": "Harpadon",
    "labeo bogget": "Labeo boggut",
    "lchinus": "Echinus",
    "mange robin": "Copsychus saularis",
    "meandria": "Meandrina",
    "mylobates": "Myliobatis",
    "notarcus": "Notarchus",
    "oleotris": "Eleotris",
    "patelle": "Patella",
    "periopthalmus": "Periophthalmus",
    "phyronosoma": "Phrynosoma",
    "polyno": "Polynoidae",
    "rhinobates": "Rhinobatos",
    "rhinocerous beetle": "Oryctes",
    "saccobrancheolus": "Heteropneustes",
    "salamacis": "Salmacis",
    "sciana": "Sciaena",
    "sitana pontchriana": "Sitana ponticeriana",
    "syngnatus": "Syngnathus",
    "teleostet": "Teleostei",
    "teribella": "Terebella",
    "tetradon": "Tetraodon",
    "thelybhonus": "Thelyphonus",
    "thenus orentalis": "Thenus orientalis",
    "tropidonotus": "Xenochrophis",
    "trygon": "Dasyatis",
    "uberodon tabrobanicus": "Uperodon taprobanicus",
    "uromastrix": "Uromastyx",
    "vaginullus": "Vaginulus",
    "wallango": "Wallago",
}

# Common non-taxonomic qualifiers found in museum labels
_QUALIFIER_RE = re.compile(
    r"\b(male|female|larva|colony|sponge|adult|young|specimen|ts|shell|preserved)\b",
    flags=re.IGNORECASE,
)


def _clean_taxon_query(name: str) -> str:
    cleaned = _QUALIFIER_RE.sub("", name)
    cleaned = re.sub(r"[-_/()]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _expected_phyla(museum_phylum: str) -> set[str]:
    return MUSEUM_TO_GBIF_PHYLUM.get(museum_phylum.upper().strip(), set())


def _phylum_matches(record: dict[str, Any], expected: set[str]) -> bool:
    if not expected:
        return True
    rec_phylum = str(record.get("phylum") or "").strip()
    return bool(rec_phylum and rec_phylum in expected)


async def _gbif_match(client: httpx.AsyncClient, name: str) -> dict[str, Any]:
    params = {"name": name, "kingdom": "Animalia"}
    resp = await client.get(GBIF_MATCH_URL, params=params, timeout=20.0)
    resp.raise_for_status()
    return resp.json()


async def _gbif_search_animalia(
    client: httpx.AsyncClient,
    name: str,
    expected_phyla: set[str],
) -> dict[str, Any] | None:
    """Deterministic fallback using GBIF /v1/species/search filtered by Animalia & phylum.

    Catches taxa like Physalia (where /species/match wrongly falls back to Kingdom Animalia)
    and resolves cross-phylum homonyms/synonyms like Ophiocephalus -> Channa (Chordata).
    """
    params = {
        "q": name,
        "highertaxonKey": "1",  # Kingdom Animalia
        "limit": "15",
    }
    try:
        resp = await client.get(GBIF_SEARCH_URL, params=params, timeout=20.0)
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except Exception as exc:
        logger.warning("GBIF search error for '%s': %s", name, exc)
        return None

    name_l = name.lower().strip()
    candidates: list[tuple[int, dict[str, Any]]] = []
    for rec in results:
        if str(rec.get("kingdom") or "") != "Animalia":
            continue
        canon = str(rec.get("canonicalName") or "").lower().strip()
        if canon != name_l:
            continue
        rank = str(rec.get("rank") or "").upper()
        if rank in {"KINGDOM", "PHYLUM", "CLASS"}:
            continue

        status = str(rec.get("taxonomicStatus") or "").upper()
        phy_ok = _phylum_matches(rec, expected_phyla)
        if expected_phyla and not phy_ok:
            continue

        score = 0
        if phy_ok:
            score += 20
        if rank in {"GENUS", "SPECIES"}:
            score += 10
        if status == "ACCEPTED":
            score += 5
        elif status == "SYNONYM" and rec.get("acceptedKey"):
            score += 4
        candidates.append((score, rec))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    best = candidates[0][1]
    # Normalize fields to match /v1/species/match shape
    return {
        "usageKey": best.get("key"),
        "acceptedUsageKey": best.get("acceptedKey"),
        "canonicalName": best.get("canonicalName"),
        "scientificName": best.get("scientificName"),
        "rank": best.get("rank"),
        "order": best.get("order"),
        "family": best.get("family"),
        "phylum": best.get("phylum"),
        "status": best.get("taxonomicStatus"),
        "matchType": "SEARCH_EXACT",
    }


async def _llm_repair_taxon_name(
    client: httpx.AsyncClient,
    item_name: str,
    phylum: str,
) -> str:
    # Deliberately NO example species names in prompt so small local models don't copy them.
    system_prompt = (
        "You are a zoology taxonomist. If the provided museum label has a spelling typo "
        "or an obsolete genus name, return ONLY the corrected modern scientific genus or "
        "binomial name. If unsure, return the word UNKNOWN. Do not add quotes or explanations."
    )
    prompt = (
        f"Museum specimen label: {item_name}\n"
        f"Museum group/phylum: {phylum}\n"
        "Output ONLY the corrected scientific name or UNKNOWN."
    )
    raw = await query_ollama(client, prompt, system_prompt=system_prompt, temperature=0.0)
    first_line = raw.splitlines()[0].strip().strip("`\"'*.,;:")
    if not first_line or first_line.upper() == "UNKNOWN" or len(first_line.split()) > 3:
        return ""
    return first_line


def _is_usable_gbif_match(data: dict[str, Any], expected_phyla: set[str]) -> bool:
    match_type = str(data.get("matchType", "NONE")).upper()
    rank = str(data.get("rank", "")).upper()
    if match_type == "NONE" or rank in {"KINGDOM", "PHYLUM", "CLASS", ""}:
        return False
    if expected_phyla and not _phylum_matches(data, expected_phyla):
        return False
    return bool(data.get("usageKey") or data.get("canonicalName"))


async def _resolve_accepted_name(
    client: httpx.AsyncClient,
    data: dict[str, Any],
) -> tuple[str, int | None, str, str, str]:
    status = str(data.get("status", "")).upper()
    accepted_key = data.get("acceptedUsageKey") or data.get("usageKey")
    canonical = str(data.get("canonicalName") or data.get("scientificName") or "")
    order = str(data.get("order") or "")
    family = str(data.get("family") or "")

    if status == "SYNONYM" and accepted_key and accepted_key != data.get("usageKey"):
        try:
            resp = await client.get(f"https://api.gbif.org/v1/species/{accepted_key}", timeout=15.0)
            if resp.status_code == 200:
                acc = resp.json()
                acc_name = acc.get("canonicalName") or acc.get("scientificName")
                if acc_name:
                    order = str(acc.get("order") or order)
                    family = str(acc.get("family") or family)
                    return (
                        str(acc_name),
                        int(accepted_key),
                        f"{data.get('matchType', 'EXACT')}_SYNONYM_RESOLVED",
                        order,
                        family,
                    )
        except Exception as exc:
            logger.debug("Could not resolve accepted GBIF key %s: %s", accepted_key, exc)

    key_int = int(accepted_key) if accepted_key is not None else None
    return canonical, key_int, str(data.get("matchType", "NONE")), order, family


async def resolve_taxonomy(
    client: httpx.AsyncClient,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Resolve taxonomy for Species items; return Not_Applicable for non-Species tracks."""
    track = item["Track"]
    clean_name = item["Clean_Item_Name"]
    phylum = item["Clean_Phylum"]

    if track != "Species":
        return {
            "Canonical_Name": clean_name,
            "Taxon_GBIF_Key": None,
            "Match_Type": "Not_Applicable",
            "Taxon_Rank": "",
            "Taxon_Order": "",
            "Taxon_Family": "",
            "LLM_Repaired_Name": "",
        }

    expected = _expected_phyla(phylum)
    candidates: list[str] = []
    known_fix = KNOWN_TAXON_FIXES.get(clean_name.lower().strip())
    if known_fix:
        candidates.append(known_fix)
    candidates.append(clean_name)
    simplified = _clean_taxon_query(clean_name)
    if simplified and simplified.lower() not in {c.lower() for c in candidates}:
        candidates.append(simplified)

    best_data: dict[str, Any] = {}

    # 1. Primary: GBIF /v1/species/match (fast exact match, phylum-strict first)
    for cand in candidates:
        try:
            data = await _gbif_match(client, cand)
            if _is_usable_gbif_match(data, expected):
                best_data = data
                break
        except Exception as exc:
            logger.warning("GBIF match error for '%s': %s", cand, exc)

    # 1b. Relax phylum constraint if museum label is misfiled (e.g., BAT under AVES, MYLOBATES under AMPHIBIA)
    if not best_data and expected:
        for cand in candidates:
            try:
                data = await _gbif_match(client, cand)
                if _is_usable_gbif_match(data, set()):
                    logger.info(
                        "GBIF matched '%s' across museum phylum '%s' -> actual phylum '%s'",
                        cand,
                        phylum,
                        data.get("phylum"),
                    )
                    best_data = data
                    break
            except Exception as exc:
                logger.warning("GBIF relaxed match error for '%s': %s", cand, exc)

    # 2. Deterministic fallback: GBIF /v1/species/search filtered by Animalia + museum phylum
    if not best_data:
        for cand in candidates:
            hit = await _gbif_search_animalia(client, cand, expected)
            if hit:
                best_data = hit
                logger.info(
                    "GBIF search resolved '%s' (%s) -> '%s' (status=%s)",
                    cand,
                    phylum,
                    hit.get("canonicalName"),
                    hit.get("status"),
                )
                break

    # 3. Last resort: local Ollama typo/synonym repair validated against GBIF + phylum
    llm_repaired = ""
    if not best_data:
        try:
            repaired = await _llm_repair_taxon_name(client, clean_name, phylum)
            if repaired and repaired.lower() != clean_name.lower():
                logger.info("Ollama taxon repair candidate: '%s' (%s) -> '%s'", clean_name, phylum, repaired)
                repaired_data = await _gbif_match(client, repaired)
                if _is_usable_gbif_match(repaired_data, expected):
                    best_data = repaired_data
                    llm_repaired = repaired
                else:
                    search_hit = await _gbif_search_animalia(client, repaired, expected)
                    if search_hit:
                        best_data = search_hit
                        llm_repaired = repaired
        except Exception as exc:
            logger.warning("Ollama taxon repair failed for '%s': %s", clean_name, exc)

    if best_data:
        canonical, gbif_key, match_type, order, family = await _resolve_accepted_name(client, best_data)
        return {
            "Canonical_Name": canonical or llm_repaired or clean_name,
            "Taxon_GBIF_Key": gbif_key,
            "Match_Type": f"{match_type}_LLM_REPAIRED" if llm_repaired else match_type,
            "Taxon_Rank": str(best_data.get("rank", "")),
            "Taxon_Order": order,
            "Taxon_Family": family,
            "LLM_Repaired_Name": llm_repaired,
        }

    return {
        "Canonical_Name": clean_name,
        "Taxon_GBIF_Key": None,
        "Match_Type": "NONE",
        "Taxon_Rank": "",
        "Taxon_Order": "",
        "Taxon_Family": "",
        "LLM_Repaired_Name": "",
    }
