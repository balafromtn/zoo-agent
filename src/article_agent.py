"""Trusted Article Agent: Crossref DOI + Wikipedia REST API with strict HTTP 200 checks."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any
from urllib.parse import quote

import httpx

from .config import CONTACT_EMAIL

logger = logging.getLogger(__name__)

CROSSREF_URL = "https://api.crossref.org/works"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Skip peer-review commentary, decision letters, dictionaries, and author responses
_REJECT_DOI_SUBSTRINGS = (
    "10.1093/oed/",
    "/review",
    "/decision",
    "/response",
    ".sa1",
    ".sa2",
    ".sa3",
    ".sa4",
    ".sa0",
)

_REJECT_TITLE_PREFIXES = (
    "review for",
    "reviewer #",
    "reviewer 1",
    "reviewer 2",
    "author response",
    "decision letter",
    "reply to",
    "erratum",
    "corrigendum",
)

_REJECT_WORK_TYPES = {
    "peer-review",
    "reference-entry",
    "dataset",
    "component",
    "other",
    "report-component",
}

# Hints to disambiguate homonyms (e.g., Aurelia jellyfish vs Paramecium aurelia vs given name)
_PHYLUM_BIO_HINTS: dict[str, str] = {
    "PHYLUM PORIFERA": "sponge",
    "PHYLUM COELENTERATA": "cnidarian",
    "PHYLUM PLATYHELMINTHES": "flatworm",
    "PHYLUM ASCHELMINTHES": "nematode",
    "PHYLUM ANNELIDA": "annelid",
    "PHYLUM ARTHROPODA": "arthropod",
    "PHYLUM MOLLUSCA": "mollusc",
    "PHYLUM ECHINODERMATA": "echinoderm",
    "PROCHORDATA": "chordate",
    "PHYLUM PISCES": "fish",
    "PHYLUM AMPHIBIA": "amphibian",
    "PHYLUM REPTILIA": "reptile",
    "PHYLUM AVES": "bird",
    "SPECIMEN OF AVES": "bird",
    "SPECIMEN OF MAMMALS": "mammal",
}

# Non-biological Wikipedia summary markers to reject homonym pages (names, places, brands, etc.)
_NON_BIO_WIKI_MARKERS = (
    "given name",
    "surname",
    "disambiguation",
    "municipality",
    "village in",
    "album by",
    "song by",
    "film directed",
    "software",
    "video game",
    "asteroid",
    "mythology",
)

_BIO_WIKI_MARKERS = (
    "species",
    "genus",
    "phylum",
    "family",
    "order",
    "class",
    "animal",
    "marine",
    "freshwater",
    "organism",
    "jellyfish",
    "cnidari",
    "sponge",
    "porifer",
    "fish",
    "bird",
    "mammal",
    "reptile",
    "amphibian",
    "insect",
    "arthropod",
    "mollusc",
    "mollusk",
    "worm",
    "anatomy",
    "skeleton",
    "skull",
    "heart",
    "organ",
    "cell",
    "mitosis",
    "meiosis",
    "biology",
    "biological",
    "zoology",
    "beak",
    "digestive",
    "vertebrate",
    "invertebrate",
)

# Specific cross-genus homonym phrases in Crossref titles (e.g. Paramecium aurelia when querying cnidarian Aurelia)
_PHYLUM_WRONG_TITLE_TERMS: dict[str, set[str]] = {
    "PHYLUM COELENTERATA": {"paramecium", "ciliate", "protozoa", "bacteria", "plant", "butterfly", "moth"},
    "PHYLUM PORIFERA": {"plant", "fungus", "mammal", "paramecium"},
    "PHYLUM PISCES": {"plant", "fungus", "butterfly", "moth", "snail"},
}


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3}


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", str(text or "")).strip()


async def _check_http_200(client: httpx.AsyncClient, url: str) -> tuple[bool, int]:
    """Strictly verify a URL resolves to HTTP 200 (HEAD first, then streamed GET)."""
    if not url:
        return False, 0
    try:
        resp = await client.head(url, follow_redirects=True, timeout=10.0)
        if resp.status_code == 200:
            return True, 200
        if resp.status_code in (403, 405, 406, 400):
            async with client.stream("GET", url, follow_redirects=True, timeout=10.0) as get_resp:
                return (get_resp.status_code == 200), int(get_resp.status_code)
        return False, int(resp.status_code)
    except Exception as exc:
        logger.debug("URL verification failed for %s: %s", url, exc)
        return False, 0


def _format_crossref_citation(work: dict[str, Any], url: str) -> tuple[str, str, str, str, bool]:
    titles = work.get("title") or []
    title = re.sub(r"\s+", " ", _strip_html(titles[0])).strip() if titles else "Untitled"

    authors_list = work.get("author") or []
    if authors_list:
        first = authors_list[0]
        family = first.get("family") or first.get("name") or "Unknown"
        author_str = f"{family} et al." if len(authors_list) > 1 else str(family)
    else:
        author_str = "Crossref Author"

    year = "n.d."
    for date_key in ("published-print", "published-online", "issued", "created"):
        parts = (work.get(date_key) or {}).get("date-parts") or []
        if parts and parts[0]:
            year = str(parts[0][0])
            break

    containers = work.get("container-title") or []
    journal = str(containers[0]) if containers else "Peer-reviewed journal"

    abstract = re.sub(r"\s+", " ", _strip_html(work.get("abstract", ""))).strip()
    has_abstract = len(abstract) >= 80
    snippet = abstract[:650] if has_abstract else f"{title}. Published in {journal} ({year})."

    today = date.today().isoformat()
    citation = f'{author_str} ({year}). "{title}". {journal}. Accessed {today}. {url}'
    return title, citation, snippet, journal, has_abstract


def _is_rejected_crossref_work(work: dict[str, Any], doi: str, title: str) -> bool:
    doi_l = doi.lower()
    title_l = title.lower().strip()
    containers = " ".join(str(c) for c in (work.get("container-title") or [])).lower()
    work_type = str(work.get("type") or "").lower()

    if work_type in _REJECT_WORK_TYPES:
        return True
    if any(sub in doi_l for sub in _REJECT_DOI_SUBSTRINGS):
        return True
    if "oxford english dictionary" in containers:
        return True
    if any(title_l.startswith(pfx) for pfx in _REJECT_TITLE_PREFIXES):
        return True
    if "(public review)" in title_l or "peer review" in title_l:
        return True
    return False


async def _search_crossref(
    client: httpx.AsyncClient,
    query: str,
    phylum: str = "",
) -> dict[str, Any] | None:
    bio_hint = _PHYLUM_BIO_HINTS.get(phylum.upper().strip(), "")
    search_term = f"{query} {bio_hint or 'zoology'}" if len(query.split()) == 1 else query
    params = {
        "query": search_term,
        "rows": "10",
        "mailto": CONTACT_EMAIL,
        "select": "DOI,title,author,container-title,published-print,published-online,issued,abstract,type",
    }
    try:
        resp = await client.get(CROSSREF_URL, params=params, timeout=20.0)
        resp.raise_for_status()
        items = (resp.json().get("message") or {}).get("items") or []
    except Exception as exc:
        logger.warning("Crossref query failed for '%s': %s: %s", query, type(exc).__name__, exc)
        return None

    wrong_terms = _PHYLUM_WRONG_TITLE_TERMS.get(phylum.upper().strip(), set())
    q_tokens = _tokenize(query)
    candidates = []
    for w in items:
        doi = str(w.get("DOI") or "").strip()
        titles = w.get("title") or []
        if not doi or not titles:
            continue
        title_str = re.sub(r"\s+", " ", _strip_html(titles[0])).strip()
        if _is_rejected_crossref_work(w, doi, title_str):
            continue
        title_toks = _tokenize(title_str)
        if wrong_terms & title_toks:
            continue
        overlap = len(q_tokens & title_toks)
        if overlap == 0:
            continue
        has_abs = 1 if len(_strip_html(w.get("abstract", ""))) >= 80 else 0
        # Slight preference against narrow archaeological case reports unless nothing else matches
        is_case = -1 if "a case of " in title_str.lower() or "medieval " in title_str.lower() else 0
        candidates.append((overlap, has_abs, is_case, w, doi))

    candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    for _, _, _, work, doi in candidates[:4]:
        doi_url = f"https://doi.org/{doi}"
        ok, status = await _check_http_200(client, doi_url)
        if ok:
            title, citation, snippet, journal, has_abstract = _format_crossref_citation(work, doi_url)
            return {
                "Article_Source": f"Crossref ({journal})",
                "Article_Title": title,
                "Article_DOI": doi,
                "Article_URL": doi_url,
                "Article_HTTP_Status": status,
                "Article_Citation": citation,
                "Article_Snippet": snippet,
                "_has_abstract": has_abstract,
            }
    return None


async def _fetch_wikipedia_summary(
    client: httpx.AsyncClient,
    title_or_query: str,
) -> dict[str, Any] | None:
    slug = quote(title_or_query.strip().replace(" ", "_"), safe="")
    if not slug:
        return None
    try:
        resp = await client.get(WIKI_SUMMARY_URL.format(title=slug), follow_redirects=True, timeout=15.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("type") == "disambiguation":
            return None
        page_url = ((data.get("content_urls") or {}).get("desktop") or {}).get("page", "")
        extract = str(data.get("extract") or "").strip()
        title = str(data.get("title") or title_or_query).strip()
        if not page_url or not extract:
            return None
        extract_l = extract.lower()
        if any(m in extract_l for m in _NON_BIO_WIKI_MARKERS):
            return None
        if not any(m in extract_l for m in _BIO_WIKI_MARKERS):
            return None
        ok, status = await _check_http_200(client, page_url)
        if not ok:
            return None
        today = date.today().isoformat()
        citation = f'Wikipedia contributors. "{title}". Wikipedia, The Free Encyclopedia. Accessed {today}. {page_url}'
        return {
            "Article_Source": "Wikipedia",
            "Article_Title": title,
            "Article_DOI": "",
            "Article_URL": page_url,
            "Article_HTTP_Status": status,
            "Article_Citation": citation,
            "Article_Snippet": extract[:700],
        }
    except Exception as exc:
        logger.debug("Wikipedia summary failed for '%s': %s", title_or_query, exc)
        return None


async def _search_wikipedia(client: httpx.AsyncClient, query: str) -> dict[str, Any] | None:
    direct = await _fetch_wikipedia_summary(client, query)
    if direct:
        return direct

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": "3",
    }
    try:
        resp = await client.get(WIKI_SEARCH_URL, params=params, timeout=15.0)
        resp.raise_for_status()
        hits = (resp.json().get("query") or {}).get("search") or []
    except Exception as exc:
        logger.warning("Wikipedia search failed for '%s': %s", query, exc)
        return None

    for hit in hits:
        page_title = str(hit.get("title") or "").strip()
        if not page_title:
            continue
        summary = await _fetch_wikipedia_summary(client, page_title)
        if summary:
            return summary
    return None


def _article_queries(item: dict[str, Any], canonical_name: str) -> list[str]:
    clean_name = item["Clean_Item_Name"]
    queries: list[str] = []
    for cand in (canonical_name, clean_name):
        q = re.sub(r"[-_/]+", " ", str(cand or "")).strip()
        q = re.sub(r"\s+", " ", q)
        if q and q.lower() not in {x.lower() for x in queries}:
            queries.append(q)
    name_l = clean_name.lower()
    if "collection of beaks" in name_l:
        queries.append("bird beak")
    elif "fish heart" in name_l:
        queries.append("fish heart")
    elif "human skeleton male" in name_l:
        queries.append("human skeleton")
    elif "pigeon" in name_l and "digestive" in name_l:
        queries.append("bird digestive system")
    elif "sycon" in name_l:
        queries.append("Sycon")
    elif "mitosis" in name_l:
        queries.append("mitosis")
    return queries


def _wiki_context_query(item: dict[str, Any], canonical_name: str) -> str:
    name_l = item["Clean_Item_Name"].lower()
    if "human skeleton" in name_l:
        return "Human skeleton"
    if "collection of beaks" in name_l:
        return "Beak"
    if "pigeon" in name_l and "digestive" in name_l:
        return "Columbidae"
    if "fish heart" in name_l:
        return "Heart"
    bio_hint = _PHYLUM_BIO_HINTS.get(item.get("Clean_Phylum", "").upper().strip(), "")
    base = canonical_name or item["Clean_Item_Name"]
    if bio_hint and len(base.split()) == 1:
        return f"{base} ({bio_hint})"
    return base


async def fetch_trusted_article(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    canonical_name: str,
) -> dict[str, Any]:
    """Retrieve a live HTTP-200 verified article from Crossref (primary) or Wikipedia (fallback).

    When a Crossref hit lacks an abstract, also fetch a Wikipedia summary strictly as extra
    grounding context so the local LLM writes accurate zoological descriptions.
    """
    queries = _article_queries(item, canonical_name)
    phylum = item.get("Clean_Phylum", "")

    # 1. Primary: Crossref DOI with strict HTTP 200 verification
    for q in queries[:2]:
        crossref = await _search_crossref(client, q, phylum=phylum)
        if crossref:
            has_abs = crossref.pop("_has_abstract", False)
            if not has_abs:
                ctx_q = _wiki_context_query(item, canonical_name)
                wiki_ctx = await _search_wikipedia(client, ctx_q)
                if not wiki_ctx:
                    wiki_ctx = await _search_wikipedia(client, q)
                if wiki_ctx and wiki_ctx.get("Article_Snippet"):
                    crossref["Article_Snippet"] = (
                        f"{crossref['Article_Snippet']} Reference context: {wiki_ctx['Article_Snippet']}"
                    )[:900]
            return crossref

    # 2. Fallback: Wikipedia REST Summary API (also strictly HTTP 200 verified)
    for q in queries:
        wiki = await _search_wikipedia(client, q)
        if wiki:
            return wiki

    return {
        "Article_Source": "",
        "Article_Title": "",
        "Article_DOI": "",
        "Article_URL": "",
        "Article_HTTP_Status": 0,
        "Article_Citation": "",
        "Article_Snippet": "",
    }
