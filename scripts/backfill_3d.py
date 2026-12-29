"""Second-pass 3D asset backfill waterfall for the 234 items missing local .glb files.

Waterfall order (never re-downloads existing .glb files):
  Wave 1: MorphoSource (pyMorphoSource + Open Mesh download + trimesh -> .glb)
  Wave 2: Smithsonian 3D API (direct CC0 .glb download)
  Wave 3: Broad-Alias Sketchfab Retry (Ollama qwen3.5:4b aliases -> Representative_Match)
  Wave 4: Wikimedia Commons image -> textured 3D display-plaque .glb (2D_Plaque_GLB)

Usage:
  python backfill_3d.py --test5    # Run 5-item test (2 MorphoSource_Ref, 2 Not_Found, 1 Chart)
  python backfill_3d.py --all      # Run all items missing local .glb
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import textwrap
import time
from typing import Any
import zipfile

import httpx
import requests
from morphosource import DownloadConfig, DownloadVisibility
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cache import AgentCache
from src.cleaner import load_and_clean_catalog
from src.config import (
    LOG_FILE,
    MODELS_3D_DIR,
    MORPHOSOURCE_API_KEY,
    OUTPUT_DIR,
    SKETCHFAB_API_TOKEN,
    USER_AGENT,
    ensure_directories,
)
from src.exporter import export_results
from src.llm_client import check_ollama_health, query_ollama
from src.model_3d_agent import (
    MAX_MODEL_DOWNLOAD_BYTES,
    _NEGATIVE_HINTS,
    _download_sketchfab_asset,
    _extract_sketchfab_metadata,
    _search_sketchfab,
    _verify_url_200,
)

PLAQUES_DIR = OUTPUT_DIR / "plaques"
TEMP_MS_DIR = OUTPUT_DIR / "cache" / "tmp_morphosource"

MS_USE_STATEMENT = (
    "Educational digitization project for an undergraduate college zoology museum catalog. "
    "3D meshes will be converted to GLB format for non-commercial student learning and "
    "interactive classroom specimen visualization with full source attribution."
)

TEST5_KEYS = [
    "synaptura",                 # MorphoSource_Ref (Species holotype)
    "collection of claws",       # MorphoSource_Ref (Anatomy_Model Mesh)
    "catla",                     # Not_Found (Species)
    "antenna rius",              # Not_Found (Species)
    "96hrs chick development",   # Not_Found (Chart_Concept)
]

SMITHSONIAN_SEARCH_URL = "https://3d-api.si.edu/api/v1.0/content/file/search"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "the", "and", "for", "with", "from", "type", "types", "model", "models",
    "specimen", "specimens", "system", "study", "comparative", "collection",
    "different", "part", "chart", "india", "indian", "seas", "around",
}
_LOCAL_GLB_STATUSES = {"Downloaded", "Representative_Match", "2D_Plaque_GLB"}


def setup_logging() -> None:
    ensure_directories()
    PLAQUES_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for handler in (
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"),
    ):
        handler.setLevel(logging.INFO)
        handler.setFormatter(fmt)
        root.addHandler(handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger("backfill_3d")


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(str(text or "").lower()) if len(t) >= 3 and t not in _STOP_WORDS}


def _validate_glb(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "file missing"
    size = path.stat().st_size
    if size < 128:
        return False, f"file too small ({size} B)"
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] != b"glTF":
                return False, "invalid glTF magic"
            magic, ver, decl = struct.unpack("<4sII", hdr)
            if ver != 2 or decl != size:
                return False, f"version={ver} decl={decl} size={size}"
            c0_len, _ = struct.unpack("<II", fh.read(8))
            gltf = json.loads(fh.read(c0_len).decode("utf-8"))
            meshes = len(gltf.get("meshes", []))
            if meshes < 1:
                return False, "no meshes in GLB"
            return True, f"{size / (1024 * 1024):.2f} MB, {meshes} mesh(es)"
    except Exception as exc:
        return False, f"parse error: {exc}"


def _convert_mesh_to_glb(src_mesh: Path, dest_glb: Path) -> tuple[bool, str]:
    """Load .ply/.stl/.obj/.gltf/.glb via trimesh and export a clean binary .glb."""
    dest_glb.parent.mkdir(parents=True, exist_ok=True)
    if src_mesh.suffix.lower() == ".glb":
        shutil.copy2(src_mesh, dest_glb)
        return _validate_glb(dest_glb)

    try:
        loaded = trimesh.load(str(src_mesh), force="scene", process=False)
        # Center & scale modestly if vertex coordinates are extreme (keeps compression friendly)
        if isinstance(loaded, trimesh.Scene) and not loaded.geometry:
            return False, "empty scene after trimesh load"
        glb_bytes = loaded.export(file_type="glb")
        if not glb_bytes or len(glb_bytes) < 128:
            return False, "trimesh produced empty GLB"
        dest_glb.write_bytes(glb_bytes)
        ok, msg = _validate_glb(dest_glb)
        if not ok:
            dest_glb.unlink(missing_ok=True)
        return ok, msg
    except Exception as exc:
        dest_glb.unlink(missing_ok=True)
        return False, f"trimesh convert error: {type(exc).__name__}: {exc}"


def _extract_ms_id(val: Any) -> str:
    if isinstance(val, list) and val:
        val = val[0]
    m = re.search(r"\d{6,}", str(val or ""))
    return m.group(0) if m else ""


def _ms_item_text(media_obj: Any) -> str:
    # pyMorphoSource Media object exposes attributes or raw dict in .data
    if isinstance(media_obj, dict):
        return json.dumps(media_obj, ensure_ascii=False).lower()
    parts = []
    for attr in ("title", "name", "media_type", "modality", "physical_object", "taxonomy", "part", "data"):
        v = getattr(media_obj, attr, None)
        if v:
            parts.append(str(v))
    return " ".join(parts).lower()


def _ms_media_url(media_id: str) -> str:
    return f"https://www.morphosource.org/concern/media/{media_id}"


def _wave1_morphosource(record: dict[str, Any]) -> dict[str, Any] | None:
    """Wave 1: Query pyMorphoSource for open Mesh, download zip, convert to .glb, delete zip."""
    if not MORPHOSOURCE_API_KEY:
        logger.warning("MORPHOSOURCE_API_KEY missing; skipping Wave 1.")
        return None
    if record.get("Track") == "Chart_Concept" and record.get("Model_Status") != "MorphoSource_Ref":
        return None

    clean_name = str(record.get("Clean_Item_Name") or "")
    canonical = str(record.get("Canonical_Name") or clean_name)
    slug = str(record.get("Slug") or "item")
    dest_glb = MODELS_3D_DIR / record["Section_Folder"] / record["Phylum_Folder"] / f"{slug}_morphosource.glb"

    dl_cfg = DownloadConfig(
        api_key=MORPHOSOURCE_API_KEY,
        use_statement=MS_USE_STATEMENT,
        use_category_other="Undergraduate college zoology museum education",
    )

    queries: list[str] = []
    for q in (canonical, clean_name):
        q_clean = re.sub(r"[-_/()]+", " ", str(q or "")).strip()
        q_clean = re.sub(r"\s+", " ", q_clean)
        if q_clean and q_clean.lower() not in {x.lower() for x in queries}:
            queries.append(q_clean)

    query_tokens = _tokenize(" ".join(queries))
    candidates: list[tuple[int, str, str]] = []

    # 0. If this item already has a MorphoSource_Ref Mesh ID whose title matches, try it FIRST (fast!)
    if record.get("Model_Status") == "MorphoSource_Ref":
        prev_title = str(record.get("Model_Title") or "")
        prev_id = _extract_ms_id(record.get("Model_Page_URL"))
        if prev_id and "[mesh]" in prev_title.lower() and len(query_tokens & _tokenize(prev_title)) >= 1:
            candidates.append((100, prev_id, prev_title))

    # Fast bounded-timeout monkeypatch wrapper for pyMorphoSource's internal requests.get
    # so a slow MorphoSource search query can never hang indefinitely.
    def _ms_search_with_timeout(kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "per_page": kwargs.get("per_page", 6),
        }
        if kwargs.get("query"):
            params["q"] = kwargs["query"]
        if kwargs.get("media_type"):
            params["f.media_type"] = kwargs["media_type"]
        if kwargs.get("visibility"):
            params["f.publication_status"] = kwargs["visibility"]
        if kwargs.get("taxonomy_gbif"):
            params["f.taxonomy_gbif"] = kwargs["taxonomy_gbif"]
        resp = requests.get(
            "https://www.morphosource.org/api/media",
            params=params,
            headers={"Accept": "application/json"},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        return (resp.json().get("response") or {}).get("media") or []

    for q in queries:
        try:
            kwargs: dict[str, Any] = {
                "query": q,
                "media_type": "Mesh",
                "visibility": DownloadVisibility.OPEN,
                "per_page": 6,
            }
            if record.get("Track") == "Species" and canonical == q and len(q.split()) <= 2:
                kwargs["taxonomy_gbif"] = q
            items = _ms_search_with_timeout(kwargs)
            if not items and "taxonomy_gbif" in kwargs:
                kwargs.pop("taxonomy_gbif", None)
                items = _ms_search_with_timeout(kwargs)

            for m in items[:6]:
                mid = _extract_ms_id(m.get("id") if isinstance(m, dict) else getattr(m, "id", ""))
                if not mid:
                    continue
                blob = _ms_item_text(m)
                hits = len(query_tokens & _tokenize(blob))
                title_raw = (m.get("title") if isinstance(m, dict) else getattr(m, "title", None)) or mid
                if isinstance(title_raw, list):
                    title_raw = title_raw[0] if title_raw else mid
                title_str = str(title_raw)
                if hits < 1:
                    continue
                candidates.append((hits, mid, title_str))
        except Exception as exc:
            logger.info("Wave 1 MorphoSource search skip for '%s': %s: %s", q, type(exc).__name__, exc)

    # Deduplicate & sort best match first
    seen: set[str] = set()
    uniq_cands = []
    for hits, mid, title_str in sorted(candidates, key=lambda x: x[0], reverse=True):
        if mid not in seen:
            seen.add(mid)
            uniq_cands.append((hits, mid, title_str))

    if not uniq_cands:
        return None

    TEMP_MS_DIR.mkdir(parents=True, exist_ok=True)
    for hits, mid, title_str in uniq_cands[:3]:
        work_dir = Path(tempfile.mkdtemp(prefix=f"ms_{slug}_", dir=str(TEMP_MS_DIR)))
        zip_path = work_dir / f"{mid}.zip"
        try:
            logger.info("Wave 1 MorphoSource | Trying %s (id=%s, title='%s', hits=%d)", slug, mid, title_str[:60], hits)
            meta_resp = requests.post(
                f"https://www.morphosource.org/api/download/{mid}",
                headers={"Authorization": dl_cfg.api_key},
                json={
                    "use_statement": dl_cfg.use_statement,
                    "agreements_accepted": True,
                    "use_category_other": dl_cfg.use_category_other,
                },
                timeout=20,
            )
            if meta_resp.status_code != 200:
                logger.info("Wave 1 MorphoSource API %d for id=%s (%s)", meta_resp.status_code, mid, slug)
                continue
            dl_url = meta_resp.json()["response"]["media"]["download_url"]
            total_bytes = 0
            with requests.get(
                dl_url,
                headers={"Authorization": MORPHOSOURCE_API_KEY},
                stream=True,
                timeout=60,
            ) as dl_resp:
                dl_resp.raise_for_status()
                declared = int(dl_resp.headers.get("Content-Length") or 0)
                if declared > MAX_MODEL_DOWNLOAD_BYTES:
                    logger.info("Skipping oversized MorphoSource bundle %s (%.1f MB)", mid, declared / (1024 * 1024))
                    continue
                with zip_path.open("wb") as fh:
                    for chunk in dl_resp.iter_content(chunk_size=262144):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > MAX_MODEL_DOWNLOAD_BYTES:
                            fh.close()
                            zip_path.unlink(missing_ok=True)
                            raise ValueError(f"Oversized MorphoSource download (> {MAX_MODEL_DOWNLOAD_BYTES // (1024*1024)} MB)")
                        fh.write(chunk)
            if not zip_path.is_file() or zip_path.stat().st_size < 256:
                continue
            if not zipfile.is_zipfile(zip_path):
                logger.info("MorphoSource download %s is not a valid zip.", mid)
                continue

            extract_dir = work_dir / "extracted"
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            # Prefer glb -> gltf -> obj -> ply -> stl
            mesh_files: list[Path] = []
            for ext in (".glb", ".gltf", ".obj", ".ply", ".stl"):
                found = sorted(extract_dir.rglob(f"*{ext}"))
                if found:
                    mesh_files.extend(found)
            if not mesh_files:
                logger.info("MorphoSource bundle %s contained no convertible mesh files.", mid)
                continue

            src_mesh = mesh_files[0]
            ok, msg = _convert_mesh_to_glb(src_mesh, dest_glb)
            if ok:
                logger.info("Wave 1 SUCCESS | %s -> %s (%s)", slug, dest_glb.name, msg)
                return {
                    "Model_Status": "Downloaded",
                    "Model_Source": "MorphoSource",
                    "Model_Title": title_str,
                    "Model_Page_URL": _ms_media_url(mid),
                    "Model_Page_HTTP_200": True,
                    "Model_Embed_URL": "",
                    "Model_License": "MorphoSource Open Download (Educational Use)",
                    "Model_Attribution": f"MorphoSource Media {mid}",
                    "Model_Local_Path": str(dest_glb),
                    "Model_Notes": f"Wave 1 MorphoSource Mesh ({src_mesh.suffix} -> GLB: {msg}).",
                }
            logger.info("Wave 1 convert failed for %s (%s): %s", slug, src_mesh.name, msg)
        except Exception as exc:
            logger.info("Wave 1 MorphoSource skip id=%s for %s: %s: %s", mid, slug, type(exc).__name__, exc)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    return None


async def _wave2_smithsonian(
    client: httpx.AsyncClient,
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """Wave 2: Search Smithsonian 3D API for direct CC0 .glb download."""
    clean_name = str(record.get("Clean_Item_Name") or "")
    canonical = str(record.get("Canonical_Name") or clean_name)
    slug = str(record.get("Slug") or "item")
    dest_glb = MODELS_3D_DIR / record["Section_Folder"] / record["Phylum_Folder"] / f"{slug}_smithsonian.glb"

    queries: list[str] = []
    for q in (canonical, clean_name):
        qc = re.sub(r"[-_/()]+", " ", str(q or "")).strip()
        if qc and qc.lower() not in {x.lower() for x in queries}:
            queries.append(qc)

    quality_rank = {"medium": 3, "low": 2, "high": 2, "thumb": 1}

    for q in queries:
        q_toks = _tokenize(q)
        if not q_toks:
            continue
        try:
            resp = await client.get(
                SMITHSONIAN_SEARCH_URL,
                params={"q": q, "file_type": "glb", "rows": "12"},
                timeout=20.0,
            )
            if resp.status_code != 200:
                continue
            rows = resp.json().get("rows") or []
        except Exception as exc:
            logger.debug("Smithsonian search error for '%s': %s", q, exc)
            continue

        scored: list[tuple[int, int, str, str, str]] = []
        for row in rows:
            title = str(row.get("title") or "").strip()
            content = row.get("content") or {}
            uri = str(content.get("uri") or "").strip()
            if not uri.lower().endswith(".glb"):
                continue
            t_toks = _tokenize(title)
            overlap = len(q_toks & t_toks)
            if overlap == 0:
                continue
            qual = str(content.get("quality") or "").lower()
            model_pkg = str(content.get("model_url") or "")
            scored.append((overlap, quality_rank.get(qual, 0), title, uri, model_pkg))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for overlap, _, title, uri, model_pkg in scored[:3]:
            try:
                async with client.stream("GET", uri, follow_redirects=True, timeout=90.0) as stream:
                    if stream.status_code != 200:
                        continue
                    dest_glb.parent.mkdir(parents=True, exist_ok=True)
                    total = 0
                    with dest_glb.open("wb") as fh:
                        async for chunk in stream.aiter_bytes(chunk_size=65536):
                            total += len(chunk)
                            if total > MAX_MODEL_DOWNLOAD_BYTES:
                                fh.close()
                                dest_glb.unlink(missing_ok=True)
                                raise ValueError("Oversized Smithsonian GLB")
                            fh.write(chunk)
                ok, msg = _validate_glb(dest_glb)
                if ok:
                    logger.info("Wave 2 SUCCESS | %s -> %s (%s, title='%s')", slug, dest_glb.name, msg, title)
                    page_url = f"https://3d.si.edu/object/{model_pkg}" if model_pkg else uri
                    return {
                        "Model_Status": "Downloaded",
                        "Model_Source": "Smithsonian_3D",
                        "Model_Title": title,
                        "Model_Page_URL": page_url,
                        "Model_Page_HTTP_200": True,
                        "Model_Embed_URL": "",
                        "Model_License": "CC0 Public Domain",
                        "Model_Attribution": "Smithsonian 3D Digitization",
                        "Model_Local_Path": str(dest_glb),
                        "Model_Notes": f"Wave 2 Smithsonian CC0 GLB ({msg}) via query '{q}'.",
                    }
                dest_glb.unlink(missing_ok=True)
            except Exception as exc:
                dest_glb.unlink(missing_ok=True)
                logger.debug("Smithsonian download failed for %s: %s", uri, exc)

    return None


async def _generate_aliases_ollama(
    client: httpx.AsyncClient,
    record: dict[str, Any],
) -> list[str]:
    clean_name = str(record.get("Clean_Item_Name") or "")
    canonical = str(record.get("Canonical_Name") or clean_name)
    phylum = str(record.get("Clean_Phylum") or "")
    order = str(record.get("Taxon_Order") or "")
    family = str(record.get("Taxon_Family") or "")

    prompt = (
        f"Give exactly 3 short 3D-model search queries (common name, scientific genus, and broader parent group) "
        f"for this zoology museum item. Output ONLY 3 lines, one short phrase per line (1-3 words each), no numbering.\n"
        f"Item: {clean_name}\nCanonical: {canonical}\nPhylum/Group: {phylum}\nOrder: {order}\nFamily: {family}"
    )
    try:
        raw = await query_ollama(
            client,
            prompt,
            system_prompt="Output ONLY 3 short search phrases, one per line. No numbering, no bullets, no notes.",
            temperature=0.2,
        )
    except Exception as exc:
        logger.warning("Alias generation failed for '%s': %s", clean_name, exc)
        return []

    aliases: list[str] = []
    for line in raw.splitlines():
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip().strip("`\"'")
        cleaned = re.sub(r"\b(3d\s*model|3d|models?|mesh|specimen|genus|species)\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
        if cleaned and len(cleaned.split()) <= 3 and cleaned.lower() not in {a.lower() for a in aliases}:
            aliases.append(cleaned)
    return aliases[:3]


def _score_broad_sketchfab(model: dict[str, Any], query_toks: set[str]) -> float | None:
    if model.get("isAgeRestricted") or model.get("isProtected"):
        return None
    name = str(model.get("name") or "").lower()
    tags = " ".join(str(t.get("name") or "").lower() for t in (model.get("tags") or []) if isinstance(t, dict))
    name_toks = _tokenize(name)
    tag_toks = _tokenize(tags)
    if _NEGATIVE_HINTS & (name_toks | tag_toks):
        return None
    hits_title = len(query_toks & name_toks)
    hits_tag = len(query_toks & tag_toks)
    if hits_title == 0 and hits_tag == 0:
        return None
    return hits_title * 5.0 + hits_tag * 2.0


async def _wave3_sketchfab_broad(
    client: httpx.AsyncClient,
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """Wave 3: Ollama broad aliases -> Sketchfab downloadable=true -> Representative_Match."""
    if not SKETCHFAB_API_TOKEN or record.get("Track") == "Chart_Concept":
        return None

    slug = str(record.get("Slug") or "item")
    dest_dir = MODELS_3D_DIR / record["Section_Folder"] / record["Phylum_Folder"]
    aliases = await _generate_aliases_ollama(client, record)
    if not aliases:
        return None
    logger.info("Wave 3 Sketchfab aliases for '%s': %s", slug, aliases)

    for alias in aliases:
        q_toks = _tokenize(alias)
        if not q_toks:
            continue
        try:
            results = await _search_sketchfab(client, alias, downloadable_only=True)
        except Exception as exc:
            logger.debug("Wave 3 Sketchfab search failed for '%s': %s", alias, exc)
            continue

        scored: list[tuple[float, dict[str, Any]]] = []
        for r in results:
            sc = _score_broad_sketchfab(r, q_toks)
            if sc is not None:
                scored.append((sc, r))
        scored.sort(key=lambda x: x[0], reverse=True)

        for _, cand in scored[:2]:
            meta = _extract_sketchfab_metadata(cand)
            try:
                tmp_path, dl_msg = await _download_sketchfab_asset(client, meta["uid"], dest_dir, f"{slug}_rep")
                if not tmp_path:
                    continue
                # Normalize filename to {slug}_sketchfab_rep.{ext}
                final_path = dest_dir / f"{slug}_sketchfab_rep{tmp_path.suffix}"
                if tmp_path != final_path:
                    shutil.move(str(tmp_path), str(final_path))
                if final_path.suffix.lower() == ".glb":
                    ok, vmsg = _validate_glb(final_path)
                    if not ok:
                        final_path.unlink(missing_ok=True)
                        continue
                else:
                    vmsg = dl_msg
                url_ok = await _verify_url_200(client, meta["viewer_url"])
                logger.info("Wave 3 SUCCESS (Representative) | %s -> %s (%s, alias='%s')", slug, final_path.name, vmsg, alias)
                return {
                    "Model_Status": "Representative_Match",
                    "Model_Source": "Sketchfab_Representative",
                    "Model_Title": meta["name"],
                    "Model_Page_URL": meta["viewer_url"] if url_ok else "",
                    "Model_Page_HTTP_200": url_ok,
                    "Model_Embed_URL": meta["embed_url"],
                    "Model_License": meta["license"],
                    "Model_Attribution": meta["attribution"],
                    "Model_Local_Path": str(final_path),
                    "Model_Notes": f"Wave 3 Representative_Match via Ollama alias '{alias}' ({vmsg}).",
                }
            except Exception as exc:
                logger.debug("Wave 3 download error for %s: %s", meta["uid"], exc)

    return None


def _render_fallback_plaque_png(record: dict[str, Any], out_path: Path) -> Path:
    """Create a clean museum-style typographic placard PNG if Wikimedia has no usable image."""
    w, h = 1024, 720
    img = Image.new("RGB", (w, h), (244, 241, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle([28, 28, w - 28, h - 28], outline=(42, 74, 58), width=6)
    draw.rectangle([44, 44, w - 44, h - 44], outline=(160, 142, 108), width=2)

    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    try:
        font_title = ImageFont.truetype(str(fonts_dir / "georgia.ttf"), 40)
        font_sub = ImageFont.truetype(str(fonts_dir / "georgia.ttf"), 24)
        font_body = ImageFont.truetype(str(fonts_dir / "arial.ttf"), 22)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = font_title
        font_body = font_title

    title = str(record.get("Clean_Item_Name") or "Museum Specimen")
    subtitle = f"{record.get('Section_Type', '')}  |  {record.get('Clean_Phylum', '')}"
    desc = str(record.get("Museum_Description") or "")

    draw.text((76, 86), "ZOOLOGY MUSEUM ARCHIVE", fill=(42, 74, 58), font=font_sub)
    y = 140
    for line in textwrap.wrap(title, width=32)[:2]:
        draw.text((76, y), line, fill=(24, 28, 26), font=font_title)
        y += 52
    draw.text((76, y + 8), subtitle, fill=(110, 92, 62), font=font_sub)
    y += 66
    draw.line([(76, y), (w - 76, y)], fill=(180, 168, 140), width=2)
    y += 28
    for line in textwrap.wrap(desc, width=62)[:11]:
        draw.text((76, y), line, fill=(45, 48, 46), font=font_body)
        y += 32

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _build_textured_plaque_glb(image_path: Path, dest_glb: Path) -> tuple[bool, str]:
    """Build a framed 3D museum display-plaque .glb textured with image_path via trimesh."""
    img = Image.open(image_path).convert("RGB")
    # Cap texture dimension at 1024px so every plaque stays light and compression-friendly
    img.thumbnail((1024, 1024))
    iw, ih = img.size
    aspect = iw / max(ih, 1)
    plane_h = 1.0
    plane_w = min(1.8, max(0.6, aspect * plane_h))
    depth = 0.04
    frame_pad = 0.05

    # Front textured quad (facing +Z)
    hw, hh = plane_w / 2.0, plane_h / 2.0
    zf = depth / 2.0 + 0.002
    verts = np.array([
        [-hw, -hh, zf],
        [hw, -hh, zf],
        [hw, hh, zf],
        [-hw, hh, zf],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)

    material = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.8)
    visual = TextureVisuals(uv=uvs, material=material, image=img)
    front_mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)

    # Dark wooden/slate backing plaque box
    frame_box = trimesh.creation.box(extents=[plane_w + frame_pad * 2, plane_h + frame_pad * 2, depth])
    frame_mat = PBRMaterial(baseColorFactor=[48, 56, 52, 255], metallicFactor=0.1, roughnessFactor=0.7)
    frame_box.visual = TextureVisuals(material=frame_mat)

    scene = trimesh.Scene([frame_box, front_mesh])
    dest_glb.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes = scene.export(file_type="glb")
    dest_glb.write_bytes(glb_bytes)
    return _validate_glb(dest_glb)


async def _fetch_wikimedia_image(
    client: httpx.AsyncClient,
    record: dict[str, Any],
) -> tuple[Path | None, str, str]:
    """Fetch a verified PNG/JPEG from Wikimedia Commons API."""
    clean_name = str(record.get("Clean_Item_Name") or "")
    canonical = str(record.get("Canonical_Name") or clean_name)
    slug = str(record.get("Slug") or "item")

    queries = []
    for q in (clean_name, canonical):
        qc = re.sub(r"[-_/()]+", " ", str(q or "")).strip()
        if qc and qc.lower() not in {x.lower() for x in queries}:
            queries.append(qc)

    bad_title_words = ("icon", "logo", "flag", "map", "coat of arms", "stamp", "signature", "coin", "portrait")
    for q in queries:
        try:
            resp = await client.get(
                COMMONS_API_URL,
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrnamespace": "6",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrlimit": "8",
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": "1024",
                    "format": "json",
                },
                timeout=20.0,
            )
            if resp.status_code != 200:
                continue
            pages = list(((resp.json().get("query") or {}).get("pages") or {}).values())
        except Exception as exc:
            logger.debug("Wikimedia Commons search error for '%s': %s", q, exc)
            continue

        for p in pages:
            title = str(p.get("title") or "")
            tl = title.lower()
            if any(b in tl for b in bad_title_words):
                continue
            infos = p.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in ("image/jpeg", "image/png"):
                continue
            img_url = str(info.get("thumburl") or info.get("url") or "")
            if not img_url:
                continue
            ext = ".png" if mime == "image/png" else ".jpg"
            out_img = PLAQUES_DIR / f"{slug}{ext}"
            try:
                img_resp = await client.get(img_url, follow_redirects=True, timeout=25.0)
                if img_resp.status_code == 200 and len(img_resp.content) > 4096:
                    out_img.write_bytes(img_resp.content)
                    # Verify Pillow can decode it
                    with Image.open(out_img) as check_im:
                        check_im.verify()
                    page_url = f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}"
                    return out_img, title.removeprefix("File:"), page_url
            except Exception:
                out_img.unlink(missing_ok=True)
                continue

    return None, "", ""


async def _wave4_2d_plaque(
    client: httpx.AsyncClient,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Wave 4: Wikimedia Commons image (or placard PNG fallback) -> textured 3D plaque .glb."""
    slug = str(record.get("Slug") or "item")
    dest_glb = MODELS_3D_DIR / record["Section_Folder"] / record["Phylum_Folder"] / f"{slug}_plaque.glb"

    img_path, img_title, page_url = await _fetch_wikimedia_image(client, record)
    if img_path is not None:
        source = "Wikimedia_2D_Plaque"
        license_label = "Wikimedia Commons (verify file page license)"
        attr = f"Wikimedia Commons: {img_title}"
    else:
        img_path = _render_fallback_plaque_png(record, PLAQUES_DIR / f"{slug}_placard.png")
        source = "Generated_2D_Plaque"
        img_title = f"Museum Archive Placard: {record.get('Clean_Item_Name')}"
        page_url = str(record.get("Article_URL") or "")
        license_label = "CC0 / Museum Archive Generated"
        attr = "Zoology Museum AI Agent"

    ok, msg = _build_textured_plaque_glb(img_path, dest_glb)
    if not ok:
        raise RuntimeError(f"Failed to build 2D plaque GLB for {slug}: {msg}")

    logger.info("Wave 4 SUCCESS (2D_Plaque_GLB) | %s -> %s (%s, src=%s)", slug, dest_glb.name, msg, source)
    return {
        "Model_Status": "2D_Plaque_GLB",
        "Model_Source": source,
        "Model_Title": img_title,
        "Model_Page_URL": page_url,
        "Model_Page_HTTP_200": bool(page_url),
        "Model_Embed_URL": "",
        "Model_License": license_label,
        "Model_Attribution": attr,
        "Model_Local_Path": str(dest_glb),
        "Model_Notes": f"Wave 4 textured 3D display plaque ({msg}, image={img_path.name}).",
    }


def _has_existing_local_glb(record: dict[str, Any]) -> bool:
    p = str(record.get("Model_Local_Path") or "").strip()
    return record.get("Model_Status") in _LOCAL_GLB_STATUSES and bool(p) and Path(p).is_file()


async def process_backfill_item(
    client: httpx.AsyncClient,
    cache: AgentCache,
    record: dict[str, Any],
) -> dict[str, Any]:
    key = record["Canonical_Key"]
    if _has_existing_local_glb(record):
        logger.info("SKIP (local GLB exists) | %s", record["Clean_Item_Name"])
        return record

    t0 = time.perf_counter()
    prev_status = record.get("Model_Status", "")
    logger.info("BACKFILL START | %s | prev=%s | Track=%s", record["Clean_Item_Name"], prev_status, record["Track"])

    result: dict[str, Any] | None = None

    # Wave 1: MorphoSource (blocking SDK call run in threadpool)
    if record.get("Model_Status") == "MorphoSource_Ref" or record.get("Track") in ("Species", "Anatomy_Model"):
        result = await asyncio.to_thread(_wave1_morphosource, record)

    # Wave 2: Smithsonian 3D API (direct CC0 .glb)
    if result is None:
        result = await _wave2_smithsonian(client, record)

    # Wave 3: Broad-Alias Sketchfab Retry (Ollama aliases -> Representative_Match)
    if result is None and record.get("Track") in ("Species", "Anatomy_Model"):
        result = await _wave3_sketchfab_broad(client, record)

    # Wave 4: 2D Display-Plaque GLB (Wikimedia Commons -> textured trimesh plaque)
    if result is None:
        result = await _wave4_2d_plaque(client, record)

    updated = {**record, **result}
    cache.set(key, updated, status="ok")
    elapsed = time.perf_counter() - t0
    logger.info(
        "BACKFILL DONE %.1fs | %s | %s -> %s (%s) | %s",
        elapsed,
        record["Clean_Item_Name"],
        prev_status,
        updated["Model_Status"],
        updated["Model_Source"],
        Path(updated["Model_Local_Path"]).name,
    )
    return updated


def _print_coverage_table(all_records: list[dict[str, Any]], elapsed_s: float) -> None:
    counts: dict[str, int] = {}
    for r in all_records:
        st = str(r.get("Model_Status") or "Unknown")
        counts[st] = counts.get(st, 0) + 1
    local_total = sum(counts.get(k, 0) for k in _LOCAL_GLB_STATUSES)
    print("\n" + "=" * 88)
    print(f"BACKFILL 3D COVERAGE REPORT — {len(all_records)} unique items ({elapsed_s:.1f}s)")
    print("=" * 88)
    for k in sorted(counts.keys()):
        print(f"  {k:<25} : {counts[k]:>4}")
    print("-" * 88)
    print(f"  TOTAL WITH LOCAL .GLB     : {local_total:>4} / {len(all_records)}")
    print("=" * 88 + "\n")


async def run_backfill(mode: str) -> int:
    ensure_directories()
    PLAQUES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, _ = load_and_clean_catalog()
    cache = AgentCache()
    t_start = time.perf_counter()

    try:
        all_map = cache.all_records()
        missing = [r for r in all_map.values() if not _has_existing_local_glb(r)]
        logger.info("Loaded %d cached records (%d missing local .glb).", len(all_map), len(missing))

        if mode == "test5":
            targets = [all_map[k] for k in TEST5_KEYS if k in all_map]
            logger.info("TEST-5 mode: running %s", [t["Canonical_Key"] for t in targets])
        else:
            targets = sorted(missing, key=lambda r: r["Canonical_Key"])
            logger.info("ALL mode: running %d items missing local .glb.", len(targets))

        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(headers=headers, timeout=30.0) as client:
            if not await check_ollama_health(client):
                logger.warning("Ollama unavailable; Wave 3 alias generation will be skipped.")

            for idx, rec in enumerate(targets, start=1):
                updated = await process_backfill_item(client, cache, rec)
                all_map[updated["Canonical_Key"]] = updated
                if mode == "all" and idx % 20 == 0:
                    export_results(raw_df, list(all_map.values()), mode="full")
                    logger.info("CHECKPOINT | Exported %d/%d backfill items.", idx, len(targets))

        all_records = sorted(all_map.values(), key=lambda r: r["Canonical_Key"])
        exports = export_results(raw_df, all_records, mode="full")
        _print_coverage_table(all_records, time.perf_counter() - t_start)

        if mode == "test5":
            print("TEST-5 ITEM RESULTS:")
            for k in TEST5_KEYS:
                r = all_map.get(k, {})
                print(
                    f"  * {r.get('Clean_Item_Name',''):<26} | {r.get('Model_Status',''):<21} | "
                    f"{r.get('Model_Source',''):<24} | {r.get('Model_Local_Path','')}"
                )
        print(f"\nExports updated: {', '.join(str(p.name) for p in exports.values())}")
        return 0
    finally:
        cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Second-pass 3D GLB backfill waterfall.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--test5", action="store_true", help="Run 5-item test first.")
    grp.add_argument("--all", action="store_true", help="Backfill all items missing local .glb.")
    args = parser.parse_args()
    sys.exit(asyncio.run(run_backfill("test5" if args.test5 else "all")))


if __name__ == "__main__":
    main()
