"""Phase 2 pytest suite: Excel ingestion, identity resolution, GBIF handling, and storage."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3

import httpx
import openpyxl
import pytest
from pydantic import ValidationError

from src.curation.excel_ingest import (
    DEFAULT_REFERENCE_XLSX,
    ExcelValidationError,
    ingest_reference_excel,
)
from src.curation.identity import GBIFStats, decompose_item_name, resolve_excel_row
from src.curation.models import ExcelReferenceRow, NormalizedSpecimenRecord
from src.curation.store import CurationStore


def _make_workbook(path: Path, rows: list[list[object]], sheet_name: str = "Scrape Reference") -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    for r in rows:
        ws.append(r)
    wb.save(path)
    wb.close()
    return path


def _mock_gbif_transport(mode: str = "normal") -> httpx.MockTransport:
    """Deterministic mock GBIF API transport for unit tests."""
    taxa = {
        "aurelia": {"usageKey": 7626211, "canonicalName": "Aurelia", "rank": "GENUS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Cnidaria", "class": "Scyphozoa", "order": "Semaeostomeae", "family": "Ulmaridae", "genus": "Aurelia"},
        "physalia": {"usageKey": 2264733, "canonicalName": "Physalia", "rank": "GENUS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Cnidaria", "class": "Hydrozoa", "order": "Siphonophorae", "family": "Physaliidae", "genus": "Physalia"},
        "channa": {"usageKey": 2387196, "canonicalName": "Channa", "rank": "GENUS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Actinopterygii", "order": "Anabantiformes", "family": "Channidae", "genus": "Channa"},
        "ophiocephalus": {"usageKey": 2391571, "acceptedUsageKey": 2387196, "canonicalName": "Ophiocephalus", "rank": "GENUS", "status": "SYNONYM", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Actinopterygii", "order": "Anabantiformes", "family": "Channidae", "genus": "Ophiocephalus"},
        "porifera": {"usageKey": 105, "canonicalName": "Porifera", "rank": "PHYLUM", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Porifera"},
        "decapoda": {"usageKey": 637, "canonicalName": "Decapoda", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Arthropoda", "class": "Malacostraca", "order": "Decapoda"},
        "chiroptera": {"usageKey": 734, "canonicalName": "Chiroptera", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Chiroptera"},
        "archaeopteryx": {"usageKey": 4819512, "canonicalName": "Archaeopteryx", "rank": "GENUS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Aves", "family": "Archaeopterygidae", "genus": "Archaeopteryx"},
        "actinopterygii": {"usageKey": 204, "canonicalName": "Actinopterygii", "rank": "CLASS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Actinopterygii"},
        "serpentes": {"usageKey": 11592253, "canonicalName": "Serpentes", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Reptilia", "order": "Serpentes"},
        "crocodylidae": {"usageKey": 9665, "canonicalName": "Crocodylidae", "rank": "FAMILY", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Reptilia", "order": "Crocodylia", "family": "Crocodylidae"},
        "myliobatiformes": {"usageKey": 763, "canonicalName": "Myliobatiformes", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Elasmobranchii", "order": "Myliobatiformes"},
        "aves": {"usageKey": 212, "canonicalName": "Aves", "rank": "CLASS", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Aves"},
        "psittaciformes": {"usageKey": 719, "canonicalName": "Psittaciformes", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Aves", "order": "Psittaciformes"},
        "selachimorpha": {"usageKey": 888, "canonicalName": "Selachimorpha", "rank": "ORDER", "status": "ACCEPTED", "matchType": "EXACT", "kingdom": "Animalia", "phylum": "Chordata", "class": "Elasmobranchii", "order": "Selachimorpha"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "fail":
            raise httpx.ConnectError("Simulated GBIF outage", request=request)
        if mode == "kingdom_only":
            return httpx.Response(200, json={"usageKey": 1, "canonicalName": "Animalia", "rank": "KINGDOM", "matchType": "HIGHERRANK", "status": "ACCEPTED"})

        path = request.url.path
        if path.endswith("/species/match"):
            q = (request.url.params.get("name") or "").lower().strip()
            hit = taxa.get(q)
            if hit:
                return httpx.Response(200, json=hit)
            return httpx.Response(200, json={"matchType": "NONE"})
        if path.endswith("/species/search"):
            return httpx.Response(200, json={"results": []})
        if path.endswith("/synonyms"):
            return httpx.Response(200, json={"results": []})
        if "/species/" in path:
            key = int(path.rstrip("/").split("/")[-1])
            for t in taxa.values():
                if t.get("usageKey") == key and t.get("status") == "ACCEPTED":
                    return httpx.Response(200, json=t)
            return httpx.Response(404, json={})
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# 1. Excel Ingestion & Routing Tests
# ---------------------------------------------------------------------------

def test_real_excel_ingestion_accounts_for_all_391_rows():
    rows, report = ingest_reference_excel(DEFAULT_REFERENCE_XLSX)
    assert report.total_rows == 391
    assert report.unique_reference_ids == 391
    assert len(rows) == 391
    assert report.routing_counts == {
        "identity_resolution": 362,
        "exclude_3d": 14,
        "manual_inspection_queue": 15,
    }
    assert report.empty_item_names == 0
    assert report.unsupported_scrape_targets == []


def test_excel_duplicate_reference_id_raises(tmp_path: Path):
    wb = _make_workbook(
        tmp_path / "dup.xlsx",
        [
            ["Reference_ID", "Asset_Type", "Category", "Item_Name", "Scrape_Target", "Search_Reference"],
            ["MUS-001", "Biological specimen", "PHYLUM PORIFERA", "AURELIA", "3D model candidate", "q1"],
            ["MUS-001", "Biological specimen", "PHYLUM PORIFERA", "SYCON", "3D model candidate", "q2"],
        ],
    )
    with pytest.raises(ExcelValidationError, match="Duplicate Reference_ID"):
        ingest_reference_excel(wb)


def test_excel_missing_column_and_empty_name_and_unsupported_target(tmp_path: Path):
    bad_wb = _make_workbook(
        tmp_path / "bad.xlsx",
        [["Reference_ID", "Item_Name"], ["MUS-001", "AURELIA"]],
    )
    with pytest.raises(ExcelValidationError, match="Missing required column"):
        ingest_reference_excel(bad_wb)

    edge_wb = _make_workbook(
        tmp_path / "edge.xlsx",
        [
            ["Reference_ID", "Asset_Type", "Category", "Item_Name", "Scrape_Target", "Search_Reference"],
            ["MUS-901", "Biological specimen", "CAT", "", "3D model candidate", "ref"],
            ["MUS-902", "Biological specimen", "CAT", "CRAB", "Weird Target", "ref"],
        ],
    )
    rows, report = ingest_reference_excel(edge_wb)
    assert len(rows) == 2
    assert report.empty_item_names == 1
    assert rows[0].validation_flags == ["empty_item_name"]
    assert rows[1].routing_action == "unsupported_target"
    assert report.unsupported_scrape_targets == [("MUS-902", "Weird Target")]


# ---------------------------------------------------------------------------
# 2. Anatomical Decomposition & Identity Classification Tests
# ---------------------------------------------------------------------------

def test_anatomical_decomposition_examples():
    parrot_heart = decompose_item_name("Parrot heart", "Biological specimen", "PHYLUM AVES")
    assert parrot_heart.organism_raw.lower() == "parrot"
    assert parrot_heart.anatomical_target == "heart"
    assert parrot_heart.asset_class == "internal_organ"
    assert parrot_heart.is_human is False

    shark_jaw = decompose_item_name("Shark jaw", "Educational model", "SKULL MODELS")
    assert shark_jaw.organism_raw.lower() == "shark"
    assert shark_jaw.anatomical_target == "jaw"
    assert shark_jaw.asset_class == "skeletal_structure"

    human_eye = decompose_item_name("HUMAN EYE", "Educational model", "MODELS / SPECIMENS (UNHEADED PAGE)")
    assert human_eye.organism_raw.lower() == "human"
    assert human_eye.anatomical_target == "eye"
    assert human_eye.asset_class == "anatomical_organ"
    assert human_eye.is_human is True


def test_human_anatomy_does_not_call_gbif(tmp_path: Path):
    store = CurationStore(tmp_path / "test.sqlite")
    stats = GBIFStats()
    row = ExcelReferenceRow(
        reference_id="MUS-309",
        asset_type="Educational model",
        category="MODELS / SPECIMENS (UNHEADED PAGE)",
        item_name="HUMAN EYE",
        scrape_target="3D model candidate",
        search_reference="HUMAN EYE",
        routing_action="identity_resolution",
    )

    async def _run():
        async with httpx.AsyncClient(transport=_mock_gbif_transport("fail")) as client:
            return await resolve_excel_row(row, client, store, stats)

    rec = asyncio.run(_run())
    store.close()
    assert stats.live_requests == 0
    assert rec.identity_type == "human_anatomy"
    assert rec.accepted_scientific_name == "Homo sapiens"
    assert rec.anatomical_target == "eye"
    assert rec.asset_class == "anatomical_organ"
    assert rec.resolution_status == "RESOLVED"
    assert "cyberpunk character" in rec.excluded_concepts


def test_gbif_failure_and_invalid_kingdom_only_never_invent_names(tmp_path: Path):
    store = CurationStore(tmp_path / "test.sqlite")
    row = ExcelReferenceRow(
        reference_id="MUS-009",
        asset_type="Biological specimen",
        category="PHYLUM COELENTERATA",
        item_name="AURELIA",
        scrape_target="3D model candidate",
        search_reference="AURELIA",
        routing_action="identity_resolution",
    )

    async def _run_mode(mode: str):
        stats = GBIFStats()
        async with httpx.AsyncClient(transport=_mock_gbif_transport(mode)) as client:
            return await resolve_excel_row(row, client, store, stats), stats

    rec_fail, stats_fail = asyncio.run(_run_mode("fail"))
    assert rec_fail.resolution_status == "UNRESOLVED"
    assert rec_fail.accepted_scientific_name is None
    assert stats_fail.errors > 0

    rec_king, _ = asyncio.run(_run_mode("kingdom_only"))
    assert rec_king.resolution_status == "UNRESOLVED"
    assert rec_king.accepted_scientific_name is None
    store.close()


def test_pydantic_validation_and_additive_store(tmp_path: Path):
    with pytest.raises(ValidationError):
        NormalizedSpecimenRecord(
            reference_id="",
            original_name="AURELIA",
            original_category="PHYLUM COELENTERATA",
        )
    with pytest.raises(ValidationError):
        NormalizedSpecimenRecord(
            reference_id="MUS-001",
            original_name="AURELIA",
            original_category="PHYLUM COELENTERATA",
            identity_confidence=1.5,
        )

    db_path = tmp_path / "existing.sqlite"
    with sqlite3.connect(str(db_path)) as con:
        con.execute("CREATE TABLE enrichment_cache (canonical_key TEXT PRIMARY KEY, status TEXT, payload_json TEXT, updated_at TEXT)")
        con.execute("INSERT INTO enrichment_cache VALUES ('aurelia', 'ok', '{}', '2026-01-01')")

    store = CurationStore(db_path)
    rec = NormalizedSpecimenRecord(
        reference_id="MUS-009",
        original_name="AURELIA",
        original_category="PHYLUM COELENTERATA",
        search_queries=["Aurelia", "aurelia", "Aurelia scientific 3D scan"],
        resolution_status="RESOLVED",
        identity_confidence=0.95,
    )
    store.upsert_identity(rec)
    assert set(store.list_tables()) >= {"enrichment_cache", "curation_identities", "gbif_taxonomy_cache"}
    loaded = store.get_identity("MUS-009")
    assert loaded is not None
    assert loaded.search_queries == ["Aurelia", "Aurelia scientific 3D scan"]
    store.close()

    with sqlite3.connect(str(db_path)) as con:
        cnt = con.execute("SELECT COUNT(*) FROM enrichment_cache").fetchone()[0]
        assert cnt == 1


# ---------------------------------------------------------------------------
# 3. 20 Diverse Catalogue Entries Verification (Prompt Acceptance Test)
# ---------------------------------------------------------------------------

DIVERSE_20_CASES = [
    # (ref_id, asset_type, category, item_name, scrape_target, exp_identity_type, exp_asset_class, exp_status, exp_sci)
    ("MUS-009", "Biological specimen", "PHYLUM COELENTERATA", "AURELIA", "3D model candidate", "zoological_species", "whole_organism", "RESOLVED", "Aurelia"),
    ("MUS-015", "Biological specimen", "PHYLUM COELENTERATA", "PHYSALIA", "3D model candidate", "zoological_species", "whole_organism", "RESOLVED", "Physalia"),
    ("MUS-146", "Biological specimen", "PHYLUM PISCES", "OPHIOCEPHALUS", "3D model candidate", "zoological_species", "whole_organism", "RESOLVED", "Channa"),
    ("MUS-003", "Biological specimen", "PHYLUM PORIFERA", "SPONGE", "3D model candidate", "zoological_higher_taxon", "whole_organism", "AMBIGUOUS", "Porifera"),
    ("MUS-038", "Biological specimen", "PHYLUM ARTHROPODA", "CRAB", "3D model candidate", "zoological_higher_taxon", "whole_organism", "AMBIGUOUS", "Decapoda"),
    ("MUS-249", "Biological specimen", "PHYLUM AVES", "BAT", "3D model candidate", "zoological_higher_taxon", "whole_organism", "AMBIGUOUS", "Chiroptera"),
    ("MUS-267", "Biological specimen", "SPECIMEN OF AVES", "ARCHAEOPTERYX", "3D model candidate", "zoological_species", "fossil", "RESOLVED", "Archaeopteryx"),
    ("MUS-279", "Biological specimen", "SPECIMEN OF MAMMALS", "FISH AIR BLADDER", "3D model candidate", "zoological_anatomy", "internal_organ", "PARTIALLY_RESOLVED", "Actinopterygii"),
    ("MUS-293", "Biological specimen", "SPECIMEN OF MAMMALS", "SNAKE VERTEBRAL COLUMN", "3D model candidate", "zoological_anatomy", "skeletal_structure", "PARTIALLY_RESOLVED", "Serpentes"),
    ("MUS-296", "Educational model", "SKELETON MODELS", "HUMAN SKELETON MALE", "3D model candidate", "human_anatomy", "skeleton", "RESOLVED", "Homo sapiens"),
    ("MUS-300", "Educational model", "MODELS / SPECIMENS (UNHEADED PAGE)", "FISH HEART - VENTRAL", "3D model candidate", "zoological_anatomy", "internal_organ", "PARTIALLY_RESOLVED", "Actinopterygii"),
    ("MUS-305", "Educational model", "MODELS / SPECIMENS (UNHEADED PAGE)", "HUMAN EAR", "3D model candidate", "human_anatomy", "anatomical_organ", "RESOLVED", "Homo sapiens"),
    ("MUS-309", "Educational model", "MODELS / SPECIMENS (UNHEADED PAGE)", "HUMAN EYE", "3D model candidate", "human_anatomy", "anatomical_organ", "RESOLVED", "Homo sapiens"),
    ("MUS-323", "Educational model", "MODELS / SPECIMENS (UNHEADED PAGE)", "INTERNAL STRUCTURE OF HUMAN HEART", "3D model candidate", "human_anatomy", "anatomical_cross_section", "RESOLVED", "Homo sapiens"),
    ("MUS-333", "Educational model", "SKULL MODELS", "SKULL OF CROCODILE", "3D model candidate", "zoological_anatomy", "skull", "PARTIALLY_RESOLVED", "Crocodylidae"),
    ("MUS-348", "Educational model", "SKULL MODELS", "STING RAY FISH TAIL", "3D model candidate", "zoological_anatomy", "external_organ", "PARTIALLY_RESOLVED", "Myliobatiformes"),
    ("MUS-349", "Educational model", "NON-WORKING MODELS", "BIRD HEART", "3D model candidate", "zoological_anatomy", "internal_organ", "PARTIALLY_RESOLVED", "Aves"),
    ("MUS-354", "Educational model", "NON-WORKING MODELS", "CELL DIVISION", "3D model candidate", "educational_concept", "educational_model", "RESOLVED", None),
    ("MUS-365", "Educational model", "FRAMED MODELS", "DEEP SEA FISHERY RESOURSES OF INDIA", "2D chart/reference only", "chart_reference", "educational_model", "NOT_APPLICABLE", None),
    ("MUS-377", "Box specimen collection", "BOX SPECIMENS", "COLLECTION OF BEAKS", "Collection asset - inspect contents", "collection_asset", "other_biological_structure", "NOT_APPLICABLE", None),
]


def test_20_diverse_catalogue_entries(tmp_path: Path):
    assert len(DIVERSE_20_CASES) == 20
    store = CurationStore(tmp_path / "diverse20.sqlite")
    stats = GBIFStats()

    async def _run():
        out = []
        async with httpx.AsyncClient(transport=_mock_gbif_transport("normal")) as client:
            for ref_id, atype, cat, name, target, *_ in DIVERSE_20_CASES:
                routing = {
                    "3D model candidate": "identity_resolution",
                    "2D chart/reference only": "exclude_3d",
                    "Collection asset - inspect contents": "manual_inspection_queue",
                }[target]
                row = ExcelReferenceRow(
                    reference_id=ref_id,
                    asset_type=atype,
                    category=cat,
                    item_name=name,
                    scrape_target=target,
                    search_reference=f"{name} {cat}",
                    routing_action=routing,
                )
                out.append(await resolve_excel_row(row, client, store, stats))
        return out

    results = asyncio.run(_run())
    store.close()

    for res, (_, _, _, name, _, exp_itype, exp_aclass, exp_status, exp_sci) in zip(results, DIVERSE_20_CASES):
        assert res.identity_type == exp_itype, f"{name}: got {res.identity_type}"
        assert res.asset_class == exp_aclass, f"{name}: got {res.asset_class}"
        assert res.resolution_status == exp_status, f"{name}: got {res.resolution_status}"
        assert res.accepted_scientific_name == exp_sci, f"{name}: got {res.accepted_scientific_name}"

    # Verify category mismatch audit flag preserved original_category on MUS-249 (BAT in PHYLUM AVES)
    bat_rec = next(r for r in results if r.reference_id == "MUS-249")
    assert bat_rec.original_category == "PHYLUM AVES"
    assert any("category_taxonomy_mismatch" in f for f in bat_rec.ambiguity_flags)
