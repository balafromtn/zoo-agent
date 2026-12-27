"""Phase 3 pytest suite: mocked multi-source discovery adapters, filtering, deduplication, and storage."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3

import httpx
import pytest
from pydantic import ValidationError

from src.curation.discovery_filter import apply_initial_filter, compute_metadata_completeness
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.discovery_pipeline import (
    deduplicate_candidates,
    discover_for_identity,
    load_eligible_identities,
)
from src.curation.models import NormalizedSpecimenRecord
from src.curation.query_builder import build_adapter_queries, build_source_queries
from src.curation.sources import (
    MorphoMuseuMAdapter,
    MorphoSourceAdapter,
    SketchfabAdapter,
    Smithsonian3DAdapter,
)
from src.curation.store import CurationStore


def _sample_identity(
    ref_id: str = "MUS-009",
    orig_name: str = "AURELIA",
    cat: str = "PHYLUM COELENTERATA",
    common: str | None = None,
    sci: str | None = "Aurelia",
    target: str | None = None,
    itype: str = "zoological_species",
    aclass: str = "whole_organism",
    order: str | None = "Semaeostomeae",
    status: str = "RESOLVED",
    exclusions: list[str] | None = None,
) -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref_id,
        original_name=orig_name,
        original_category=cat,
        normalized_common_name=common,
        scientific_name=sci,
        accepted_scientific_name=sci,
        taxonomic_rank="GENUS" if sci else None,
        order=order,
        anatomical_target=target,
        asset_class=aclass,  # type: ignore[arg-type]
        identity_type=itype,  # type: ignore[arg-type]
        excluded_concepts=exclusions or ["powerpoint slide", "game character"],
        resolution_status=status,  # type: ignore[arg-type]
    )


def _mock_sources_transport(
    rate_limit_once: bool = False,
    timeout_morphosource: bool = False,
    download_probe_called: list[str] | None = None,
) -> httpx.MockTransport:
    state = {"sf_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/download" in url and "api.sketchfab.com" in url:
            if download_probe_called is not None:
                download_probe_called.append(url)
            raise AssertionError("Phase 3 must NEVER call download endpoints")

        host = request.url.host
        if host == "api.sketchfab.com":
            state["sf_calls"] += 1
            if rate_limit_once and state["sf_calls"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, text="Too Many Requests")
            cursor = request.url.params.get("cursor")
            if cursor is None:
                return httpx.Response(
                    200,
                    json={
                        "cursors": {"next": "page2"},
                        "results": [
                            {
                                "uid": "sf_good_1",
                                "name": "Aurelia aurita Jellyfish CT Scan",
                                "description": "Marine cnidarian medusa specimen",
                                "viewerUrl": "https://sketchfab.com/3d-models/aurelia-sf_good_1",
                                "isDownloadable": True,
                                "user": {"displayName": "MarineLab"},
                                "license": {"label": "CC Attribution"},
                                "tags": [{"name": "zoology"}, {"name": "aurelia"}],
                                "categories": [{"name": "Science & Technology"}],
                                "thumbnails": {"images": [{"width": 720, "url": "https://img.example/sf1.jpg"}]},
                            },
                            {
                                "uid": "sf_bad_game",
                                "name": "KAZVOREN // The Chrome Syndicate",
                                "description": "Cyberpunk 2077 character eye cyberware",
                                "viewerUrl": "https://sketchfab.com/3d-models/kaz-sf_bad_game",
                                "isDownloadable": True,
                                "user": {"displayName": "Gamer"},
                                "license": None,
                                "tags": [{"name": "human"}, {"name": "eye"}],
                                "thumbnails": {"images": []},
                            },
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "cursors": {"next": None},
                    "results": [
                        {
                            "uid": "sf_good_2",
                            "name": "Aurelia aurita Jellyfish CT Scan",  # Same title, DIFFERENT uid -> must NOT dedupe!
                            "description": "Second distinct model of moon jelly",
                            "viewerUrl": "https://sketchfab.com/3d-models/aurelia-sf_good_2",
                            "isDownloadable": False,
                            "user": {"displayName": "Museum2"},
                            "license": {"label": "CC0"},
                            "tags": [],
                            "thumbnails": {"images": []},
                        }
                    ],
                },
            )

        if host == "www.morphosource.org":
            if timeout_morphosource:
                raise httpx.ReadTimeout("Simulated MorphoSource timeout", request=request)
            return httpx.Response(
                200,
                json={
                    "response": {
                        "pages": {"total_pages": 1},
                        "media": [
                            {
                                "id": ["000123456"],
                                "title": ["Aurelia medusa [Mesh] [CT]"],
                                "media_type": ["Mesh"],
                                "modality": ["CT"],
                                "publication_status": ["Open Download"],
                                "file_thumbnail_url": ["/thumb/000123456.png"],
                                "rights_statement": [],  # Missing license intentionally
                                "creator": [],
                            }
                        ],
                    }
                },
            )

        if host == "3d-api.si.edu":
            return httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "title": "Aurelia labiata",
                            "content": {
                                "quality": "Thumb",
                                "uri": "https://3d-api.si.edu/content/doc/a-thumb.glb",
                                "model_url": "3d_package:abc123",
                                "draco_compressed": True,
                            },
                        },
                        {
                            "title": "Aurelia labiata",
                            "content": {
                                "quality": "High",
                                "uri": "https://3d-api.si.edu/content/doc/a-high.glb",
                                "model_url": "3d_package:abc123",  # Same package -> grouped into 1 candidate!
                                "draco_compressed": True,
                            },
                        },
                    ]
                },
            )

        if host == "api.crossref.org":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.18563/journal.m3.265",
                                "title": ["3D models of Aurelia morphology"],
                                "author": [{"family": "Smith"}],
                                "URL": "https://doi.org/10.18563/journal.m3.265",
                                "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
                            },
                            {
                                "DOI": "10.18563/m3.sf.999",  # Raw sf DOI skipped
                                "title": [],
                            },
                        ]
                    }
                },
            )

        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# 1. Query Generation & Schema Tests
# ---------------------------------------------------------------------------

def test_scientific_and_anatomical_query_generation():
    parrot_heart = _sample_identity(
        ref_id="MUS-999",
        orig_name="PARROT HEART",
        cat="PHYLUM AVES",
        common="parrot",
        sci="Psittaciformes",
        target="heart",
        aclass="internal_organ",
        itype="zoological_anatomy",
        order="Psittaciformes",
        status="PARTIALLY_RESOLVED",
    )
    q_ph = build_source_queries(parrot_heart)
    assert any("parrot heart" in q.lower() for q in q_ph)
    assert any("avian heart" in q.lower() or "psittaciformes heart" in q.lower() for q in q_ph)

    human_eye = _sample_identity(
        ref_id="MUS-309",
        orig_name="HUMAN EYE",
        cat="MODELS",
        common="human",
        sci="Homo sapiens",
        target="eye",
        aclass="anatomical_organ",
        itype="human_anatomy",
        order="Primates",
    )
    q_he = build_source_queries(human_eye)
    assert any("human eye anatomical model" == q.lower() for q in q_he)
    assert all("bird" not in q.lower() and "fish" not in q.lower() for q in q_he)

    shark_jaw = _sample_identity(
        ref_id="MUS-998",
        orig_name="SHARK JAW",
        cat="SKULL MODELS",
        common="shark",
        sci="Selachimorpha",
        target="jaw",
        aclass="skeletal_structure",
        itype="zoological_anatomy",
        order="Selachimorpha",
        status="PARTIALLY_RESOLVED",
    )
    q_sj = build_source_queries(shark_jaw)
    assert any("shark jaw" in q.lower() for q in q_sj)
    assert any("elasmobranch" in q.lower() or "selachimorpha jaw" in q.lower() for q in q_sj)

    unresolved_fish_heart = _sample_identity(
        ref_id="MUS-300",
        orig_name="FISH HEART - VENTRAL",
        cat="MODELS",
        common="fish",
        sci=None,
        target="heart",
        aclass="internal_organ",
        itype="unresolved",
        order=None,
        status="UNRESOLVED",
    )
    q_ufh = build_source_queries(unresolved_fish_heart)
    assert len(q_ufh) >= 2
    assert any("fish heart" in q.lower() for q in q_ufh)
    assert len(build_adapter_queries(unresolved_fish_heart, "morphosource")) >= 1


def test_candidate_schema_validation():
    with pytest.raises(ValidationError):
        DiscoveredCandidate(
            candidate_id="abc",
            reference_id="",
            source_name="sketchfab",
            source_model_id="123",
            model_title="Test",
            model_url="https://example.com",
            identity_type="zoological_species",
            asset_class="whole_organism",
            query_used="Aurelia",
            discovery_timestamp="2026-12-26T00:00:00Z",
        )


# ---------------------------------------------------------------------------
# 2. Adapter, Pagination, Rate Limit, Timeout & Deduplication Tests
# ---------------------------------------------------------------------------

def test_all_adapters_and_no_downloads_and_multiple_candidates():
    ident = _sample_identity()
    dl_calls: list[str] = []
    transport = _mock_sources_transport(rate_limit_once=True, download_probe_called=dl_calls)
    adapters = [
        SketchfabAdapter(max_pages=2),
        MorphoSourceAdapter(max_pages=2),
        Smithsonian3DAdapter(max_pages=1),
        MorphoMuseuMAdapter(),
    ]

    async def _run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await discover_for_identity(client, ident, adapters)

    cands, errs, _ = asyncio.run(_run())
    assert dl_calls == []
    assert errs == []

    sources_found = {c.source_name for c in cands}
    assert sources_found == {"sketchfab", "morphosource", "smithsonian_3d", "morphomuseum"}

    # Two distinct Sketchfab models with the SAME title ("Aurelia aurita Jellyfish CT Scan") must BOTH be preserved!
    sf_titles = [c for c in cands if c.source_name == "sketchfab" and "Aurelia" in c.model_title]
    assert len(sf_titles) == 2

    # Cyberpunk character in Sketchfab mock must be flagged FILTERED_OUT_INITIAL, NOT deleted
    kaz = next(c for c in cands if c.source_model_id == "sf_bad_game")
    assert kaz.candidate_status == "FILTERED_OUT_INITIAL"

    # MorphoSource missing creator & license must have lower metadata_completeness and None (not fabricated!)
    ms = next(c for c in cands if c.source_name == "morphosource")
    assert ms.license is None
    assert ms.creator is None
    assert ms.metadata_completeness < 1.0
    assert ms.preview_image_url == "https://www.morphosource.org/thumb/000123456.png"

    # Smithsonian Thumb+High collapsed into 1 candidate
    si = [c for c in cands if c.source_name == "smithsonian_3d"]
    assert len(si) == 1
    assert set(si[0].initial_match_signals["qualities"]) == {"Thumb", "High"}


def test_timeout_isolation_does_not_crash_other_adapters():
    ident = _sample_identity()
    transport = _mock_sources_transport(timeout_morphosource=True)
    adapters = [SketchfabAdapter(max_pages=1), MorphoSourceAdapter(max_pages=1)]

    async def _run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await discover_for_identity(client, ident, adapters)

    cands, errs, _ = asyncio.run(_run())
    assert any(c.source_name == "sketchfab" for c in cands)
    assert any(e.source_name == "morphosource" and "Timeout" in e.error_type for e in errs)


def test_deduplication_and_exact_vs_representative_classification():
    c1 = DiscoveredCandidate(
        candidate_id=make_candidate_id("MUS-009", "sketchfab", "u1"),
        reference_id="MUS-009",
        source_name="sketchfab",
        source_model_id="u1",
        model_title="Aurelia aurita specimen",
        model_url="https://sketchfab.com/3d-models/u1",
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used="Aurelia",
        discovery_timestamp="2026-12-26T00:00:00Z",
    )
    c1_dup = c1.model_copy(update={"query_used": "Aurelia specimen"})
    c2_same_title = c1.model_copy(
        update={
            "candidate_id": make_candidate_id("MUS-009", "sketchfab", "u2"),
            "source_model_id": "u2",
            "model_url": "https://sketchfab.com/3d-models/u2",
        }
    )
    deduped, dups = deduplicate_candidates([c1, c1_dup, c2_same_title])
    assert dups == 1
    assert len(deduped) == 2

    # Exact species vs Higher-taxon Representative
    species_id = _sample_identity(sci="Aurelia", itype="zoological_species")
    st_sp, sig_sp = apply_initial_filter(species_id, c1)
    assert st_sp == "RETAINED_FOR_VERIFICATION"
    assert sig_sp["preliminary_classification"] == "EXACT"

    higher_id = _sample_identity(ref_id="MUS-003", orig_name="SPONGE", common="sponge", sci="Porifera", itype="zoological_higher_taxon", status="AMBIGUOUS")
    sponge_cand = c1.model_copy(update={"source_model_id": "s1", "model_title": "Porifera Calcareous Sponge"})
    st_hi, sig_hi = apply_initial_filter(higher_id, sponge_cand)
    assert st_hi == "RETAINED_FOR_VERIFICATION"
    assert sig_hi["preliminary_classification"] == "REPRESENTATIVE"


def test_initial_filter_rejects_decorative_car_and_slides():
    heart_id = _sample_identity(
        ref_id="MUS-999",
        orig_name="PARROT HEART",
        common="parrot",
        sci="Psittaciformes",
        target="heart",
        aclass="internal_organ",
        itype="zoological_anatomy",
        exclusions=["decorative golden heart", "powerpoint slide"],
    )
    gold_heart = DiscoveredCandidate(
        candidate_id="x1",
        reference_id="MUS-999",
        source_name="sketchfab",
        source_model_id="g1",
        model_title="Golden Heart inside Parrot Ornament",
        model_description="Decorative golden heart gift",
        model_url="https://sketchfab.com/3d-models/g1",
        identity_type="zoological_anatomy",
        asset_class="internal_organ",
        query_used="parrot heart",
        discovery_timestamp="2026-12-26T00:00:00Z",
    )
    st, sig = apply_initial_filter(heart_id, gold_heart)
    assert st == "FILTERED_OUT_INITIAL"
    assert "excluded_concept" in sig["filter_reason"]

    cobra_car = gold_heart.model_copy(update={"model_title": "2000 Ford Mustang SVT Cobra R", "model_description": None})
    st_car, _ = apply_initial_filter(_sample_identity(orig_name="COBRA", sci="Elapidae"), cobra_car)
    assert st_car == "FILTERED_OUT_INITIAL"

    slide = gold_heart.model_copy(update={"model_title": "Mitosis PowerPoint Slide 3D", "model_description": None})
    st_sl, _ = apply_initial_filter(heart_id, slide)
    assert st_sl == "FILTERED_OUT_INITIAL"


def test_eligible_phase2_count_and_cache_preservation(tmp_path: Path):
    eligible, total = load_eligible_identities()
    assert total == 391
    assert len(eligible) == 362

    db = tmp_path / "preserve.sqlite"
    with sqlite3.connect(str(db)) as con:
        con.execute("CREATE TABLE enrichment_cache (canonical_key TEXT PRIMARY KEY, status TEXT, payload_json TEXT, updated_at TEXT)")
        con.execute("INSERT INTO enrichment_cache VALUES ('aurelia', 'ok', '{}', '2026-01-01')")

    store = CurationStore(db)
    c = DiscoveredCandidate(
        candidate_id=make_candidate_id("MUS-009", "sketchfab", "u1"),
        reference_id="MUS-009",
        source_name="sketchfab",
        source_model_id="u1",
        model_title="Aurelia",
        model_url="https://sketchfab.com/3d-models/u1",
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used="Aurelia",
        discovery_timestamp="2026-12-26T00:00:00Z",
    )
    c = c.model_copy(update={"metadata_completeness": compute_metadata_completeness(c)})
    store.save_discovery_batch("MUS-009", ["sketchfab"], [c], [])
    assert store.searched_reference_ids() == {"MUS-009"}
    assert len(store.get_candidates_for_reference("MUS-009")) == 1
    store.close()

    with sqlite3.connect(str(db)) as con:
        assert con.execute("SELECT COUNT(*) FROM enrichment_cache").fetchone()[0] == 1
