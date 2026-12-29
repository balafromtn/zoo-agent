"""Phase 4 pytest suite: mocked semantic + vision verification, licensing, preview cache, and duplicate tests."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sqlite3

import httpx
from PIL import Image
import pytest

from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.duplicate_detector import detect_cross_source_duplicates
from src.curation.licensing import (
    build_provenance_metadata,
    classify_license,
    evaluate_license_eligibility,
)
from src.curation.metadata_screener import assign_shortlists, screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.preview_cache import fetch_or_get_cached_preview
from src.curation.store import CurationStore
from src.curation.verification_pipeline import (
    regenerate_phase4_exports_from_store,
    run_phase4_verification,
    synthesize_verification,
)
from src.curation.verification_models import (
    PreviewCacheEntry,
    SemanticVerificationResult,
    VisualVerificationResult,
)
from src.llm_client import query_ollama, query_ollama_json


def _png_bytes(color: tuple[int, int, int] = (20, 120, 200), size: tuple[int, int] = (48, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_identity(
    ref_id: str = "MUS-309",
    orig: str = "HUMAN EYE",
    cat: str = "ANATOMICAL",
    common: str | None = "human",
    sci: str | None = "Homo sapiens",
    rank: str | None = "SPECIES",
    target: str | None = "eye",
    itype: str = "human_anatomy",
    aclass: str = "anatomical_organ",
) -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref_id,
        original_name=orig,
        original_category=cat,
        normalized_common_name=common,
        scientific_name=sci,
        accepted_scientific_name=sci,
        taxonomic_rank=rank,
        anatomical_target=target,
        asset_class=aclass,  # type: ignore[arg-type]
        identity_type=itype,  # type: ignore[arg-type]
        excluded_concepts=["game character", "powerpoint slide", "decorative jewelry"],
        resolution_status="RESOLVED",
    )


def _make_cand(
    ref_id: str = "MUS-309",
    source: str = "sketchfab",
    mid: str = "m1",
    title: str = "Human Eye Anatomical Cross Section",
    desc: str | None = "3D educational anatomical eyeball model of Homo sapiens",
    creator: str | None = "AnatomyLab",
    url: str | None = None,
    preview: str | None = "https://img.example.org/eye.png",
    lic: str | None = "CC Attribution",
    dl: str = "downloadable",
    itype: str = "human_anatomy",
    aclass: str = "anatomical_organ",
) -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref_id, source, mid),
        reference_id=ref_id,
        source_name=source,  # type: ignore[arg-type]
        source_model_id=mid,
        model_title=title,
        model_description=desc,
        creator=creator,
        model_url=url or f"https://example.org/{source}/{mid}",
        preview_image_url=preview,
        license=lic,
        downloadable_status=dl,  # type: ignore[arg-type]
        source_tags=["anatomy", "3d"],
        identity_type=itype,
        asset_class=aclass,
        query_used="human eye 3D",
        discovery_timestamp="2026-12-26T00:00:00Z",
    )


def test_deterministic_screening_human_vs_animal_and_organ_vs_wrong_part() -> None:
    eye_id = _make_identity()
    good_eye = _make_cand(title="Human Eyeball Anatomical Model")
    bad_phalanx = _make_cand(
        mid="m2",
        title="Segmented Ungule (Bony Cap) Of Distal Phalanx Of Homo Sapiens",
        desc="Human finger bone",
    )
    bad_dog = _make_cand(mid="m3", title="Dog Eye 3D Mesh", desc="Canine eyeball")
    bad_cyber = _make_cand(mid="m4", title="Cyberpunk Character With Eye Implant", desc="Game asset")
    bad_arch = _make_cand(mid="m5", title="Marcus Claudius", desc="Roman marble statue")
    bad_arch = bad_arch.model_copy(update={"source_category": "Architecture"})

    s_good = screen_candidate_metadata(eye_id, good_eye)
    s_phalanx = screen_candidate_metadata(eye_id, bad_phalanx)
    s_dog = screen_candidate_metadata(eye_id, bad_dog)
    s_cyber = screen_candidate_metadata(eye_id, bad_cyber)
    s_arch = screen_candidate_metadata(eye_id, bad_arch)

    assert s_good.screening_tier == "STRONG_MATCH"
    assert s_phalanx.anatomy_signal == "MISMATCH"
    assert s_phalanx.screening_tier == "OBVIOUS_MISMATCH"
    assert s_dog.organism_signal == "MISMATCH"
    assert s_cyber.screening_tier == "OBVIOUS_MISMATCH"
    assert s_arch.screening_tier == "OBVIOUS_MISMATCH"

    # Reverse: zoological organ must flag human-only medical model
    rabbit_heart_id = _make_identity(
        ref_id="MUS-284",
        orig="RABBIT HEART",
        cat="ANATOMICAL",
        common="rabbit",
        sci="Oryctolagus cuniculus",
        target="heart",
        itype="zoological_anatomy",
        aclass="internal_organ",
    )
    human_heart = _make_cand(
        ref_id="MUS-284",
        mid="h1",
        title="Human Heart Medical Student Model",
        desc="Homo sapiens cardiac valves",
        itype="zoological_anatomy",
    )
    s_hh = screen_candidate_metadata(rabbit_heart_id, human_heart)
    assert s_hh.organism_signal == "MISMATCH"
    assert s_hh.screening_tier == "OBVIOUS_MISMATCH"

    # Skull-only model must NOT match complete skeleton request
    monkey_skel_id = _make_identity(
        ref_id="MUS-298",
        orig="SKELETON OF MONKEY",
        cat="OSTEOLOGY",
        common="monkey",
        sci="Primates",
        rank="ORDER",
        target="skeleton",
        itype="zoological_anatomy",
        aclass="skeleton",
    )
    skull_only = _make_cand(
        ref_id="MUS-298",
        mid="sk1",
        title="Rhesus Monkey Skull",
        desc="Macaca mulatta cranium only",
        itype="zoological_anatomy",
        aclass="skeleton",
    )
    s_sk = screen_candidate_metadata(monkey_skel_id, skull_only)
    assert s_sk.anatomy_signal == "MISMATCH"
    assert s_sk.screening_tier == "OBVIOUS_MISMATCH"

    ranked = assign_shortlists([(bad_cyber, s_cyber), (good_eye, s_good)], max_semantic=1)
    assert ranked[0][0].source_model_id == "m1"
    assert ranked[0][1].shortlisted_for_semantic is True
    assert ranked[1][1].shortlisted_for_semantic is False


def test_exact_vs_representative_and_organ_vs_whole_organism_synthesis() -> None:
    now = "2026-12-26T00:00:00Z"
    # Higher taxon (Parrot) must stay REPRESENTATIVE even if Stage B returned EXACT_SPECIES
    parrot_id = _make_identity(
        ref_id="MUS-258",
        orig="PARROT",
        cat="BIRDS",
        common="parrot",
        sci="Psittaciformes",
        rank="ORDER",
        target=None,
        itype="zoological_higher_taxon",
        aclass="whole_organism",
    )
    parrot_cand = _make_cand(ref_id="MUS-258", title="Scarlet Macaw Ara macao 3D", itype="zoological_higher_taxon")
    scr = screen_candidate_metadata(parrot_id, parrot_cand)
    sem = SemanticVerificationResult(
        executed=True,
        organism_match="EXACT",
        taxonomic_specificity="EXACT_SPECIES",
        anatomy_match="EXACT",
        confidence=0.9,
    )
    vis = VisualVerificationResult(
        executed=True,
        preview_available=True,
        preview_status="VERIFIED",
        is_biological_asset=True,
        is_actual_3d_preview=True,
        is_decorative_or_game_asset=False,
        is_slide_poster_or_2d=False,
        matches_requested_organism=True,
        matches_requested_anatomy=True,
        preview_sufficient_evidence=True,
        confidence=0.9,
    )
    verif = synthesize_verification(parrot_id, parrot_cand, scr, sem, vis, now)
    assert verif.scientific_match_class == "REPRESENTATIVE"
    assert verif.verification_status == "VERIFIED_RELEVANT"

    # Whole organism for organ request MUST be REJECTED_MISMATCH
    shark_jaw_id = _make_identity(
        ref_id="MUS-999",
        orig="SHARK JAW",
        cat="FISH",
        common="shark",
        sci="Elasmobranchii",
        rank="SUBCLASS",
        target="jaw",
        itype="zoological_anatomy",
        aclass="jaw",
    )
    whole_shark = _make_cand(ref_id="MUS-999", title="Complete Great White Shark Full Body")
    sem_whole = SemanticVerificationResult(
        executed=True,
        organism_match="RELATED",
        taxonomic_specificity="REPRESENTATIVE",
        anatomy_match="RELATED",
        is_whole_organism_for_organ_request=True,
        confidence=0.85,
    )
    verif_whole = synthesize_verification(shark_jaw_id, whole_shark, scr, sem_whole, vis, now)
    assert verif_whole.verification_status == "REJECTED_MISMATCH"
    assert verif_whole.scientific_match_class == "WRONG_IDENTITY"

    # Skipped vision MUST NOT produce VERIFIED_RELEVANT
    vis_skipped = VisualVerificationResult(
        executed=False, preview_available=False, preview_status="UNAVAILABLE"
    )
    verif_noprev = synthesize_verification(shark_jaw_id, whole_shark, scr, sem, vis_skipped, now)
    assert verif_noprev.verification_status == "UNVERIFIED_NO_PREVIEW"
    assert verif_noprev.scientific_match_class == "UNVERIFIED"

    # Real photogrammetry specimen photo (is_actual_3d_preview=False, not slide) -> NEEDS_MANUAL_REVIEW
    vis_photo = VisualVerificationResult(
        executed=True,
        preview_available=True,
        preview_status="VERIFIED",
        is_biological_asset=True,
        is_actual_3d_preview=False,
        is_decorative_or_game_asset=False,
        is_slide_poster_or_2d=False,
        matches_requested_organism=True,
        matches_requested_anatomy=True,
        preview_sufficient_evidence=False,
        confidence=0.8,
    )
    verif_photo = synthesize_verification(parrot_id, parrot_cand, scr, sem, vis_photo, now)
    assert verif_photo.verification_status == "NEEDS_MANUAL_REVIEW"

    # 2D slide/poster -> REJECTED_MISMATCH WRONG_IDENTITY
    vis_slide = vis_photo.model_copy(update={"is_slide_poster_or_2d": True})
    verif_slide = synthesize_verification(parrot_id, parrot_cand, scr, sem, vis_slide, now)
    assert verif_slide.verification_status == "REJECTED_MISMATCH"
    assert verif_slide.scientific_match_class == "WRONG_IDENTITY"

    # Unresolved / broad taxon anatomy (e.g. FISH HEART rank=None) -> REPRESENTATIVE, not EXACT_SPECIES
    fish_heart_id = _make_identity(
        ref_id="MUS-300",
        orig="FISH HEART - VENTRAL",
        cat="ANATOMICAL",
        common="fish",
        sci=None,
        rank=None,
        target="heart",
        itype="unresolved",
        aclass="internal_organ",
    )
    verif_fish = synthesize_verification(fish_heart_id, whole_shark, scr, sem, vis, now)
    assert verif_fish.scientific_match_class == "REPRESENTATIVE"

    # Embryo request must NOT fail whole_organism_for_organ_request rejection
    embryo_id = _make_identity(
        ref_id="MUS-280",
        orig="HUMAN EMBRYO",
        cat="ANATOMICAL",
        common="human",
        sci="Homo sapiens",
        rank="SPECIES",
        target="embryo",
        itype="human_anatomy",
        aclass="anatomical_organ",
    )
    verif_embryo = synthesize_verification(embryo_id, parrot_cand, scr, sem_whole, vis, now)
    assert verif_embryo.verification_status == "VERIFIED_RELEVANT"


def test_licensing_and_external_research_reference() -> None:
    assert classify_license(_make_cand(lic="CC0 Public Domain", dl="downloadable"))[0] == "CC0"
    assert classify_license(_make_cand(lic="CC Attribution"))[0] == "CC_BY"
    assert classify_license(_make_cand(lic="CC Attribution-ShareAlike"))[0] == "CC_BY_SA"
    assert classify_license(_make_cand(lic="CC Attribution-NonCommercial"))[0] == "CC_BY_NC"
    assert classify_license(_make_cand(lic="CC Attribution-NonCommercial-ShareAlike"))[0] == "CC_BY_NC_SA"
    assert classify_license(_make_cand(lic="CC Attribution-NoDerivs"))[0] == "CC_BY_ND"
    assert classify_license(_make_cand(lic="Public Domain"))[0] == "PUBLIC_DOMAIN"
    assert classify_license(_make_cand(lic="Standard"))[0] == "STANDARD_LICENSE"
    assert classify_license(_make_cand(lic="Editorial"))[0] == "EDITORIAL_RESTRICTED"
    # Downloadable=True with missing license must remain UNKNOWN
    assert classify_license(_make_cand(lic=None, dl="downloadable"))[0] == "UNKNOWN"
    # MorphoMuseuM stays NOT_APPLICABLE
    assert (
        classify_license(_make_cand(source="morphomuseum", lic="CC BY 4.0", dl="external_dataset_reference"))[0]
        == "NOT_APPLICABLE"
    )


@pytest.mark.asyncio
async def test_preview_caching_broken_urls_and_invalid_images(tmp_path: Path) -> None:
    png = _png_bytes((30, 180, 90))
    calls = {"ok": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u.endswith("/ok.png"):
            calls["ok"] += 1
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=png)
        if u.endswith("/404.png"):
            return httpx.Response(404, text="Not found")
        if u.endswith("/html.png"):
            return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<html>nope</html>")
        if u.endswith("/corrupt.png"):
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=b"not_an_image_123")
        return httpx.Response(403, text="Forbidden")

    store = CurationStore(db_path=tmp_path / "test.sqlite")
    cache_dir = tmp_path / "previews"
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            e1 = await fetch_or_get_cached_preview(client, store, "http://img.example/ok.png", cache_dir=cache_dir)
            e2 = await fetch_or_get_cached_preview(client, store, "https://img.example/ok.png", cache_dir=cache_dir)
            e_404 = await fetch_or_get_cached_preview(client, store, "https://img.example/404.png", cache_dir=cache_dir)
            e_html = await fetch_or_get_cached_preview(client, store, "https://img.example/html.png", cache_dir=cache_dir)
            e_bad = await fetch_or_get_cached_preview(client, store, "https://img.example/corrupt.png", cache_dir=cache_dir)

        assert calls["ok"] == 1  # Cached on second fetch & http upgraded to https!
        assert e1.fetch_status == "OK"
        assert e1.image_sha256 == e2.image_sha256
        assert e_404.fetch_status == "FETCH_FAILED"
        assert e_html.fetch_status == "UNSUPPORTED_FORMAT"
        assert e_bad.fetch_status == "UNSUPPORTED_FORMAT"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_llm_client_vision_payload_and_legacy_text_caller() -> None:
    captured_payloads: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/chat":
            body = json.loads(req.content.decode("utf-8"))
            captured_payloads.append(body)
            if body["messages"][-1].get("images"):
                return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})
            return httpx.Response(200, json={"message": {"content": "Legacy plain response"}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        txt = await query_ollama(client, "hello")
        assert txt == "Legacy plain response"

        b64 = base64.b64encode(_png_bytes()).decode("ascii")
        res = await query_ollama_json(client, "inspect image", images_b64=[b64])
        assert res == {"ok": True}

    assert "images" not in captured_payloads[0]["messages"][-1]
    assert captured_payloads[1]["messages"][-1]["images"] == [b64]


def test_cross_source_duplicate_detection_preserves_provenance() -> None:
    c1 = _make_cand(source="sketchfab", mid="sf1", title="Frog Skull Scan", creator="BioLab", url="https://shared.org/m/1")
    c2 = _make_cand(source="morphosource", mid="ms1", title="Frog Skull Scan", creator="BioLab", url="https://shared.org/m/1")
    c3 = _make_cand(source="smithsonian_3d", mid="si1", title="Frog Skull Scan", creator="Smithsonian", url="https://si.edu/f1")
    c4 = _make_cand(source="sketchfab", mid="sf2", title="Frog Skull Scan", creator="OtherUser", url="https://sketchfab.com/other")

    groups = detect_cross_source_duplicates([c1, c2, c3, c4])
    assert len(groups) == 1  # Title-only match (c3, c4) MUST NOT be merged!
    assert groups[0].duplicate_status == "CONFIRMED_DUPLICATE"
    assert set(groups[0].source_names) == {"sketchfab", "morphosource"}


@pytest.mark.asyncio
async def test_end_to_end_pipeline_resume_errors_and_cache_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure tests NEVER write to production zoology_output/exports/ or previews cache
    test_exports = tmp_path / "exports"
    test_previews = tmp_path / "previews"
    monkeypatch.setattr("src.curation.verification_pipeline.EXPORTS_DIR", test_exports)
    monkeypatch.setattr("src.config.EXPORTS_DIR", test_exports)

    db_path = tmp_path / "phase4.sqlite"
    # Seed pre-existing enrichment_cache, Phase 2, and Phase 3 records
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE enrichment_cache (item_key TEXT PRIMARY KEY, payload TEXT)")
        conn.execute("INSERT INTO enrichment_cache VALUES ('aurelia', '{\"ok\": 1}')")

    ident_eye = _make_identity(ref_id="MUS-309", orig="HUMAN EYE", target="eye")
    ident_parrot_heart = _make_identity(
        ref_id="MUS-901",
        orig="PARROT HEART",
        cat="ANATOMICAL",
        common="parrot",
        sci="Psittaciformes",
        rank="ORDER",
        target="heart",
        itype="zoological_anatomy",
        aclass="internal_organ",
    )
    ident_timeout = _make_identity(
        ref_id="MUS-902",
        orig="SHARK JAW",
        cat="FISH",
        common="shark",
        sci="Carcharhiniformes",
        rank="ORDER",
        target="jaw",
        itype="zoological_anatomy",
        aclass="jaw",
    )

    p2_path = tmp_path / "p2.json"
    p2_path.write_text(
        json.dumps([ident_eye.model_dump(by_alias=True), ident_parrot_heart.model_dump(by_alias=True), ident_timeout.model_dump(by_alias=True)]),
        encoding="utf-8",
    )

    cands = [
        _make_cand(ref_id="MUS-309", source="sketchfab", mid="eye_real", title="Human Eyeball Model", preview="https://img.example/eye.png"),
        _make_cand(ref_id="MUS-309", source="morphomuseum", mid="mm_1", title="Inner ear & orbit", preview=None, lic=None, dl="external_dataset_reference"),
        _make_cand(ref_id="MUS-901", source="sketchfab", mid="gold_heart", title="Golden Heart Inside A Parrot Ornament", desc="Decorative romantic sculpture", preview="https://img.example/gold.png", itype="zoological_anatomy"),
        _make_cand(ref_id="MUS-902", source="sketchfab", mid="shark_jaw_1", title="Shark Jaw Skeleton", preview="https://img.example/jaw.png", itype="zoological_anatomy"),
    ]
    p3_path = tmp_path / "p3.json"
    p3_path.write_text(json.dumps([c.model_dump() for c in cands]), encoding="utf-8")

    png = _png_bytes()
    ollama_calls = {"count": 0}

    def http_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "img.example":
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=png)
        raise AssertionError(f"Unexpected binary download attempt: {req.url}")

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        ollama_calls["count"] += 1
        body = json.loads(req.content.decode("utf-8"))
        user_msg = body["messages"][-1]
        prompt = user_msg["content"]
        if "SHARK JAW" in prompt:
            # Test malformed JSON + retry failure isolation
            return httpx.Response(200, json={"message": {"content": "NOT JSON AT ALL"}})
        if user_msg.get("images"):
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "is_biological_asset": True,
                                "is_actual_3d_preview": True,
                                "is_decorative_or_game_asset": False,
                                "is_slide_poster_or_2d": False,
                                "visible_subject": "human eyeball",
                                "visible_anatomy": "eye",
                                "matches_requested_organism": True,
                                "matches_requested_anatomy": True,
                                "preview_sufficient_evidence": True,
                                "confidence": 0.91,
                                "evidence": ["Anatomical human eyeball cutaway visible"],
                                "concerns": [],
                                "reasoning": "Matches human eye anatomy.",
                            }
                        )
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "organism_match": "EXACT",
                            "taxonomic_specificity": "EXACT_SPECIES",
                            "anatomy_match": "EXACT",
                            "depicts_entire_body_without_requested_organ": False,
                            "is_genuine_3d_anatomical_model": True,
                            "is_decorative_or_entertainment": False,
                            "has_misleading_metadata": False,
                            "confidence": 0.9,
                            "evidence": ["Human eye anatomy mentioned"],
                            "concerns": [],
                            "reasoning": "Matches human eye.",
                        }
                    )
                }
            },
        )

    store = CurationStore(db_path=db_path)
    try:
        r1 = await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(ollama_handler),
        )
        assert r1["candidates_examined"] == 4
        assert r1["verification_status_counts"]["VERIFIED_RELEVANT"] == 1
        assert r1["verification_status_counts"]["EXTERNAL_RESEARCH_REFERENCE"] == 1
        assert r1["verification_status_counts"]["REJECTED_MISMATCH"] == 1
        assert r1["verification_status_counts"]["VERIFICATION_ERROR"] == 1
        assert (test_exports / "phase4_verification_report.json").exists()

        calls_after_first = ollama_calls["count"]
        # Complete refs (MUS-309, MUS-901) are skipped (0 new calls), while failed MUS-902 (SHARK JAW) retries!
        fail_shark = {"active": True}

        def ollama_handler_recovery(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            user_msg = body["messages"][-1]
            if "SHARK JAW" in user_msg["content"]:
                ollama_calls["count"] += 1
                if fail_shark["active"]:
                    return httpx.Response(200, json={"message": {"content": "NOT JSON AT ALL"}})
                if user_msg.get("images"):
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_biological_asset": True,
                                        "is_actual_3d_preview": True,
                                        "is_decorative_or_game_asset": False,
                                        "is_slide_poster_or_2d": False,
                                        "visible_subject": "shark jaw",
                                        "visible_anatomy": "jaw",
                                        "matches_requested_organism": True,
                                        "matches_requested_anatomy": True,
                                        "preview_sufficient_evidence": True,
                                        "confidence": 0.90,
                                        "evidence": ["Shark jaw with teeth"],
                                        "concerns": [],
                                        "reasoning": "Matches shark jaw skeleton.",
                                    }
                                )
                            }
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": json.dumps(
                                {
                                    "organism_match": "EXACT",
                                    "taxonomic_specificity": "SAME_HIGHER_TAXON",
                                    "anatomy_match": "EXACT",
                                    "depicts_entire_body_without_requested_organ": False,
                                    "is_genuine_3d_anatomical_model": True,
                                    "is_decorative_or_entertainment": False,
                                    "has_misleading_metadata": False,
                                    "confidence": 0.89,
                                    "evidence": ["Shark jaw skeleton mentioned"],
                                    "concerns": [],
                                    "reasoning": "Matches shark jaw.",
                                }
                            )
                        }
                    },
                )
            return ollama_handler(req)

        # Resume while SHARK JAW still fails -> verification_runs stays 2 (MUS-902 incomplete), MUS-309/901 untouched
        await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(ollama_handler_recovery),
        )
        assert ollama_calls["count"] > calls_after_first  # Only MUS-902 retried
        with sqlite3.connect(str(db_path)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM verification_runs").fetchone()[0] == 2

        # Once SHARK JAW recovers, natural resume completes all 3 references cleanly!
        fail_shark["active"] = False
        r_recovered = await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(ollama_handler_recovery),
        )
        assert r_recovered["verification_status_counts"].get("VERIFICATION_ERROR", 0) == 0
        assert r_recovered["verification_status_counts"]["VERIFIED_RELEVANT"] == 2
    finally:
        store.close()

    with sqlite3.connect(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM enrichment_cache").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM candidate_verifications").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM verification_runs").fetchone()[0] == 3


def test_placeholder_duplicates_excluded_and_smithsonian_creator_normalized() -> None:
    # 1. Placeholder SHA-256 (Sketchfab missing & MorphoSource blue-cube) + URL markers must NEVER group
    sk_ph1 = _make_cand(
        source="sketchfab",
        mid="a1",
        title="French Bulldog",
        creator="Alice",
        preview="https://media.sketchfab.com/thumbnails/4c57687b657445e1b46c83b35e494ad4/640.jpg",
    )
    sk_ph2 = _make_cand(
        source="sketchfab",
        mid="a2",
        title="Horse Skull",
        creator="Bob",
        preview="https://media.sketchfab.com/thumbnails/4c57687b657445e1b46c83b35e494ad4/640.jpg",
    )
    ms_ph1 = _make_cand(
        source="morphosource",
        mid="m1",
        title="Vertebra",
        creator="Carol",
        preview="https://www.morphosource.org/assets/work-ff055336041c3f7d310ad69109eda4a887b16ec501f35afc0a547c4adb97ee72.png",
    )
    ms_ph2 = _make_cand(
        source="morphosource",
        mid="m2",
        title="Skeleton",
        creator="Dave",
        preview="https://www.morphosource.org/assets/work-ff055336041c3f7d310ad69109eda4a887b16ec501f35afc0a547c4adb97ee72.png",
    )
    # 2. Genuine Smithsonian cross-repository duplicate ("The Smithsonian Institution" vs "Smithsonian Institution")
    si_sk = _make_cand(
        source="sketchfab",
        mid="6fc8b7bf",
        title="Diodon hystrix",
        creator="The Smithsonian Institution",
        url="https://sketchfab.com/3d-models/none-6fc8b7bf",
        preview="https://media.sketchfab.com/real_diodon.jpg",
    )
    si_3d = _make_cand(
        source="smithsonian_3d",
        mid="3d_package:e0bdb234",
        title="Diodon hystrix",
        creator="Smithsonian Institution",
        url="https://3d.si.edu/object/3d_package:e0bdb234",
        preview=None,
    )

    pmap = {
        sk_ph1.preview_image_url: PreviewCacheEntry(
            preview_url=sk_ph1.preview_image_url,  # type: ignore[arg-type]
            fetch_status="OK",
            image_sha256="4a39cc86fdf4727dbe74cc459491fac6fd2d75cb749545eeea7be0956bc7ba04",
            perceptual_hash="0f0f0f0f0f0f0f0f",
            fetched_at="2026-12-26T00:00:00Z",
        ),
        ms_ph1.preview_image_url: PreviewCacheEntry(
            preview_url=ms_ph1.preview_image_url,  # type: ignore[arg-type]
            fetch_status="OK",
            image_sha256="ff055336041c3f7d310ad69109eda4a887b16ec501f35afc0a547c4adb97ee72",
            perceptual_hash="080f733d191b0e48",
            fetched_at="2026-12-26T00:00:00Z",
        ),
    }

    groups = detect_cross_source_duplicates([sk_ph1, sk_ph2, ms_ph1, ms_ph2, si_sk, si_3d], preview_entries=pmap)
    assert len(groups) == 1
    assert groups[0].duplicate_status == "POSSIBLE_DUPLICATE"
    assert groups[0].match_basis == ["metadata_signature_title_creator"]
    assert set(groups[0].source_names) == {"sketchfab", "smithsonian_3d"}
    # Original creators preserved verbatim
    creators = {p["creator"] for p in groups[0].provenance}
    assert creators == {"The Smithsonian Institution", "Smithsonian Institution"}


def test_licensing_eligibility_enforces_manual_hold_and_provenance() -> None:
    # Downloadable status must NEVER allow UNKNOWN, STANDARD_LICENSE, EDITORIAL_RESTRICTED, or CC_BY_ND
    for lic in ("UNKNOWN", "STANDARD_LICENSE", "EDITORIAL_RESTRICTED", "CC_BY_ND", "NOT_APPLICABLE"):
        res = evaluate_license_eligibility(lic, "downloadable")  # type: ignore[arg-type]
        assert res["eligible_for_auto_download"] is False
        assert res["hold_for_manual_legal_review"] is True

    # Open/NC CC licenses when downloadable -> eligible_for_auto_download=True, with attribution checks
    res_ccby = evaluate_license_eligibility("CC_BY", "downloadable")
    assert res_ccby["eligible_for_auto_download"] is True
    assert res_ccby["requires_attribution"] is True
    assert evaluate_license_eligibility("CC_BY", "not_downloadable")["eligible_for_auto_download"] is False

    cand = _make_cand(lic="CC Attribution", creator="MarineLab")
    cand = cand.model_copy(update={"initial_match_signals": {"license_url": "https://creativecommons.org/licenses/by/4.0/"}})
    prov = build_provenance_metadata(cand, "CC_BY", "CC Attribution", "https://creativecommons.org/licenses/by/4.0/")
    assert prov["creator"] == "MarineLab"
    assert prov["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert "MarineLab" in prov["source_attribution"]


def test_production_exports_isolated_from_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import EXPORTS_DIR as PROD_EXPORTS

    prod_report = PROD_EXPORTS / "phase4_verification_report.json"
    before_bytes = prod_report.read_bytes() if prod_report.exists() else None

    monkeypatch.setattr("src.curation.verification_pipeline.EXPORTS_DIR", tmp_path)
    ident = _make_identity()
    cand = _make_cand()
    p2_path = tmp_path / "p2.json"
    p3_path = tmp_path / "p3.json"
    p2_path.write_text(json.dumps([ident.model_dump(by_alias=True)]), encoding="utf-8")
    p3_path.write_text(json.dumps([cand.model_dump()]), encoding="utf-8")

    st = CurationStore(db_path=tmp_path / "iso.sqlite")
    try:
        regenerate_phase4_exports_from_store(phase2_json=p2_path, phase3_candidates_json=p3_path, store=st, exports_dir=tmp_path)
    finally:
        st.close()

    assert (tmp_path / "phase4_verification_report.json").exists()
    after_bytes = prod_report.read_bytes() if prod_report.exists() else None
    assert after_bytes == before_bytes
