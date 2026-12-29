"""Stage B regression tests: persistent LLM cache, checkpoints, structured schema & retry safety."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3

import httpx
import pytest

from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.models import NormalizedSpecimenRecord
from src.curation.semantic_verifier import SemanticLLMOutput
from src.curation.store import CurationStore
from src.curation.verification_pipeline import run_phase4_verification
from src.llm_client import (
    PermanentLLMError,
    check_ollama_health,
    get_ollama_semaphore,
    query_ollama_json,
)


def _ident(ref_id: str, orig: str, target: str | None = None) -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref_id,
        original_name=orig,
        original_category="ANATOMICAL",
        asset_type="Model",
        scrape_target="3D model candidate",
        search_reference=orig.lower(),
        routing_action="identity_resolution",
        normalized_common_name=orig.lower(),
        scientific_name="Homo sapiens" if "HUMAN" in orig else None,
        accepted_scientific_name="Homo sapiens" if "HUMAN" in orig else None,
        taxonomic_rank="SPECIES" if "HUMAN" in orig else None,
        anatomical_target=target,
        asset_class="anatomical_organ" if target else "whole_organism",
        identity_type="human_anatomy" if "HUMAN" in orig else "zoological_higher_taxon",
        search_queries=[orig.lower()],
        resolution_status="RESOLVED",
        identity_confidence=0.95,
    )


def _cand(ref_id: str, mid: str, title: str, preview: str | None = None) -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref_id, "sketchfab", mid),
        reference_id=ref_id,
        source_name="sketchfab",
        source_model_id=mid,
        model_title=title,
        model_description="Verified anatomical specimen model.",
        creator="MuseumLab",
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url=preview,
        license="CC Attribution",
        downloadable_status="downloadable",
        source_category="Science & Technology",
        source_tags=["anatomy", "3d"],
        identity_type="human_anatomy",
        asset_class="anatomical_organ",
        query_used=title.lower(),
        discovery_timestamp="2026-12-29T00:00:00+00:00",
        metadata_completeness=0.9,
        candidate_status="RETAINED_FOR_VERIFICATION",
    )


def _valid_sem_json(conf: float = 0.91) -> dict:
    return {
        "organism_match": "EXACT",
        "taxonomic_specificity": "EXACT_SPECIES",
        "anatomy_match": "EXACT",
        "depicts_entire_body_without_requested_organ": False,
        "is_genuine_3d_anatomical_model": True,
        "is_decorative_or_entertainment": False,
        "has_misleading_metadata": False,
        "confidence": conf,
        "evidence": ["Anatomical human heart present"],
        "concerns": [],
        "reasoning": "Exact anatomical match.",
    }


@pytest.mark.asyncio
async def test_llm_cache_hit_miss_and_invalidation(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "cache.sqlite")
    calls = {"count": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

    stats = {"hits": 0, "misses": 0}
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            # 1. Cache miss -> invokes Ollama once & stores row
            r1 = await query_ollama_json(
                client,
                prompt="Evaluate heart model v1",
                system_prompt="curator",
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v2",
                model_version="v1",
                cache_stats=stats,
            )
            assert calls["count"] == 1
            assert stats == {"hits": 0, "misses": 1}
            assert r1["organism_match"] == "EXACT"

            # 2. Identical prompt/params/model -> Cache hit, 0 HTTP calls
            r2 = await query_ollama_json(
                client,
                prompt="Evaluate heart model v1",
                system_prompt="curator",
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v2",
                model_version="v1",
                cache_stats=stats,
            )
            assert calls["count"] == 1
            assert stats == {"hits": 1, "misses": 1}
            assert r2 == r1

            # 3. Changing prompt_version invalidates cache -> fresh HTTP call
            await query_ollama_json(
                client,
                prompt="Evaluate heart model v1",
                system_prompt="curator",
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v3",
                model_version="v1",
                cache_stats=stats,
            )
            assert calls["count"] == 2
            assert stats["misses"] == 2

            # 4. Changing model_version invalidates cache -> fresh HTTP call
            await query_ollama_json(
                client,
                prompt="Evaluate heart model v1",
                system_prompt="curator",
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v2",
                model_version="v2",
                cache_stats=stats,
            )
            assert calls["count"] == 3

            # 5. Changing image_hashes invalidates vision cache cleanly
            await query_ollama_json(
                client,
                prompt="Inspect image",
                images_b64=["abc"],
                image_hashes=["hash_a"],
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v2",
                model_version="v1",
                cache_stats=stats,
            )
            await query_ollama_json(
                client,
                prompt="Inspect image",
                images_b64=["abc"],
                image_hashes=["hash_b"],
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
                prompt_version="semantic_v2",
                model_version="v1",
                cache_stats=stats,
            )
            assert calls["count"] == 5

        db_stats = store.llm_cache_stats()
        assert db_stats["total_entries"] == 5
        assert db_stats["total_hits"] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_invalid_structured_outputs_rejected_and_never_cached(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "invalid.sqlite")
    mode = {"type": "bad_enum"}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        # Verify JSON Schema dict was sent cleanly
        assert isinstance(body["format"], dict)
        if mode["type"] == "bad_enum":
            bad = _valid_sem_json()
            bad["organism_match"] = "NOT_AN_ENUM"
            return httpx.Response(200, json={"message": {"content": json.dumps(bad)}})
        if mode["type"] == "missing_field":
            return httpx.Response(200, json={"message": {"content": '{"organism_match": "EXACT"}'}})
        return httpx.Response(200, json={"message": {"content": "totally not json"}})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for err_mode in ("bad_enum", "missing_field", "malformed"):
                mode["type"] = err_mode
                with pytest.raises(RuntimeError, match="Ollama JSON query failed"):
                    await query_ollama_json(
                        client,
                        prompt=f"test_{err_mode}",
                        response_model=SemanticLLMOutput,
                        store=store,
                        cache_task="phase4_semantic",
                        max_retries=2,
                    )
        assert store.llm_cache_stats()["total_entries"] == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_schema_http_400_fallback_and_permanent_401_no_retry(tmp_path: Path) -> None:
    seen_formats: list = []

    def handler_fallback(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_formats.append(type(body["format"]).__name__)
        if isinstance(body["format"], dict):
            return httpx.Response(400, text="schema format unsupported")
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fallback)) as client:
        res = await query_ollama_json(
            client,
            prompt="fallback test",
            response_model=SemanticLLMOutput,
            max_retries=2,
        )
        assert res["organism_match"] == "EXACT"
    assert seen_formats == ["dict", "str"]

    perm_calls = {"n": 0}

    def handler_401(req: httpx.Request) -> httpx.Response:
        perm_calls["n"] += 1
        return httpx.Response(401, text="Unauthorized")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_401)) as client:
        with pytest.raises(PermanentLLMError):
            await query_ollama_json(client, prompt="auth fail", max_retries=3)
    assert perm_calls["n"] == 1


@pytest.mark.asyncio
async def test_retry_sleeps_outside_semaphore(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    sem = get_ollama_semaphore()

    async def fake_sleep(seconds: float) -> None:
        events.append(f"sleep_locked={sem.locked()}")

    monkeypatch.setattr("src.llm_client.asyncio.sleep", fake_sleep)

    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await query_ollama_json(client, prompt="retry lock test", max_retries=2)
    assert out == {"ok": True}
    assert events == ["sleep_locked=False"]


def test_semaphore_safe_across_separate_event_loops() -> None:
    async def check_loop() -> int:
        sem = get_ollama_semaphore()
        async with sem:
            assert sem.locked()
        return id(sem)

    id1 = asyncio.run(check_loop())
    id2 = asyncio.run(check_loop())
    assert id1 > 0 and id2 > 0


@pytest.mark.asyncio
async def test_candidate_checkpoints_resume_incomplete_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_exports = tmp_path / "exports"
    test_previews = tmp_path / "previews"
    monkeypatch.setattr("src.curation.verification_pipeline.EXPORTS_DIR", test_exports)

    from io import BytesIO
    from PIL import Image
    from src.curation.quality_assessor import run_qwen_multiview_quality_check
    from src.curation.quality_models import GeometryQualityMetrics

    ident = _ident("MUS-313", "HUMAN HEART", target="heart")
    c1 = _cand("MUS-313", "m1", "Human Heart Anatomical Model 1", preview="https://img.example/h1.png")
    c2 = _cand("MUS-313", "m2", "Human Heart Anatomical Model 2", preview="https://img.example/h2.png")

    buf = BytesIO()
    Image.new("RGB", (64, 64), (160, 40, 40)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    p2_path = tmp_path / "p2.json"
    p3_path = tmp_path / "p3.json"
    p2_path.write_text(json.dumps([ident.model_dump(by_alias=True)]), encoding="utf-8")
    p3_path.write_text(json.dumps([c1.model_dump(), c2.model_dump()]), encoding="utf-8")

    db_path = tmp_path / "ckpt.sqlite"
    store = CurationStore(db_path=db_path)

    # First simulated interrupted run: c1 completes Stage B + Stage C, c2 fails Stage B (500),
    # and we delete verification_runs to simulate crash before reference-level commit.
    calls = {"c1_b": 0, "c1_c": 0, "c2_b": 0}

    def http_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=png_bytes)

    def handler_partial(req: httpx.Request) -> httpx.Response:
        user_msg = json.loads(req.content.decode("utf-8"))["messages"][-1]
        prompt = user_msg["content"]
        if "Model 1" in prompt:
            if user_msg.get("images"):
                calls["c1_c"] += 1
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
                                    "visible_subject": "human heart",
                                    "visible_anatomy": "heart",
                                    "matches_requested_organism": True,
                                    "matches_requested_anatomy": True,
                                    "preview_sufficient_evidence": True,
                                    "confidence": 0.92,
                                    "evidence": ["Heart model visible"],
                                    "concerns": [],
                                    "reasoning": "Clean 3D heart model.",
                                }
                            )
                        }
                    },
                )
            calls["c1_b"] += 1
            return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})
        calls["c2_b"] += 1
        return httpx.Response(500, text="temporary outage")

    try:
        await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(handler_partial),
        )
        assert calls == {"c1_b": 1, "c1_c": 1, "c2_b": 2}
        # Reference must NOT be marked complete in verification_runs while c2 failed!
        assert "MUS-313" not in store.verified_reference_ids()
        ckpts_b = store.get_checkpoints_for_reference("MUS-313", stage="stage_b_semantic")
        ckpts_c = store.get_checkpoints_for_reference("MUS-313", stage="stage_c_visual")
        assert ckpts_b[(c1.candidate_id, "stage_b_semantic")]["status"] == "COMPLETED"
        assert ckpts_c[(c1.candidate_id, "stage_c_visual")]["status"] == "COMPLETED"
        assert ckpts_b[(c2.candidate_id, "stage_b_semantic")]["status"] == "FAILED"

        # Normal resumed run WITHOUT manual DB deletion or --refresh:
        # c1 Stage B and Stage C MUST be skipped via checkpoint (0 new calls)!
        calls_resume = {"c1_b": 0, "c1_c": 0, "c2_b": 0, "c2_c": 0}

        def handler_resume(req: httpx.Request) -> httpx.Response:
            user_msg = json.loads(req.content.decode("utf-8"))["messages"][-1]
            prompt = user_msg["content"]
            if "Model 1" in prompt:
                calls_resume["c1_c" if user_msg.get("images") else "c1_b"] += 1
            else:
                if user_msg.get("images"):
                    calls_resume["c2_c"] += 1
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
                                        "visible_subject": "human heart",
                                        "visible_anatomy": "heart",
                                        "matches_requested_organism": True,
                                        "matches_requested_anatomy": True,
                                        "preview_sufficient_evidence": True,
                                        "confidence": 0.91,
                                        "evidence": ["Heart model visible"],
                                        "concerns": [],
                                        "reasoning": "Clean 3D heart model.",
                                    }
                                )
                            }
                        },
                    )
                calls_resume["c2_b"] += 1
            return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

        rep2 = await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(handler_resume),
        )
        assert calls_resume == {"c1_b": 0, "c1_c": 0, "c2_b": 1, "c2_c": 1}
        assert rep2["checkpoint_stats"]["stage_b_reused"] == 1
        assert rep2["checkpoint_stats"]["stage_c_reused"] == 1
        assert rep2["checkpoint_stats"]["stage_b_saved"] == 1
        assert rep2["checkpoint_stats"]["stage_c_saved"] == 1
        assert "MUS-313" in store.verified_reference_ids()

        # Legacy DB compatibility: if an older run inserted MUS-313 in verification_runs
        # despite a FAILED checkpoint for an uncached prompt change, verified_reference_ids()
        # must STILL treat it as incomplete and retry c2 cleanly without re-calling c1!
        with store._conn:
            store._conn.execute("DELETE FROM llm_response_cache")
        store.save_candidate_checkpoint(
            c2.candidate_id,
            stage="stage_b_semantic",
            reference_id="MUS-313",
            status="FAILED",
            input_fingerprint="legacy_fp",
            payload={"executed": False, "error": "legacy failure"},
        )
        assert "MUS-313" not in store.verified_reference_ids()
        # Next run after recovery retries c2 cleanly and restores verified_reference_ids()!
        calls_legacy = {"c1": 0, "c2": 0}

        def handler_legacy(req: httpx.Request) -> httpx.Response:
            prompt = json.loads(req.content.decode("utf-8"))["messages"][-1]["content"]
            if "Model 1" in prompt:
                calls_legacy["c1"] += 1
            else:
                calls_legacy["c2"] += 1
            return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

        await run_phase4_verification(
            phase2_json=p2_path,
            phase3_candidates_json=p3_path,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            http_transport=httpx.MockTransport(http_handler),
            ollama_transport=httpx.MockTransport(handler_legacy),
        )
        assert calls_legacy["c1"] == 0
        assert calls_legacy["c2"] == 1
        assert "MUS-313" in store.verified_reference_ids()

        # Verify quality_assessor transmits in-memory JPEG q=90 cleanly + hits cache on 2nd call
        strip_png = tmp_path / "strip_2x2.png"
        strip_png.write_bytes(png_bytes)
        q_calls = {"n": 0, "jpeg_header": False}

        def q_handler(req: httpx.Request) -> httpx.Response:
            import base64
            q_calls["n"] += 1
            b64 = json.loads(req.content.decode("utf-8"))["messages"][-1]["images"][0]
            q_calls["jpeg_header"] = base64.b64decode(b64).startswith(b"\xff\xd8\xff")
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "visible_object": "heart",
                                "is_recognizable": True,
                                "is_genuinely_3d": True,
                                "consistent_with_requested_specimen": True,
                                "anatomical_parts_distinguishable": True,
                                "suitable_for_educational_exploration": True,
                                "visual_defects": [],
                                "labels_already_present": False,
                                "organism_match": "EXACT",
                                "anatomy_match": "EXACT",
                                "suggested_visual_rating": "GOOD",
                                "confidence": 0.9,
                                "evidence": ["Clear chambers"],
                                "reasons": ["Volumetric heart"],
                            }
                        )
                    }
                },
            )

        q_stats = {"hits": 0, "misses": 0}
        async with httpx.AsyncClient(transport=httpx.MockTransport(q_handler)) as q_client:
            geom = GeometryQualityMetrics(obb_dimensions=[1.0, 1.0, 1.0], obb_flatness_min_max_ratio=0.8)
            r_q1 = await run_qwen_multiview_quality_check(
                q_client, strip_png, ident, c1, geom, store=store, cache_stats=q_stats
            )
            r_q2 = await run_qwen_multiview_quality_check(
                q_client, strip_png, ident, c1, geom, store=store, cache_stats=q_stats
            )
        assert r_q1.executed and r_q2.executed
        assert q_calls == {"n": 1, "jpeg_header": True}
        assert q_stats == {"hits": 1, "misses": 1}
        assert strip_png.read_bytes() == png_bytes  # Disk composite PNG remains lossless PNG!
    finally:
        store.close()


def test_sqlite_migration_idempotency_and_data_preservation(tmp_path: Path) -> None:
    db_path = tmp_path / "migrate.sqlite"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE enrichment_cache (canonical_key TEXT PRIMARY KEY, status TEXT, payload_json TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO enrichment_cache VALUES ('aurelia', 'OK', '{}', '2026-01-01')")

    s1 = CurationStore(db_path=db_path)
    t1 = s1.list_tables()
    s1.save_llm_cache(
        "k1",
        task_type="phase4_semantic",
        model_name="qwen3.5:4b",
        model_version="v1",
        prompt_version="semantic_v2",
        input_hash="ih",
        params_hash="ph",
        response={"ok": True},
    )
    s1.close()

    # Re-opening CurationStore runs _init_schema() again idempotently
    s2 = CurationStore(db_path=db_path)
    try:
        t2 = s2.list_tables()
        assert t1 == t2
        assert "llm_response_cache" in t2
        assert "candidate_verification_checkpoints" in t2
        assert s2.get_llm_cache("k1") == {"ok": True}
        with sqlite3.connect(str(db_path)) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn.execute("SELECT COUNT(*) FROM enrichment_cache").fetchone()[0] == 1
    finally:
        s2.close()


@pytest.mark.asyncio
async def test_schema_rejection_max_retries_one_and_fallback_failure() -> None:
    # 1. With max_retries=1, HTTP 400 schema rejection must succeed via format='json' in the SAME attempt
    seen_formats: list[str] = []

    def handler_ok(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_formats.append(type(body["format"]).__name__)
        if isinstance(body["format"], dict):
            return httpx.Response(400, text="schema not supported")
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_ok)) as client:
        out = await query_ollama_json(
            client,
            prompt="max_retries_1 schema fallback",
            response_model=SemanticLLMOutput,
            max_retries=1,
        )
    assert out["organism_match"] == "EXACT"
    assert seen_formats == ["dict", "str"]

    # 2. HTTP 400 schema rejection followed by fallback 503 must raise RuntimeError with real last_error (not None)
    def handler_fail_503(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if isinstance(body["format"], dict):
            return httpx.Response(422, text="schema unsupported")
        return httpx.Response(503, text="model overloaded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fail_503)) as client:
        with pytest.raises(RuntimeError, match="503 Service Unavailable"):
            await query_ollama_json(
                client,
                prompt="fallback 503 failure",
                response_model=SemanticLLMOutput,
                max_retries=1,
            )

    # 3. HTTP 400 schema rejection followed by permanent 401 aborts with PermanentLLMError
    def handler_fail_401(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if isinstance(body["format"], dict):
            return httpx.Response(400, text="schema unsupported")
        return httpx.Response(401, text="forbidden")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fail_401)) as client:
        with pytest.raises(PermanentLLMError):
            await query_ollama_json(
                client,
                prompt="fallback 401 permanent",
                response_model=SemanticLLMOutput,
                max_retries=2,
            )


@pytest.mark.asyncio
async def test_refresh_bypasses_cache_without_deleting_unrelated_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = CurationStore(db_path=tmp_path / "refresh.sqlite")
    # Seed an unrelated cached entry
    store.save_llm_cache(
        "unrelated_key_001",
        task_type="phase4_semantic",
        model_name="qwen3.5:4b",
        model_version="v1",
        prompt_version="semantic_v2",
        input_hash="ih_unrel",
        params_hash="ph_unrel",
        response=_valid_sem_json(0.75),
    )

    test_exports = tmp_path / "exports"
    test_previews = tmp_path / "previews"
    monkeypatch.setattr("src.curation.verification_pipeline.EXPORTS_DIR", test_exports)
    ident = _ident("MUS-313", "HUMAN HEART", target="heart")
    cand = _cand("MUS-313", "m1", "Human Heart Model")
    p2 = tmp_path / "p2.json"
    p3 = tmp_path / "p3.json"
    p2.write_text(json.dumps([ident.model_dump(by_alias=True)]), encoding="utf-8")
    p3.write_text(json.dumps([cand.model_dump()]), encoding="utf-8")

    round_num = {"v": 1, "calls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        round_num["calls"] += 1
        conf = 0.82 if round_num["v"] == 1 else 0.96
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json(conf))}})

    try:
        r1 = await run_phase4_verification(
            phase2_json=p2,
            phase3_candidates_json=p3,
            store=store,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            ollama_transport=httpx.MockTransport(handler),
        )
        assert round_num["calls"] == 1
        assert r1["llm_cache_stats"]["misses"] == 1

        # Refresh=True must bypass existing LLM cache without deleting unrelated rows
        round_num["v"] = 2
        r2 = await run_phase4_verification(
            phase2_json=p2,
            phase3_candidates_json=p3,
            store=store,
            refresh=True,
            exports_dir=test_exports,
            preview_cache_dir=test_previews,
            ollama_transport=httpx.MockTransport(handler),
        )
        assert round_num["calls"] == 2
        assert r2["llm_cache_stats"]["hits"] == 0
        assert store.peek_llm_cache_record("unrelated_key_001") is not None
        verifs = store.all_verifications()
        assert len(verifs) == 1
        assert verifs[0].metadata_verification.confidence == 0.96
    finally:
        store.close()


@pytest.mark.asyncio
async def test_ollama_digest_resolution_override_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.config as cfg

    monkeypatch.setattr(cfg, "_RESOLVED_OLLAMA_MODEL", "")
    monkeypatch.setattr(cfg, "_RESOLVED_OLLAMA_DIGEST", "")
    monkeypatch.setattr(cfg, "OLLAMA_MODEL_VERSION_OVERRIDE", "")

    # 1. Offline fallback identifies unverified tag clearly
    assert cfg.get_effective_ollama_model_version() == f"unverified-tag:{cfg.OLLAMA_MODEL}"

    # 2. Live /api/tags digest resolution updates cache identity once during health check
    tags_calls = {"n": 0}

    def handler_digest(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            tags_calls["n"] += 1
            return httpx.Response(
                200,
                json={"models": [{"name": cfg.OLLAMA_MODEL, "digest": "sha256:abcdef1234567890deadbeef"}]},
            )
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json())}})

    store = CurationStore(db_path=tmp_path / "digest.sqlite")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_digest)) as client:
            ok = await check_ollama_health(client)
            assert ok is True
            assert cfg.get_effective_ollama_model_version() == f"{cfg.OLLAMA_MODEL}@sha256:abcdef123"
            # Performing inference does NOT re-query /api/tags!
            await query_ollama_json(
                client,
                prompt="digest cache key test",
                response_model=SemanticLLMOutput,
                store=store,
                cache_task="phase4_semantic",
            )
        assert tags_calls["n"] == 1

        # 3. Explicit environment override wins over digest cleanly
        monkeypatch.setattr(cfg, "OLLAMA_MODEL_VERSION_OVERRIDE", "pinned-env-v42")
        assert cfg.get_effective_ollama_model_version() == "pinned-env-v42"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_semantic_output_strict_required_boolean_fields(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "strict_sem.sqlite")
    payload = _valid_sem_json()
    del payload["is_decorative_or_entertainment"]  # Missing required boolean classification

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": json.dumps(payload)}})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(RuntimeError, match="Ollama JSON query failed"):
                await query_ollama_json(
                    client,
                    prompt="missing bool test",
                    response_model=SemanticLLMOutput,
                    store=store,
                    cache_task="phase4_semantic",
                    max_retries=2,
                )
        assert store.llm_cache_stats()["total_entries"] == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cache_invalidation_params_prompt_and_corrupt_recovery(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "params_prompt.sqlite")
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"message": {"content": json.dumps(_valid_sem_json(0.85))}})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await query_ollama_json(
                client, prompt="prompt A", temperature=0.1, num_predict=256,
                response_model=SemanticLLMOutput, store=store, cache_task="phase4_semantic",
            )
            # Prompt text change -> miss
            await query_ollama_json(
                client, prompt="prompt B", temperature=0.1, num_predict=256,
                response_model=SemanticLLMOutput, store=store, cache_task="phase4_semantic",
            )
            # Sampling param change (temperature) -> miss
            await query_ollama_json(
                client, prompt="prompt A", temperature=0.35, num_predict=256,
                response_model=SemanticLLMOutput, store=store, cache_task="phase4_semantic",
            )
            # Max tokens param change (num_predict) -> miss
            await query_ollama_json(
                client, prompt="prompt A", temperature=0.1, num_predict=512,
                response_model=SemanticLLMOutput, store=store, cache_task="phase4_semantic",
            )
            assert calls["n"] == 4

            # Corrupt an existing SQLite cache payload -> must fall back cleanly to live inference and heal cache
            with store._conn:
                store._conn.execute("UPDATE llm_response_cache SET response_json = '{corrupt_json' WHERE input_hash IN (SELECT input_hash FROM llm_response_cache LIMIT 1)")
            res = await query_ollama_json(
                client, prompt="prompt B", temperature=0.1, num_predict=256,
                response_model=SemanticLLMOutput, store=store, cache_task="phase4_semantic",
            )
            assert res["organism_match"] == "EXACT"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_stage6_quality_pipeline_cache_reuse(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    import trimesh
    from src.curation.stage5_models import DownloadAttemptRecord, TechnicalValidationResult
    from src.curation.stage6_1_pipeline import run_phase6_1_reassessment
    from src.curation.stage6_models import BatchSelectionEntry
    from src.curation.verification_models import (
        CandidateVerificationRecord,
        MetadataScreeningResult,
        SemanticVerificationResult,
        VisualVerificationResult,
    )

    staging = tmp_path / "batch_001"
    exports1 = tmp_path / "exports1"
    exports2 = tmp_path / "exports2"
    staging.mkdir(parents=True)
    ident = _ident("MUS-313", "HUMAN HEART", target="heart")
    cand = _cand("MUS-313", "m1", "Human Heart Specimen")
    verif = CandidateVerificationRecord(
        candidate_id=cand.candidate_id, reference_id="MUS-313", source_name="sketchfab",
        source_model_id="m1", model_title=cand.model_title, model_url=cand.model_url,
        downloadable_status="downloadable",
        metadata_screening=MetadataScreeningResult(screening_tier="STRONG_MATCH", deterministic_score=0.95),
        metadata_verification=SemanticVerificationResult(executed=True, confidence=0.95),
        visual_verification=VisualVerificationResult(executed=True, preview_status="VERIFIED", confidence=0.95),
        scientific_match_class="EXACT_SPECIES", confidence=0.95, verification_status="VERIFIED_RELEVANT",
        license_classification="CC_BY", verification_timestamp="now", model_name="qwen3.5:4b",
    )
    glb = staging / "heart.glb"
    trimesh.creation.icosphere(subdivisions=2, radius=1.0).export(glb, file_type="glb")
    mv_dir = staging / "multiviews" / "MUS-313_m1"
    mv_dir.mkdir(parents=True)
    for v in ("three_quarter", "front", "side", "rear", "close_up"):
        arr = np.full((64, 64, 3), (51, 56, 64), dtype=np.uint8)
        arr[12:52, 12:52] = (170, 80, 80)
        Image.fromarray(arr).save(mv_dir / f"{v}.png", format="PNG")

    sel_manifest = {
        "batch_id": "batch_001",
        "assets": [
            BatchSelectionEntry(
                batch_id="batch_001", batch_slot=1, selection_priority_tier="P1_EXACT_SPECIES",
                selection_reason="test", reference_id="MUS-313", item_name="HUMAN HEART",
                identity_type="human_anatomy", anatomical_target="heart", candidate_id=cand.candidate_id,
                source_name="sketchfab", source_model_id="m1", model_title=cand.model_title,
                creator="Lab", model_url=cand.model_url, organism_match="EXACT",
                anatomy_match="EXACT", scientific_match_class="EXACT_SPECIES",
                specimen_presentation_label="EXACT_SPECIES_SPECIMEN", verification_status="VERIFIED_RELEVANT",
                verification_confidence=0.95, license_classification="CC_BY", downloadable_status="downloadable",
            ).model_dump()
        ],
    }
    (staging / "phase6_batch_001_selection_manifest.json").write_text(json.dumps(sel_manifest), encoding="utf-8")

    store = CurationStore(db_path=tmp_path / "stage6_cache.sqlite")
    store.upsert_identities([ident])
    store.save_discovery_batch("MUS-313", ["sketchfab"], [cand], [])
    store.save_verification_batch("MUS-313", [verif])
    store.save_download_attempt(
        DownloadAttemptRecord(
            candidate_id=cand.candidate_id, reference_id="MUS-313", source_name="sketchfab",
            source_model_id="m1", download_status="DOWNLOADED", local_path=str(glb),
            extracted_mesh_path=str(glb), downloaded_at="now",
        )
    )
    store.save_technical_validation(
        TechnicalValidationResult(
            candidate_id=cand.candidate_id, reference_id="MUS-313", triangle_count=5000,
            material_count=1, texture_count=1, technical_status="TECHNICAL_PASS",
            blender_version="5.3.1", validated_at="now",
        )
    )

    ollama_calls = {"n": 0}

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        ollama_calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "visible_object": "heart", "is_recognizable": True, "is_genuinely_3d": True,
                            "consistent_with_requested_specimen": True, "anatomical_parts_distinguishable": True,
                            "suitable_for_educational_exploration": True, "visual_defects": [],
                            "labels_already_present": False, "organism_match": "EXACT", "anatomy_match": "EXACT",
                            "suggested_visual_rating": "GOOD", "confidence": 0.92,
                            "evidence": ["Volumetric heart"], "reasons": ["Good educational quality"],
                        }
                    )
                }
            },
        )

    try:
        await run_phase6_1_reassessment(
            batch_id="batch_001", store=store, staging_dir=staging, exports_dir=exports1,
            ollama_transport=httpx.MockTransport(ollama_handler), skip_blender_in_test=True,
        )
        assert ollama_calls["n"] == 1
        # Second full pipeline pass MUST hit persistent llm_response_cache (0 new Ollama calls)!
        await run_phase6_1_reassessment(
            batch_id="batch_001", store=store, staging_dir=staging, exports_dir=exports2,
            ollama_transport=httpx.MockTransport(ollama_handler), skip_blender_in_test=True,
        )
        assert ollama_calls["n"] == 1
        assert store.llm_cache_stats()["total_hits"] == 1
    finally:
        store.close()
