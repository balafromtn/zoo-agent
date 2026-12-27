"""Phase 5 pytest suite: mocked staged downloads, license gates, resume, trimesh & Blender validation."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zipfile

import httpx
import pytest
import trimesh

from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.downloaders import DownloadManager, SketchfabDownloadAdapter
from src.curation.downloaders.manager import _safe_extract_zip
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.pilot_selector import select_pilot_assets
from src.curation.stage5_pipeline import run_phase5_pilot
from src.curation.store import CurationStore
from src.curation.technical_validator import find_blender_executable, validate_staged_asset
from src.curation.verification_models import (
    CandidateVerificationRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)


def _sample_glb_bytes() -> bytes:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    return mesh.export(file_type="glb")


def _sample_cand(ref: str = "MUS-171", mid: str = "sf_u1", lic: str | None = "CC Attribution", dl: str = "downloadable") -> DiscoveredCandidate:
    return DiscoveredCandidate(
        candidate_id=make_candidate_id(ref, "sketchfab", mid),
        reference_id=ref,
        source_name="sketchfab",
        source_model_id=mid,
        model_title="Tiger Shark Specimen",
        creator="MarineLab",
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        preview_image_url="https://img.example/shark.jpg",
        license=lic,
        downloadable_status=dl,  # type: ignore[arg-type]
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used="Galeocerdo cuvier",
        discovery_timestamp="2026-12-26T00:00:00Z",
    )


def _sample_verif(
    cand: DiscoveredCandidate,
    vstatus: str = "VERIFIED_RELEVANT",
    mclass: str = "EXACT_SPECIES",
    lic_class: str = "CC_BY",
) -> CandidateVerificationRecord:
    ident = NormalizedSpecimenRecord(
        reference_id=cand.reference_id,
        original_name="TIGER SHARK",
        original_category="PISCES",
        scientific_name="Galeocerdo cuvier",
        accepted_scientific_name="Galeocerdo cuvier",
        taxonomic_rank="SPECIES",
        identity_type="zoological_species",
        asset_class="whole_organism",
        resolution_status="RESOLVED",
    )
    return CandidateVerificationRecord(
        candidate_id=cand.candidate_id,
        reference_id=cand.reference_id,
        source_name=cand.source_name,
        source_model_id=cand.source_model_id,
        model_title=cand.model_title,
        model_url=cand.model_url,
        downloadable_status=cand.downloadable_status,
        metadata_screening=screen_candidate_metadata(ident, cand),
        metadata_verification=SemanticVerificationResult(executed=True),
        visual_verification=VisualVerificationResult(executed=True, preview_available=True, preview_status="VERIFIED"),
        scientific_match_class=mclass,  # type: ignore[arg-type]
        confidence=0.95,
        verification_status=vstatus,  # type: ignore[arg-type]
        license_classification=lic_class,  # type: ignore[arg-type]
        original_license=cand.license,
        verification_timestamp="2026-12-26T00:00:00Z",
        model_name="qwen3.5:4b",
    )


@pytest.mark.asyncio
async def test_download_manager_blocks_unverified_and_ineligible_licenses(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "gate.sqlite")
    mgr = DownloadManager(store=store, staging_dir=tmp_path / "staging", adapters={})

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Blocked candidate must never trigger HTTP: {req.url}")

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
            for bad_lic in ("UNKNOWN", "STANDARD_LICENSE", "EDITORIAL_RESTRICTED", "CC_BY_ND", "NOT_APPLICABLE"):
                c = _sample_cand(mid=f"bad_{bad_lic}", lic=bad_lic)
                v = _sample_verif(c, vstatus="VERIFIED_RELEVANT", lic_class=bad_lic)
                rec = await mgr.download_candidate(client, c, v)
                assert rec.download_status == "BLOCKED_LICENSE"

            c_unv = _sample_cand(mid="unv_1", lic="CC Attribution")
            v_unv = _sample_verif(c_unv, vstatus="NEEDS_MANUAL_REVIEW", lic_class="CC_BY")
            rec_unv = await mgr.download_candidate(client, c_unv, v_unv)
            assert rec_unv.download_status == "BLOCKED_UNVERIFIED"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_streaming_download_resume_range_auth_and_idempotency(tmp_path: Path) -> None:
    glb = _sample_glb_bytes()
    expected_sha = hashlib.sha256(glb).hexdigest()
    dl_calls = {"meta": 0, "file": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "/v3/models/auth_fail/download" in str(req.url):
            return httpx.Response(403, text="Forbidden")
        if "/v3/models/ok_id/download" in str(req.url):
            dl_calls["meta"] += 1
            return httpx.Response(
                200,
                json={"glb": {"url": "https://cdn.example/ok_id.glb", "size": len(glb)}},
            )
        if str(req.url) == "https://cdn.example/ok_id.glb":
            dl_calls["file"] += 1
            rng = req.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=")[1].split("-")[0])
                return httpx.Response(206, content=glb[start:])
            return httpx.Response(200, content=glb)
        return httpx.Response(404)

    store = CurationStore(db_path=tmp_path / "dl.sqlite")
    staging = tmp_path / "staging"
    mgr = DownloadManager(
        store=store,
        staging_dir=staging,
        adapters={"sketchfab": SketchfabDownloadAdapter(token="test_tok", max_retries=2)},
    )
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c_auth = _sample_cand(mid="auth_fail")
            v_auth = _sample_verif(c_auth)
            r_auth = await mgr.download_candidate(client, c_auth, v_auth)
            assert r_auth.download_status == "FAILED_AUTH"

            c_ok = _sample_cand(mid="ok_id")
            v_ok = _sample_verif(c_ok)
            # Pre-seed partial .part file to test Range resume!
            cand_dir = mgr._candidate_dir(c_ok.reference_id, c_ok, c_ok.model_title)
            cand_dir.mkdir(parents=True, exist_ok=True)
            part_file = cand_dir / "tiger_shark_specimen_ok_id.glb.part"
            part_file.write_bytes(glb[:100])

            r1 = await mgr.download_candidate(client, c_ok, v_ok)
            assert r1.download_status == "DOWNLOADED"
            assert r1.sha256 == expected_sha
            assert r1.resumed_partial_bytes == 100
            assert Path(r1.local_path).is_relative_to(staging.resolve())  # type: ignore[arg-type]

            # Idempotent second run must SKIP without hitting network!
            calls_before = dict(dl_calls)
            r2 = await mgr.download_candidate(client, c_ok, v_ok)
            assert r2.download_status == "SKIPPED_EXISTING"
            assert dl_calls == calls_before
    finally:
        store.close()


def test_zip_slip_blocked_and_trimesh_and_blender_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(ValueError, match="zip-slip"):
        _safe_extract_zip(bad_zip, tmp_path / "out")

    # Corrupt GLB -> TECHNICAL_FAIL
    corrupt_glb = tmp_path / "corrupt.glb"
    corrupt_glb.write_bytes(b"NOT_A_VALID_GLB_FILE_AT_ALL" * 10)
    v_bad = validate_staged_asset(
        candidate_id="c_bad",
        reference_id="MUS-001",
        staged_file_path=corrupt_glb,
        inspected_mesh_path=corrupt_glb,
        preview_out_path=tmp_path / "bad.png",
        skip_blender=True,
    )
    assert v_bad.technical_status == "TECHNICAL_FAIL"
    assert v_bad.gltf_glb_valid is False

    # Valid GLB -> TECHNICAL_PASS with deterministic mocked Blender CLI report + preview
    good_glb = tmp_path / "good.glb"
    good_glb.write_bytes(_sample_glb_bytes())
    preview_png = tmp_path / "good_preview.png"
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"stub")

    def _fake_blender_run(cmd, env=None, capture_output=True, text=True, timeout=180):
        sep_idx = cmd.index("--")
        report_json_path = Path(cmd[sep_idx + 2])
        png_out_path = Path(cmd[sep_idx + 3])
        png_out_path.parent.mkdir(parents=True, exist_ok=True)
        png_out_path.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_PREVIEW")
        report_json_path.write_text(
            json.dumps(
                {
                    "blender_loaded": True,
                    "mesh_count": 1,
                    "scene_node_count": 1,
                    "vertex_count": 42,
                    "triangle_count": 80,
                    "material_count": 1,
                    "texture_count": 0,
                    "missing_textures_count": 0,
                }
            ),
            encoding="utf-8",
        )

        class _Proc:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Proc()

    monkeypatch.setattr("src.curation.technical_validator.subprocess.run", _fake_blender_run)
    v_good = validate_staged_asset(
        candidate_id="c_good",
        reference_id="MUS-001",
        staged_file_path=good_glb,
        inspected_mesh_path=good_glb,
        preview_out_path=preview_png,
        blender_exe=fake_blender,
        skip_blender=False,
    )
    assert v_good.file_integrity_ok is True
    assert v_good.trimesh_loaded is True
    assert v_good.vertex_count > 0
    assert v_good.triangle_count > 0
    assert v_good.technical_status == "TECHNICAL_PASS"
    assert v_good.blender_loaded is True
    assert preview_png.is_file()


def test_real_sqlite_pilot_selection_enforces_rules() -> None:
    store = CurationStore()
    try:
        entries, summary = select_pilot_assets(store=store)
    finally:
        store.close()
    assert len(entries) == 10
    assert len({(e.source_name, e.source_model_id) for e in entries}) == 10
    assert all(e.verification_status == "VERIFIED_RELEVANT" for e in entries)
    assert any(e.scientific_match_class == "REPRESENTATIVE" for e in entries)


@pytest.mark.asyncio
async def test_end_to_end_pilot_pipeline_isolated_from_production(tmp_path: Path) -> None:
    from src.config import EXPORTS_DIR, MODELS_3D_DIR

    before_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    prod_pilot_report = EXPORTS_DIR / "phase5_pilot_report.json"
    before_prod = prod_pilot_report.read_bytes() if prod_pilot_report.exists() else None

    glb = _sample_glb_bytes()
    cand = _sample_cand(ref="MUS-034", mid="m_rep", lic="CC0 Public Domain")
    ver = _sample_verif(cand, vstatus="VERIFIED_RELEVANT", mclass="REPRESENTATIVE", lic_class="CC0")
    ident = NormalizedSpecimenRecord(
        reference_id="MUS-034",
        original_name="BUTTERFLY (LIFE CYCLE)",
        original_category="ARTHROPODA",
        scientific_name="Papilionoidea",
        accepted_scientific_name="Papilionoidea",
        taxonomic_rank="ORDER",
        identity_type="zoological_higher_taxon",
        asset_class="educational_model",
        resolution_status="AMBIGUOUS",
    )

    p2_path = tmp_path / "p2.json"
    p3_path = tmp_path / "p3.json"
    p2_path.write_text(json.dumps([ident.model_dump(by_alias=True)]), encoding="utf-8")
    p3_path.write_text(json.dumps([cand.model_dump()]), encoding="utf-8")

    db_path = tmp_path / "p5.sqlite"
    store = CurationStore(db_path=db_path)
    store.save_verification_batch("MUS-034", [ver])

    def handler(req: httpx.Request) -> httpx.Response:
        if "/download" in str(req.url):
            return httpx.Response(200, json={"glb": {"url": "https://cdn.example/m_rep.glb", "size": len(glb)}})
        if str(req.url) == "https://cdn.example/m_rep.glb":
            return httpx.Response(200, content=glb)
        return httpx.Response(404)

    staging = tmp_path / "staging"
    exports = tmp_path / "exports"
    try:
        rep = await run_phase5_pilot(
            phase2_json=p2_path,
            phase3_json=p3_path,
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            picks=[("MUS-034", "sketchfab", "m_rep", "representative_higher_taxon", "test")],
            download_adapters={"sketchfab": SketchfabDownloadAdapter(token="tok")},
            http_transport=httpx.MockTransport(handler),
            skip_blender_in_test=True,
        )
        assert rep["download_status_counts"] == {"DOWNLOADED": 1}
        assert rep["assets"][0]["scientific_match_class"] == "REPRESENTATIVE"
        assert rep["assets"][0]["manual_museum_approval"] == "PENDING_CURATOR_REVIEW"
        assert (exports / "phase5_pilot_report.json").is_file()
        assert (exports / "phase5_pilot_manifest.csv").is_file()
        assert (exports / "phase5_pilot_validation.csv").is_file()
        assert (exports / "phase5_pilot_review.md").is_file()

        # Re-run idempotency
        rep2 = await run_phase5_pilot(
            phase2_json=p2_path,
            phase3_json=p3_path,
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            picks=[("MUS-034", "sketchfab", "m_rep", "representative_higher_taxon", "test")],
            download_adapters={"sketchfab": SketchfabDownloadAdapter(token="tok")},
            http_transport=httpx.MockTransport(handler),
            skip_blender_in_test=True,
        )
        assert rep2["download_status_counts"] == {"SKIPPED_EXISTING": 1}
    finally:
        store.close()

    after_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    assert after_models == before_models
    after_prod = prod_pilot_report.read_bytes() if prod_pilot_report.exists() else None
    assert after_prod == before_prod
