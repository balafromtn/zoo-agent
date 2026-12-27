"""Phase 6 pytest suite: curator approvals, reconciliation, batch selection, contact sheet & idempotency."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
from PIL import Image
import pytest
import trimesh

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.batch_selector import (
    classify_presentation_label,
    reconcile_eligible_pool,
    record_phase5_pilot_approvals,
    select_expansion_batch,
)
from src.curation.discovery_models import DiscoveredCandidate, make_candidate_id
from src.curation.downloaders import SketchfabDownloadAdapter
from src.curation.metadata_screener import screen_candidate_metadata
from src.curation.models import NormalizedSpecimenRecord
from src.curation.stage5_models import DownloadAttemptRecord
from src.curation.stage6_pipeline import run_phase6_batch
from src.curation.store import CurationStore
from src.curation.verification_models import (
    CandidateVerificationRecord,
    DuplicateGroupRecord,
    SemanticVerificationResult,
    VisualVerificationResult,
)


def _sample_glb_bytes() -> bytes:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    return mesh.export(file_type="glb")


def _sample_ident(ref: str, name: str, itype: str = "zoological_species", anat: str | None = None, acls: str = "whole_organism") -> NormalizedSpecimenRecord:
    return NormalizedSpecimenRecord(
        reference_id=ref,
        original_name=name,
        original_category="CHORDATA",
        scientific_name=name.title(),
        accepted_scientific_name=name.title(),
        taxonomic_rank="SPECIES",
        identity_type=itype,
        anatomical_target=anat,
        asset_class=acls,
        resolution_status="RESOLVED",
    )


def _sample_cand(ref: str, mid: str, title: str, creator: str = "MuseumLab", dl: str = "downloadable", lic: str = "CC Attribution", verts: int = 120000) -> DiscoveredCandidate:
    cid = make_candidate_id(ref, "sketchfab", mid)
    return DiscoveredCandidate(
        candidate_id=cid,
        reference_id=ref,
        source_name="sketchfab",
        source_model_id=mid,
        model_title=title,
        creator=creator,
        model_url=f"https://sketchfab.com/3d-models/{mid}",
        license=lic,
        downloadable_status=dl,
        identity_type="zoological_species",
        asset_class="whole_organism",
        query_used=title.lower(),
        discovery_timestamp="2026-12-26T00:00:00+00:00",
        initial_match_signals={"vertex_count": verts, "face_count": verts * 2},
    )


def _sample_verif(
    cand: DiscoveredCandidate,
    vstatus: str = "VERIFIED_RELEVANT",
    mclass: str = "EXACT_SPECIES",
    lic_class: str = "CC_BY",
    org: str = "EXACT",
    anat: str = "EXACT",
    conf: float = 0.94,
) -> CandidateVerificationRecord:
    return CandidateVerificationRecord(
        candidate_id=cand.candidate_id,
        reference_id=cand.reference_id,
        source_name=cand.source_name,
        source_model_id=cand.source_model_id,
        model_title=cand.model_title,
        model_url=cand.model_url,
        downloadable_status=cand.downloadable_status,
        metadata_screening=screen_candidate_metadata(
            _sample_ident(cand.reference_id, cand.model_title), cand
        ),
        metadata_verification=SemanticVerificationResult(executed=True, confidence=conf),
        visual_verification=VisualVerificationResult(executed=True, confidence=conf),
        organism_match=org,  # type: ignore[arg-type]
        anatomy_match=anat,  # type: ignore[arg-type]
        scientific_match_class=mclass,  # type: ignore[arg-type]
        confidence=conf,
        verification_status=vstatus,  # type: ignore[arg-type]
        license_classification=lic_class,  # type: ignore[arg-type]
        original_license=cand.license,
        verification_timestamp="2026-12-26T00:00:00+00:00",
        model_name="qwen3.5:4b",
    )


def test_reconciliation_excludes_duplicates_restricted_and_missing_provenance(tmp_path: Path) -> None:
    store = CurationStore(db_path=tmp_path / "recon.sqlite")
    try:
        idents = [
            _sample_ident("MUS-001", "EXACT ANIMAL"),
            _sample_ident("MUS-002", "REP ANIMAL", itype="zoological_higher_taxon"),
            _sample_ident("MUS-003", "GENUS ANIMAL"),
            _sample_ident("MUS-004", "DUP ANIMAL"),
            _sample_ident("MUS-005", "RESTRICTED ANIMAL"),
            _sample_ident("MUS-006", "NO CREATOR ANIMAL"),
        ]
        store.upsert_identities(idents)

        c1 = _sample_cand("MUS-001", "m_exact", "Exact Animal Scan")
        c2 = _sample_cand("MUS-002", "m_rep", "Representative Group Scan")
        c3 = _sample_cand("MUS-003", "m_genus", "Genus Specimen Scan")
        c4 = _sample_cand("MUS-004", "m_dup", "Duplicate Specimen")
        c5 = _sample_cand("MUS-005", "m_nd", "Restricted ND Specimen", lic="CC-BY-ND")
        c6 = _sample_cand("MUS-006", "m_nocreator", "Missing Provenance Specimen", creator="")

        for c in (c1, c2, c3, c4, c5, c6):
            store.save_discovery_batch(c.reference_id, ["sketchfab"], [c], [])

        store.save_verification_batch("MUS-001", [_sample_verif(c1, mclass="EXACT_SPECIES")])
        store.save_verification_batch("MUS-002", [_sample_verif(c2, mclass="REPRESENTATIVE", org="RELATED")])
        store.save_verification_batch("MUS-003", [_sample_verif(c3, mclass="SAME_GENUS", org="RELATED")])
        store.save_verification_batch("MUS-004", [_sample_verif(c4, mclass="EXACT_SPECIES")])
        store.save_verification_batch("MUS-005", [_sample_verif(c5, mclass="EXACT_SPECIES", lic_class="CC_BY_ND")])
        store.save_verification_batch("MUS-006", [_sample_verif(c6, mclass="EXACT_SPECIES")])

        store.save_duplicate_groups(
            [
                DuplicateGroupRecord(
                    group_id="dup_1",
                    duplicate_status="POSSIBLE_DUPLICATE",
                    candidate_ids=[c4.candidate_id],
                    source_model_ids=["sketchfab:m_dup", "smithsonian_3d:x1"],
                    match_basis=["metadata_signature_title_creator"],
                )
            ]
        )

        # Simulate m_genus already downloaded in Phase 5
        store.save_download_attempt(
            DownloadAttemptRecord(
                candidate_id=c3.candidate_id,
                reference_id="MUS-003",
                source_name="sketchfab",
                source_model_id="m_genus",
                download_status="DOWNLOADED",
                local_path=str(tmp_path / "m_genus.glb"),
                downloaded_at="2026-12-26T00:00:00+00:00",
            )
        )

        summary, batch = select_expansion_batch(store, batch_id="batch_001", batch_size=25)
        assert summary.excluded_unresolved_duplicate_assets == 1
        assert summary.excluded_missing_provenance_or_url_assets == 1
        assert summary.already_downloaded_unique_assets == 1
        assert summary.remaining_eligible_unique_assets == 2

        # Must select EXACT_SPECIES first, then clearly labelled REPRESENTATIVE (never upgraded!)
        assert [b.source_model_id for b in batch] == ["m_exact", "m_rep"]
        assert batch[1].scientific_match_class == "REPRESENTATIVE"
        assert "representative" in batch[1].specimen_presentation_label.lower()
        assert "not exact species" in classify_presentation_label("SAME_GENUS").lower()
    finally:
        store.close()


def test_real_sqlite_phase5_approvals_and_reconciliation_invariants() -> None:
    store = CurationStore()
    try:
        # Must reconcile SQLite cleanly without assuming raw audit numbers blindly
        summary, _pool, _covered = reconcile_eligible_pool(store)
        assert summary.unique_eligible_assets_total == 106
        assert summary.excluded_unresolved_duplicate_assets >= 1
        # Curator reviews should already hold the 10 approved Phase 5 records if pipeline ran,
        # and MUS-332 must have PARTIAL_CROPPED_SCAN when recorded.
        reviews = store.all_curator_reviews()
        p5_reviews = [r for r in reviews if r.batch_id == "phase5_pilot"]
        if p5_reviews:
            assert len(p5_reviews) == 10
            assert all(r.manual_museum_approval == "APPROVED" for r in p5_reviews)
            mus332 = next(r for r in p5_reviews if r.reference_id == "MUS-332")
            assert "PARTIAL_CROPPED_SCAN" in mus332.presentation_limitations
    finally:
        store.close()


@pytest.mark.asyncio
async def test_phase6_batch_runner_isolated_contact_sheet_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    prod_batch_report = EXPORTS_DIR / "phase6_batch_001_report.json"
    before_prod_bytes = prod_batch_report.read_bytes() if prod_batch_report.exists() else None

    glb = _sample_glb_bytes()
    expected_sha = hashlib.sha256(glb).hexdigest()

    db_path = tmp_path / "p6_test.sqlite"
    store = CurationStore(db_path=db_path)

    ident1 = _sample_ident("MUS-336", "SKULL OF FISH", anat="skull", acls="skull")
    ident2 = _sample_ident("MUS-080", "PRAWN", itype="zoological_higher_taxon")
    ident3 = _sample_ident("MUS-123", "STARFISH", itype="zoological_higher_taxon")
    store.upsert_identities([ident1, ident2, ident3])

    c1 = _sample_cand("MUS-336", "fish_skull_1", "Longnose Gar Fish Skull")
    c2 = _sample_cand("MUS-080", "shrimp_rep_1", "Whiskered Velvet Shrimp", lic="CC0 Public Domain")
    c3 = _sample_cand("MUS-123", "starfish_rep_1", "Blue Bat Star", lic="CC0 Public Domain")
    for c in (c1, c2, c3):
        store.save_discovery_batch(c.reference_id, ["sketchfab"], [c], [])
    store.save_verification_batch("MUS-336", [_sample_verif(c1, mclass="EXACT_SPECIES")])
    store.save_verification_batch("MUS-080", [_sample_verif(c2, mclass="REPRESENTATIVE", lic_class="CC0", org="RELATED")])
    store.save_verification_batch("MUS-123", [_sample_verif(c3, mclass="REPRESENTATIVE", lic_class="CC0", org="RELATED", conf=0.80)])

    # Mock Blender inspection so tests do not hit sandbox EEVEE GPU locks
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"stub")

    def _fake_blender_run(cmd, env=None, capture_output=True, text=True, timeout=180):
        sep_idx = cmd.index("--")
        report_json_path = Path(cmd[sep_idx + 2])
        png_out_path = Path(cmd[sep_idx + 3])
        png_out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (256, 256), (60, 95, 130)).save(png_out_path, format="PNG")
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

    dl_calls = {"cdn": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        surl = str(req.url)
        if "/download" in surl:
            return httpx.Response(200, json={"glb": {"url": f"https://cdn.example/{surl.split('/')[-2]}.glb", "size": len(glb)}})
        if surl.startswith("https://cdn.example/"):
            dl_calls["cdn"] += 1
            return httpx.Response(200, content=glb)
        return httpx.Response(404)

    staging = tmp_path / "staging_p6" / "batch_001"
    exports = tmp_path / "exports_p6"
    try:
        rep1 = await run_phase6_batch(
            batch_id="batch_001",
            batch_size=2,
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            phase5_staging_dir=tmp_path / "p5_empty",
            download_adapters={"sketchfab": SketchfabDownloadAdapter(token="test_tok")},
            http_transport=httpx.MockTransport(handler),
            blender_exe=fake_blender,
            skip_blender_in_test=False,
        )
        assert rep1["selected_count"] == 2
        assert rep1["download_status_counts"] == {"DOWNLOADED": 2}
        assert rep1["technical_status_counts"] == {"TECHNICAL_PASS": 2}
        assert dl_calls["cdn"] == 2
        assert all(a["sha256"] == expected_sha for a in rep1["assets"])
        assert (exports / "phase6_batch_001_contact_sheet.png").is_file()
        assert (exports / "phase6_batch_001_manifest.csv").is_file()
        assert (exports / "phase6_batch_001_validation.csv").is_file()
        assert (exports / "phase6_batch_001_review.md").is_file()

        # Idempotent rerun must skip both frozen files without hitting CDN or pulling item #3
        rep2 = await run_phase6_batch(
            batch_id="batch_001",
            batch_size=2,
            store=store,
            staging_dir=staging,
            exports_dir=exports,
            phase5_staging_dir=tmp_path / "p5_empty",
            download_adapters={"sketchfab": SketchfabDownloadAdapter(token="test_tok")},
            http_transport=httpx.MockTransport(handler),
            blender_exe=fake_blender,
            skip_blender_in_test=False,
        )
        assert rep2["selected_count"] == 2
        assert rep2["download_status_counts"] == {"SKIPPED_EXISTING": 2}
        assert dl_calls["cdn"] == 2
    finally:
        store.close()

    after_models = sorted(str(p) for p in MODELS_3D_DIR.rglob("*") if p.is_file())
    assert before_models == after_models
    if before_prod_bytes is not None:
        assert prod_batch_report.read_bytes() == before_prod_bytes
