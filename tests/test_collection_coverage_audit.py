"""Regression tests for read-only 362-record collection coverage audit and Batch 003 planning."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from src.config import EXPORTS_DIR, MODELS_3D_DIR
from src.curation.collection_coverage_audit import (
    run_collection_coverage_audit,
)
from src.curation.store import CurationStore


def test_real_sqlite_collection_coverage_audit_is_read_only_and_accounts_for_all_362(tmp_path: Path) -> None:
    """Audit on real SQLite DB leaves DB unchanged, accounts for 362 rows, and never inflates approved counts."""
    store = CurationStore()
    try:
        db_sha_before = hashlib.sha256(store.db_path.read_bytes()).hexdigest()
        prod_cnt_before = sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file())
        prod_reports_before = sorted(p.name for p in EXPORTS_DIR.glob("collection_*"))

        isolated_exports = tmp_path / "isolated_exports"
        report = run_collection_coverage_audit(store=store, exports_dir=isolated_exports, batch003_limit=20)

        # Database and production assets strictly untouched
        assert hashlib.sha256(store.db_path.read_bytes()).hexdigest() == db_sha_before
        assert sum(1 for p in MODELS_3D_DIR.rglob("*") if p.is_file()) == prod_cnt_before
        assert sorted(p.name for p in EXPORTS_DIR.glob("collection_*")) == prod_reports_before

        # Authoritative counts: 391 total Excel rows, 362 eligible 3D rows, 10 curator-approved (8 exact + 2 rep)
        assert report["catalogue_totals"]["total_excel_rows"] == 391
        assert report["catalogue_totals"]["eligible_3d_records"] == 362
        app = report["verified_approved_collection_counts"]
        assert app["approved_exact_species_count"] == 8
        assert app["approved_representative_count"] == 2
        assert app["total_collected_approved_count"] == 10
        assert app["uncovered_records_remaining"] == 352

        # All 8 gap statuses sum cleanly to 362; Batch 001/002 remain PENDING_CURATOR_REVIEW
        cov = report["coverage_status_breakdown_362"]
        assert sum(cov.values()) == 362
        assert cov["PENDING_CURATOR_REVIEW"] == 34

        # Shortlist contains 20 unique verified models, zero mismatch/demoted items, all awaiting authorization
        assert report["batch003_shortlist"]["unique_candidate_assets"] == 20
        shortlist_json = json.loads((isolated_exports / "next_acquisition_batch003_shortlist.json").read_text(encoding="utf-8"))
        for item in shortlist_json["items"]:
            assert item["curator_authorization_status"] == "AWAITING_CURATOR_AUTHORIZATION_FOR_DOWNLOAD"
            assert item["primary_reference_id"] not in {"MUS-006", "MUS-134", "MUS-215", "MUS-329", "MUS-143", "MUS-360"}

        # Check all CSV deliverables exist in isolated dir
        for fname in (
            "collection_coverage_362_matrix.csv",
            "collection_coverage_362_report.json",
            "collection_gaps_uncovered.csv",
            "collection_better_alternatives_needed.csv",
            "next_acquisition_batch003_shortlist.csv",
            "next_acquisition_batch003_shortlist.json",
            "next_acquisition_batch003_contact_sheet.png",
            "collection_coverage_audit_and_plan.md",
        ):
            assert (isolated_exports / fname).is_file()

        with (isolated_exports / "collection_coverage_362_matrix.csv").open("r", encoding="utf-8-sig") as fh:
            matrix_rows = list(csv.DictReader(fh))
        assert len(matrix_rows) == 362
        assert sum(int(r["existing_approved_model_count"]) for r in matrix_rows) == 10
    finally:
        store.close()
