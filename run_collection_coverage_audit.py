"""Execute read-only Collection Coverage Audit & Batch 003 Acquisition Planning."""

from __future__ import annotations

from src.curation.collection_coverage_audit import run_collection_coverage_audit


def main() -> None:
    report = run_collection_coverage_audit()
    cat = report["catalogue_totals"]
    app = report["verified_approved_collection_counts"]
    print("COLLECTION_COVERAGE_AUDIT_COMPLETE")
    print(f"Eligible 3D Records: {cat['eligible_3d_records']} (Total Excel: {cat['total_excel_rows']})")
    print(f"Approved Exact: {app['approved_exact_species_count']} | Approved Representative: {app['approved_representative_count']} | Uncovered: {app['uncovered_records_remaining']}")
    print(f"Coverage Breakdown: {report['coverage_status_breakdown_362']}")
    print(f"Better Alternatives Flagged: {report['better_alternatives_needed_count']} | Batch 003 Shortlist: {report['batch003_shortlist']['unique_candidate_assets']} models covering {report['batch003_shortlist']['uncovered_references_covered']} refs")


if __name__ == "__main__":
    main()
