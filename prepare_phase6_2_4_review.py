"""Prepare Phase 6.2.4 Batch 002 curator decision review packet (read-only against SQLite & assets)."""

from __future__ import annotations

from src.curation.stage6_2_4_curator_workflow import prepare_phase6_2_4_review_packet


def main() -> None:
    packet = prepare_phase6_2_4_review_packet()
    print("PHASE6_2_4_CURATOR_REVIEW_PREPARED")
    print(f"Total Batch 002 Assets: {packet['total_batch002_assets']}")
    print(f"Proposed Acceptance (Pending Approval): {packet['proposed_acceptance_count']}")
    print(f"Continue Holding: {packet['continue_holding_count']}")
    print(f"Database Mutated: {packet['database_mutated']} | Promotions: {packet['production_promotions_performed']}")


if __name__ == "__main__":
    main()
