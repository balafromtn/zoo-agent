"""Explicit single-asset manual curator decision CLI (bulk approval strictly disallowed)."""

from __future__ import annotations

import argparse

from src.curation.stage6_2_4_curator_workflow import apply_individual_curator_decision
from src.curation.store import CurationStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record ONE explicitly confirmed curator decision for ONE Batch 002 asset (never promotes files or deletes originals/derivatives)."
    )
    parser.add_argument("--reference-id", required=True, help="Catalogue Reference ID, e.g. MUS-067")
    parser.add_argument("--source-model-id", required=True, help="Exact Source Model ID (or unique prefix)")
    parser.add_argument(
        "--decision",
        required=True,
        choices=["APPROVED", "REJECTED", "PENDING_CURATOR_REVIEW"],
        help="Explicit manual curator status",
    )
    parser.add_argument(
        "--asset-variant",
        required=True,
        choices=["OPTIMIZED_DERIVATIVE", "ORIGINAL_STAGED", "REJECT_DERIVATIVE_RETAIN_ORIGINAL", "HOLD"],
        help="Which variant this decision governs",
    )
    parser.add_argument("--curator", required=True, help="Curator name/initials")
    parser.add_argument("--notes", required=True, help="Required curator review notes")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Mandatory explicit single-asset confirmation flag",
    )
    args = parser.parse_args()

    store = CurationStore()
    try:
        entry = apply_individual_curator_decision(
            store=store,
            reference_id=args.reference_id,
            source_model_id=args.source_model_id,
            decision=args.decision,
            asset_variant=args.asset_variant,
            curator_name=args.curator,
            reviewer_notes=args.notes,
            confirm_individual_asset=args.confirm,
        )
        print("CURATOR_DECISION_RECORDED")
        print(entry)
    finally:
        store.close()


if __name__ == "__main__":
    main()
