"""Excel ingestion and validation for Museum_Ready_to_Scrape_Reference.xlsx."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import openpyxl

from src.config import BASE_DIR
from .models import ExcelReferenceRow, RoutingAction

DEFAULT_REFERENCE_XLSX = BASE_DIR / "Museum_Ready_to_Scrape_Reference.xlsx"
EXPECTED_SHEET_NAME = "Scrape Reference"
REQUIRED_COLUMNS = (
    "Reference_ID",
    "Asset_Type",
    "Category",
    "Item_Name",
    "Scrape_Target",
    "Search_Reference",
)

SCRAPE_TARGET_ROUTING: dict[str, RoutingAction] = {
    "3D model candidate": "identity_resolution",
    "2D chart/reference only": "exclude_3d",
    "Collection asset - inspect contents": "manual_inspection_queue",
}


class ExcelValidationError(ValueError):
    """Raised when the Excel reference fails structural integrity checks."""


@dataclass
class IngestionReport:
    total_rows: int = 0
    unique_reference_ids: int = 0
    empty_item_names: int = 0
    unsupported_scrape_targets: list[tuple[str, str]] = field(default_factory=list)
    routing_counts: dict[str, int] = field(default_factory=dict)
    asset_type_counts: dict[str, int] = field(default_factory=dict)
    scrape_target_counts: dict[str, int] = field(default_factory=dict)


def _cell_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def ingest_reference_excel(
    xlsx_path: Path = DEFAULT_REFERENCE_XLSX,
    sheet_name: str = EXPECTED_SHEET_NAME,
) -> tuple[list[ExcelReferenceRow], IngestionReport]:
    """Read, validate, and route every row from Museum_Ready_to_Scrape_Reference.xlsx."""
    path = Path(xlsx_path)
    if not path.is_file():
        raise ExcelValidationError(f"Reference workbook not found: {path}")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            raise ExcelValidationError(
                f"Expected worksheet '{sheet_name}' not found. Available: {wb.sheetnames}"
            )
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)
        try:
            header_raw = next(rows_iter)
        except StopIteration as exc:
            raise ExcelValidationError(f"Worksheet '{sheet_name}' is empty") from exc

        headers = [_cell_str(h) for h in header_raw]
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in headers]
        if missing_cols:
            raise ExcelValidationError(
                f"Missing required column(s): {missing_cols}. Found: {headers}"
            )

        col_idx = {col: headers.index(col) for col in REQUIRED_COLUMNS}
        seen_ids: set[str] = set()
        duplicate_ids: list[str] = []
        records: list[ExcelReferenceRow] = []
        report = IngestionReport()

        for row_num, raw in enumerate(rows_iter, start=2):
            # Ignore completely blank trailing Excel rows if any
            if raw is None or all(v is None or str(v).strip() == "" for v in raw):
                continue

            ref_id = _cell_str(raw[col_idx["Reference_ID"]] if col_idx["Reference_ID"] < len(raw) else "")
            if not ref_id:
                raise ExcelValidationError(f"Empty Reference_ID at Excel row {row_num}")
            if ref_id in seen_ids:
                duplicate_ids.append(ref_id)
            seen_ids.add(ref_id)

            asset_type = _cell_str(raw[col_idx["Asset_Type"]] if col_idx["Asset_Type"] < len(raw) else "")
            category = _cell_str(raw[col_idx["Category"]] if col_idx["Category"] < len(raw) else "")
            item_name = _cell_str(raw[col_idx["Item_Name"]] if col_idx["Item_Name"] < len(raw) else "")
            scrape_target = _cell_str(raw[col_idx["Scrape_Target"]] if col_idx["Scrape_Target"] < len(raw) else "")
            search_ref = _cell_str(raw[col_idx["Search_Reference"]] if col_idx["Search_Reference"] < len(raw) else "")

            flags: list[str] = []
            if not item_name:
                flags.append("empty_item_name")
                report.empty_item_names += 1

            routing = SCRAPE_TARGET_ROUTING.get(scrape_target)
            if routing is None:
                routing = "unsupported_target"
                flags.append(f"unsupported_scrape_target:{scrape_target or 'EMPTY'}")
                report.unsupported_scrape_targets.append((ref_id, scrape_target))

            rec = ExcelReferenceRow(
                reference_id=ref_id,
                asset_type=asset_type,
                category=category,
                item_name=item_name,
                scrape_target=scrape_target,
                search_reference=search_ref,
                routing_action=routing,
                validation_flags=flags,
            )
            records.append(rec)

            report.routing_counts[routing] = report.routing_counts.get(routing, 0) + 1
            report.asset_type_counts[asset_type] = report.asset_type_counts.get(asset_type, 0) + 1
            report.scrape_target_counts[scrape_target] = report.scrape_target_counts.get(scrape_target, 0) + 1

        if duplicate_ids:
            raise ExcelValidationError(
                f"Duplicate Reference_ID values detected: {sorted(set(duplicate_ids))}"
            )

        report.total_rows = len(records)
        report.unique_reference_ids = len(seen_ids)
        return records, report
    finally:
        wb.close()
