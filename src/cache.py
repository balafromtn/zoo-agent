"""SQLite persistence cache keyed by canonical_key for instant resume."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import CACHE_DB, ensure_directories


class AgentCache:
    """Thread-safe-enough single-process SQLite cache for enriched museum items."""

    def __init__(self, db_path: Path = CACHE_DB) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS enrichment_cache (
                    canonical_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get(self, canonical_key: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM enrichment_cache WHERE canonical_key = ?",
            (canonical_key,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])

    def set(
        self,
        canonical_key: str,
        payload: dict[str, Any],
        status: str = "ok",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        data = json.dumps(payload, ensure_ascii=False)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO enrichment_cache (canonical_key, status, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(canonical_key) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (canonical_key, status, data, now),
            )

    def all_records(self) -> dict[str, dict[str, Any]]:
        cur = self._conn.execute("SELECT canonical_key, payload_json FROM enrichment_cache")
        return {row["canonical_key"]: json.loads(row["payload_json"]) for row in cur.fetchall()}

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM enrichment_cache")
        row = cur.fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        self._conn.close()
