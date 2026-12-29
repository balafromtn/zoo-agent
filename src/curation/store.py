"""Additive SQLite storage for Phase 2+ curation without altering enrichment_cache."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import CACHE_DB, ensure_directories
from .discovery_models import DiscoveredCandidate, SourceSearchError
from .models import NormalizedSpecimenRecord
from .stage5_models import DownloadAttemptRecord, TechnicalValidationResult
from .stage6_models import CuratorReviewRecord
from .quality_models import MuseumQualityAssessmentRecord, Phase62CalibratedAssessmentRecord
from .verification_models import (
    CandidateVerificationRecord,
    DuplicateGroupRecord,
    PreviewCacheEntry,
)


class CurationStore:
    """Additive curation tables inside the existing agent_cache.sqlite database."""

    def __init__(self, db_path: Path = CACHE_DB) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS curation_identities (
                    reference_id TEXT PRIMARY KEY,
                    routing_action TEXT NOT NULL,
                    resolution_status TEXT NOT NULL,
                    identity_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gbif_taxonomy_cache (
                    query_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS discovered_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_model_id TEXT NOT NULL,
                    candidate_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_discovered_ref
                ON discovered_candidates(reference_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS discovery_errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    query_used TEXT,
                    error_type TEXT NOT NULL,
                    status_code INTEGER,
                    message TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS discovery_runs (
                    reference_id TEXT PRIMARY KEY,
                    searched_sources_json TEXT NOT NULL,
                    total_candidates INTEGER NOT NULL,
                    retained_candidates INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_verifications (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    scientific_match_class TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    license_classification TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_verif_ref
                ON candidate_verifications(reference_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_preview_cache (
                    preview_url TEXT PRIMARY KEY,
                    fetch_status TEXT NOT NULL,
                    image_sha256 TEXT,
                    perceptual_hash TEXT,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_duplicate_groups (
                    group_id TEXT PRIMARY KEY,
                    duplicate_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verification_runs (
                    reference_id TEXT PRIMARY KEY,
                    total_candidates INTEGER NOT NULL,
                    verified_count INTEGER NOT NULL,
                    rejected_count INTEGER NOT NULL,
                    manual_review_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage5_download_attempts (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_model_id TEXT NOT NULL,
                    download_status TEXT NOT NULL,
                    sha256 TEXT,
                    local_path TEXT,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage5_technical_validations (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    technical_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage5_rejection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage6_curator_reviews (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    manual_museum_approval TEXT NOT NULL,
                    presentation_limitations_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage6_1_quality_assessments (
                    candidate_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    visual_quality TEXT NOT NULL,
                    geometry_quality TEXT NOT NULL,
                    label_readiness TEXT NOT NULL,
                    curator_suitability TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage6_2_quality_assessments (
                    candidate_id TEXT NOT NULL,
                    assessment_version TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    visual_quality TEXT NOT NULL,
                    geometry_quality TEXT NOT NULL,
                    label_readiness TEXT NOT NULL,
                    curator_suitability TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    assessed_at TEXT NOT NULL,
                PRIMARY KEY (candidate_id, assessment_version)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_response_cache (
                    cache_key TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_hit_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_llm_cache_task
                ON llm_response_cache(task_type, model_name)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_verification_checkpoints (
                    candidate_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (candidate_id, stage)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ckpt_ref_stage
                ON candidate_verification_checkpoints(reference_id, stage)
                """
            )

    def upsert_identity(self, record: NormalizedSpecimenRecord) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = record.model_dump_json(by_alias=True)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO curation_identities (
                    reference_id, routing_action, resolution_status, identity_type, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(reference_id) DO UPDATE SET
                    routing_action = excluded.routing_action,
                    resolution_status = excluded.resolution_status,
                    identity_type = excluded.identity_type,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.reference_id,
                    record.routing_action,
                    record.resolution_status,
                    record.identity_type,
                    payload,
                    now,
                ),
            )

    def upsert_identities(self, records: list[NormalizedSpecimenRecord]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                r.reference_id,
                r.routing_action,
                r.resolution_status,
                r.identity_type,
                r.model_dump_json(by_alias=True),
                now,
            )
            for r in records
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO curation_identities (
                    reference_id, routing_action, resolution_status, identity_type, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(reference_id) DO UPDATE SET
                    routing_action = excluded.routing_action,
                    resolution_status = excluded.resolution_status,
                    identity_type = excluded.identity_type,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                rows,
            )

    def get_identity(self, reference_id: str) -> NormalizedSpecimenRecord | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM curation_identities WHERE reference_id = ?",
            (reference_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return NormalizedSpecimenRecord.model_validate_json(row["payload_json"])

    def all_identities(self) -> list[NormalizedSpecimenRecord]:
        cur = self._conn.execute(
            "SELECT payload_json FROM curation_identities ORDER BY reference_id"
        )
        return [NormalizedSpecimenRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def count_identities(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM curation_identities")
        row = cur.fetchone()
        return int(row["cnt"]) if row else 0

    def get_gbif_cache(self, query_key: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            "SELECT response_json FROM gbif_taxonomy_cache WHERE query_key = ?",
            (query_key,),
        )
        row = cur.fetchone()
        return json.loads(row["response_json"]) if row else None

    def set_gbif_cache(self, query_key: str, response: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO gbif_taxonomy_cache (query_key, response_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(query_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    updated_at = excluded.updated_at
                """,
                (query_key, json.dumps(response, ensure_ascii=False), now),
            )

    def list_tables(self) -> list[str]:
        cur = self._conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        return [r["name"] for r in cur.fetchall()]

    # --- Phase 3: Additive Candidate & Discovery Error Storage ---

    def save_discovery_batch(
        self,
        reference_id: str,
        searched_sources: list[str],
        candidates: list[DiscoveredCandidate],
        errors: list[SourceSearchError],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        retained = sum(1 for c in candidates if c.candidate_status == "RETAINED_FOR_VERIFICATION")
        with self._conn:
            if candidates:
                self._conn.executemany(
                    """
                    INSERT INTO discovered_candidates (
                        candidate_id, reference_id, source_name, source_model_id,
                        candidate_status, payload_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(candidate_id) DO UPDATE SET
                        candidate_status = excluded.candidate_status,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    [
                        (
                            c.candidate_id,
                            c.reference_id,
                            c.source_name,
                            c.source_model_id,
                            c.candidate_status,
                            c.model_dump_json(),
                            now,
                        )
                        for c in candidates
                    ],
                )
            if errors:
                self._conn.executemany(
                    """
                    INSERT INTO discovery_errors (
                        reference_id, source_name, query_used, error_type, status_code, message, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.reference_id,
                            e.source_name,
                            e.query_used,
                            e.error_type,
                            e.status_code,
                            e.message,
                            e.timestamp,
                        )
                        for e in errors
                    ],
                )
            self._conn.execute(
                """
                INSERT INTO discovery_runs (
                    reference_id, searched_sources_json, total_candidates, retained_candidates, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(reference_id) DO UPDATE SET
                    searched_sources_json = excluded.searched_sources_json,
                    total_candidates = excluded.total_candidates,
                    retained_candidates = excluded.retained_candidates,
                    updated_at = excluded.updated_at
                """,
                (reference_id, json.dumps(searched_sources), len(candidates), retained, now),
            )

    def get_candidates_for_reference(self, reference_id: str) -> list[DiscoveredCandidate]:
        cur = self._conn.execute(
            "SELECT payload_json FROM discovered_candidates WHERE reference_id = ?",
            (reference_id,),
        )
        return [DiscoveredCandidate.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def all_candidates(self) -> list[DiscoveredCandidate]:
        cur = self._conn.execute(
            "SELECT payload_json FROM discovered_candidates ORDER BY reference_id, source_name, candidate_id"
        )
        return [DiscoveredCandidate.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def searched_reference_ids(self) -> set[str]:
        cur = self._conn.execute("SELECT reference_id FROM discovery_runs")
        return {r["reference_id"] for r in cur.fetchall()}

    def all_discovery_errors(self) -> list[dict[str, Any]]:
        cur = self._conn.execute("SELECT * FROM discovery_errors ORDER BY id")
        return [dict(r) for r in cur.fetchall()]

    def references_with_429_errors(self) -> list[str]:
        cur = self._conn.execute(
            "SELECT DISTINCT reference_id FROM discovery_errors WHERE status_code = 429 ORDER BY reference_id"
        )
        return [r["reference_id"] for r in cur.fetchall()]

    def clear_discovery_for_references(self, reference_ids: list[str]) -> None:
        if not reference_ids:
            return
        placeholders = ",".join("?" for _ in reference_ids)
        with self._conn:
            self._conn.execute(
                f"DELETE FROM discovered_candidates WHERE reference_id IN ({placeholders})",
                reference_ids,
            )
            self._conn.execute(
                f"DELETE FROM discovery_errors WHERE reference_id IN ({placeholders})",
                reference_ids,
            )
            self._conn.execute(
                f"DELETE FROM discovery_runs WHERE reference_id IN ({placeholders})",
                reference_ids,
            )

    def close(self) -> None:
        self._conn.close()

    # --- Phase 4: Additive Verification, Preview Cache, and Duplicate Groups ---

    def save_verification_batch(
        self,
        reference_id: str,
        records: list[CandidateVerificationRecord],
        *,
        mark_complete: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        verified_cnt = sum(1 for r in records if r.verification_status == "VERIFIED_RELEVANT")
        rejected_cnt = sum(1 for r in records if r.verification_status == "REJECTED_MISMATCH")
        manual_cnt = sum(1 for r in records if r.verification_status == "NEEDS_MANUAL_REVIEW")
        with self._conn:
            if records:
                self._conn.executemany(
                    """
                    INSERT INTO candidate_verifications (
                        candidate_id, reference_id, scientific_match_class, verification_status,
                        license_classification, confidence, payload_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(candidate_id) DO UPDATE SET
                        scientific_match_class = excluded.scientific_match_class,
                        verification_status = excluded.verification_status,
                        license_classification = excluded.license_classification,
                        confidence = excluded.confidence,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    [
                        (
                            r.candidate_id,
                            r.reference_id,
                            r.scientific_match_class,
                            r.verification_status,
                            r.license_classification,
                            r.confidence,
                            r.model_dump_json(),
                            now,
                        )
                        for r in records
                    ],
                )
            if mark_complete:
                self._conn.execute(
                    """
                    INSERT INTO verification_runs (
                        reference_id, total_candidates, verified_count, rejected_count, manual_review_count, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(reference_id) DO UPDATE SET
                        total_candidates = excluded.total_candidates,
                        verified_count = excluded.verified_count,
                        rejected_count = excluded.rejected_count,
                        manual_review_count = excluded.manual_review_count,
                        updated_at = excluded.updated_at
                    """,
                    (reference_id, len(records), verified_cnt, rejected_cnt, manual_cnt, now),
                )

    def verified_reference_ids(self) -> set[str]:
        """Return completed references, excluding any with FAILED candidate checkpoints."""
        cur = self._conn.execute(
            """
            SELECT vr.reference_id
            FROM verification_runs vr
            WHERE NOT EXISTS (
                SELECT 1
                FROM candidate_verification_checkpoints ck
                WHERE ck.reference_id = vr.reference_id
                  AND ck.status = 'FAILED'
            )
            """
        )
        return {r["reference_id"] for r in cur.fetchall()}

    def all_verifications(self) -> list[CandidateVerificationRecord]:
        cur = self._conn.execute(
            "SELECT payload_json FROM candidate_verifications ORDER BY reference_id, candidate_id"
        )
        return [CandidateVerificationRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def get_cached_preview(self, preview_url: str) -> PreviewCacheEntry | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM candidate_preview_cache WHERE preview_url = ?",
            (preview_url,),
        )
        row = cur.fetchone()
        return PreviewCacheEntry.model_validate_json(row["payload_json"]) if row else None

    def upsert_preview_cache(self, entry: PreviewCacheEntry) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO candidate_preview_cache (
                    preview_url, fetch_status, image_sha256, perceptual_hash, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(preview_url) DO UPDATE SET
                    fetch_status = excluded.fetch_status,
                    image_sha256 = excluded.image_sha256,
                    perceptual_hash = excluded.perceptual_hash,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    entry.preview_url,
                    entry.fetch_status,
                    entry.image_sha256,
                    entry.perceptual_hash,
                    entry.model_dump_json(),
                    now,
                ),
            )

    def all_preview_cache_entries(self) -> list[PreviewCacheEntry]:
        cur = self._conn.execute("SELECT payload_json FROM candidate_preview_cache")
        return [PreviewCacheEntry.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def save_duplicate_groups(self, groups: list[DuplicateGroupRecord]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute("DELETE FROM candidate_duplicate_groups")
            if groups:
                self._conn.executemany(
                    """
                    INSERT INTO candidate_duplicate_groups (
                        group_id, duplicate_status, payload_json, updated_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    [(g.group_id, g.duplicate_status, g.model_dump_json(), now) for g in groups],
                )

    def all_duplicate_groups(self) -> list[DuplicateGroupRecord]:
        cur = self._conn.execute("SELECT payload_json FROM candidate_duplicate_groups ORDER BY group_id")
        return [DuplicateGroupRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    # --- Phase 5: Additive Staging Downloads, Technical Validations, Rejection History ---

    def save_download_attempt(self, record: DownloadAttemptRecord) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO stage5_download_attempts (
                    candidate_id, reference_id, source_name, source_model_id,
                    download_status, sha256, local_path, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    download_status = excluded.download_status,
                    sha256 = excluded.sha256,
                    local_path = excluded.local_path,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.candidate_id,
                    record.reference_id,
                    record.source_name,
                    record.source_model_id,
                    record.download_status,
                    record.sha256,
                    record.local_path,
                    record.model_dump_json(),
                    now,
                ),
            )

    def get_download_attempt(self, candidate_id: str) -> DownloadAttemptRecord | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM stage5_download_attempts WHERE candidate_id = ?",
            (candidate_id,),
        )
        row = cur.fetchone()
        return DownloadAttemptRecord.model_validate_json(row["payload_json"]) if row else None

    def all_download_attempts(self) -> list[DownloadAttemptRecord]:
        cur = self._conn.execute("SELECT payload_json FROM stage5_download_attempts ORDER BY reference_id, candidate_id")
        return [DownloadAttemptRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def save_technical_validation(self, record: TechnicalValidationResult) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO stage5_technical_validations (
                    candidate_id, reference_id, technical_status, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    technical_status = excluded.technical_status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.candidate_id,
                    record.reference_id,
                    record.technical_status,
                    record.model_dump_json(),
                    now,
                ),
            )

    def get_technical_validation(self, candidate_id: str) -> TechnicalValidationResult | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM stage5_technical_validations WHERE candidate_id = ?",
            (candidate_id,),
        )
        row = cur.fetchone()
        return TechnicalValidationResult.model_validate_json(row["payload_json"]) if row else None

    def all_technical_validations(self) -> list[TechnicalValidationResult]:
        cur = self._conn.execute("SELECT payload_json FROM stage5_technical_validations ORDER BY reference_id, candidate_id")
        return [TechnicalValidationResult.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    def record_stage5_rejection(self, candidate_id: str, stage: str, reason: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                "INSERT INTO stage5_rejection_history (candidate_id, stage, reason, created_at) VALUES (?, ?, ?, ?)",
                (candidate_id, stage, reason, now),
            )

    def all_discovered_candidates(self) -> list[DiscoveredCandidate]:
        cur = self._conn.execute(
            "SELECT payload_json FROM discovered_candidates ORDER BY reference_id, candidate_id"
        )
        return [DiscoveredCandidate.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    # --- Phase 6: Additive Curator Approvals & Presentation Limitations ---

    def save_curator_review(self, record: CuratorReviewRecord) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO stage6_curator_reviews (
                    candidate_id, reference_id, batch_id, manual_museum_approval,
                    presentation_limitations_json, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    batch_id = excluded.batch_id,
                    manual_museum_approval = excluded.manual_museum_approval,
                    presentation_limitations_json = excluded.presentation_limitations_json,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.candidate_id,
                    record.reference_id,
                    record.batch_id,
                    record.manual_museum_approval,
                    json.dumps(record.presentation_limitations, ensure_ascii=False),
                    record.model_dump_json(),
                    now,
                ),
            )

    def get_curator_review(self, candidate_id: str) -> CuratorReviewRecord | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM stage6_curator_reviews WHERE candidate_id = ?",
            (candidate_id,),
        )
        row = cur.fetchone()
        return CuratorReviewRecord.model_validate_json(row["payload_json"]) if row else None

    def all_curator_reviews(self) -> list[CuratorReviewRecord]:
        cur = self._conn.execute(
            "SELECT payload_json FROM stage6_curator_reviews ORDER BY batch_id, reference_id, candidate_id"
        )
        return [CuratorReviewRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    # --- Phase 6.1: Additive Museum-Grade Visual, Geometry & Label Quality Assessments ---

    def save_quality_assessment(self, record: MuseumQualityAssessmentRecord) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO stage6_1_quality_assessments (
                    candidate_id, reference_id, batch_id,
                    visual_quality, geometry_quality, label_readiness, curator_suitability,
                    payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    batch_id = excluded.batch_id,
                    visual_quality = excluded.visual_quality,
                    geometry_quality = excluded.geometry_quality,
                    label_readiness = excluded.label_readiness,
                    curator_suitability = excluded.curator_suitability,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.candidate_id,
                    record.reference_id,
                    record.batch_id,
                    record.visual_quality,
                    record.geometry_quality,
                    record.label_readiness,
                    record.curator_suitability,
                    record.model_dump_json(),
                    now,
                ),
            )

    def get_quality_assessment(self, candidate_id: str) -> MuseumQualityAssessmentRecord | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM stage6_1_quality_assessments WHERE candidate_id = ?",
            (candidate_id,),
        )
        row = cur.fetchone()
        return MuseumQualityAssessmentRecord.model_validate_json(row["payload_json"]) if row else None

    def all_quality_assessments(self, batch_id: str | None = None) -> list[MuseumQualityAssessmentRecord]:
        if batch_id:
            cur = self._conn.execute(
                "SELECT payload_json FROM stage6_1_quality_assessments WHERE batch_id = ? ORDER BY reference_id, candidate_id",
                (batch_id,),
            )
        else:
            cur = self._conn.execute(
                "SELECT payload_json FROM stage6_1_quality_assessments ORDER BY batch_id, reference_id, candidate_id"
            )
        return [MuseumQualityAssessmentRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    # --- Phase 6.2: Additive Calibrated Quality History (Preserves Phase 6.1 records) ---

    def save_phase6_2_assessment(
        self,
        record: Phase62CalibratedAssessmentRecord,
        assessment_version: str = "phase6_2_v1",
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO stage6_2_quality_assessments (
                    candidate_id, assessment_version, reference_id, batch_id,
                    visual_quality, geometry_quality, label_readiness, curator_suitability,
                    payload_json, assessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id, assessment_version) DO UPDATE SET
                    visual_quality = excluded.visual_quality,
                    geometry_quality = excluded.geometry_quality,
                    label_readiness = excluded.label_readiness,
                    curator_suitability = excluded.curator_suitability,
                    payload_json = excluded.payload_json,
                    assessed_at = excluded.assessed_at
                """,
                (
                    record.candidate_id,
                    assessment_version,
                    record.reference_id,
                    record.batch_id,
                    record.visual_quality,
                    record.geometry_quality,
                    record.label_readiness,
                    record.curator_suitability,
                    record.model_dump_json(),
                    record.assessed_at,
                ),
            )

    def all_phase6_2_assessments(
        self,
        batch_id: str | None = None,
        assessment_version: str = "phase6_2_v1",
    ) -> list[Phase62CalibratedAssessmentRecord]:
        if batch_id:
            cur = self._conn.execute(
                """
                SELECT payload_json FROM stage6_2_quality_assessments
                WHERE batch_id = ? AND assessment_version = ?
                ORDER BY reference_id, candidate_id
                """,
                (batch_id, assessment_version),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT payload_json FROM stage6_2_quality_assessments
                WHERE assessment_version = ?
                ORDER BY batch_id, reference_id, candidate_id
                """,
                (assessment_version,),
            )
        return [Phase62CalibratedAssessmentRecord.model_validate_json(r["payload_json"]) for r in cur.fetchall()]

    # --- Stage B.1 & B.2: Persistent LLM Response Cache & Per-Candidate Checkpoints ---

    def get_llm_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Return cached structured JSON response if valid and increment hit tracking atomically."""
        cur = self._conn.execute(
            "SELECT response_json FROM llm_response_cache WHERE cache_key = ?",
            (cache_key,),
        )
        row = cur.fetchone()
        if not row:
            return None
        try:
            parsed = json.loads(row["response_json"])
        except Exception:
            return None
        if not isinstance(parsed, dict):
            return None
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                UPDATE llm_response_cache
                SET hit_count = hit_count + 1,
                    last_hit_at = ?
                WHERE cache_key = ?
                """,
                (now, cache_key),
            )
        return parsed

    def peek_llm_cache_record(self, cache_key: str) -> dict[str, Any] | None:
        """Inspect cached LLM metadata & parsed payload without incrementing hit_count."""
        cur = self._conn.execute(
            "SELECT * FROM llm_response_cache WHERE cache_key = ?",
            (cache_key,),
        )
        row = cur.fetchone()
        if not row:
            return None
        rec = dict(row)
        rec["response"] = json.loads(rec.pop("response_json"))
        return rec

    def save_llm_cache(
        self,
        cache_key: str,
        *,
        task_type: str,
        model_name: str,
        model_version: str,
        prompt_version: str,
        input_hash: str,
        params_hash: str,
        response: dict[str, Any],
    ) -> None:
        """Transaction-safe upsert of a validated structured LLM response."""
        now = datetime.now(timezone.utc).isoformat()
        serialized = json.dumps(response, ensure_ascii=False, sort_keys=True)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO llm_response_cache (
                    cache_key, task_type, model_name, model_version, prompt_version,
                    input_hash, params_hash, response_json, hit_count, created_at, last_hit_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    task_type = excluded.task_type,
                    model_name = excluded.model_name,
                    model_version = excluded.model_version,
                    prompt_version = excluded.prompt_version,
                    input_hash = excluded.input_hash,
                    params_hash = excluded.params_hash,
                    response_json = excluded.response_json,
                    last_hit_at = excluded.last_hit_at
                """,
                (
                    cache_key,
                    task_type,
                    model_name,
                    model_version,
                    prompt_version,
                    input_hash,
                    params_hash,
                    serialized,
                    now,
                    now,
                ),
            )

    def llm_cache_stats(self) -> dict[str, Any]:
        """Return persistent LLM cache entry counts and total hits grouped by task_type."""
        cur = self._conn.execute(
            """
            SELECT task_type, COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS total_hits
            FROM llm_response_cache
            GROUP BY task_type
            ORDER BY task_type
            """
        )
        by_task = {r["task_type"]: {"entries": int(r["entries"]), "total_hits": int(r["total_hits"])} for r in cur.fetchall()}
        return {
            "total_entries": sum(v["entries"] for v in by_task.values()),
            "total_hits": sum(v["total_hits"] for v in by_task.values()),
            "by_task": by_task,
        }

    def save_candidate_checkpoint(
        self,
        candidate_id: str,
        *,
        stage: str,
        reference_id: str,
        status: str,
        input_fingerprint: str,
        payload: dict[str, Any],
        error_message: str | None = None,
    ) -> None:
        """Persist granular per-candidate verification checkpoint immediately after operation."""
        now = datetime.now(timezone.utc).isoformat()
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO candidate_verification_checkpoints (
                    candidate_id, stage, reference_id, status, input_fingerprint,
                    payload_json, error_message, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id, stage) DO UPDATE SET
                    reference_id = excluded.reference_id,
                    status = excluded.status,
                    input_fingerprint = excluded.input_fingerprint,
                    payload_json = excluded.payload_json,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    candidate_id,
                    stage,
                    reference_id,
                    status,
                    input_fingerprint,
                    serialized,
                    error_message,
                    now,
                ),
            )

    def get_candidate_checkpoint(self, candidate_id: str, stage: str) -> dict[str, Any] | None:
        """Fetch a saved candidate checkpoint by (candidate_id, stage)."""
        cur = self._conn.execute(
            """
            SELECT * FROM candidate_verification_checkpoints
            WHERE candidate_id = ? AND stage = ?
            """,
            (candidate_id, stage),
        )
        row = cur.fetchone()
        if not row:
            return None
        rec = dict(row)
        rec["payload"] = json.loads(rec.pop("payload_json"))
        return rec

    def get_checkpoints_for_reference(
        self,
        reference_id: str,
        stage: str | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Load all saved candidate checkpoints for a reference_id keyed by (candidate_id, stage)."""
        if stage:
            cur = self._conn.execute(
                """
                SELECT * FROM candidate_verification_checkpoints
                WHERE reference_id = ? AND stage = ?
                """,
                (reference_id, stage),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT * FROM candidate_verification_checkpoints
                WHERE reference_id = ?
                """,
                (reference_id,),
            )
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for row in cur.fetchall():
            rec = dict(row)
            rec["payload"] = json.loads(rec.pop("payload_json"))
            out[(rec["candidate_id"], rec["stage"])] = rec
        return out

    def clear_candidate_checkpoints(self, reference_ids: list[str] | None = None) -> None:
        """Clear candidate checkpoints (scoped to reference_ids when provided)."""
        with self._conn:
            if reference_ids:
                placeholders = ",".join("?" for _ in reference_ids)
                self._conn.execute(
                    f"DELETE FROM candidate_verification_checkpoints WHERE reference_id IN ({placeholders})",
                    reference_ids,
                )
            else:
                self._conn.execute("DELETE FROM candidate_verification_checkpoints")
