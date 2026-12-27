"""Controlled staging download manager with licensing, checksums, resume, and quarantine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import zipfile

import httpx

from src.config import DOWNLOAD_TIMEOUT_SECONDS, OUTPUT_DIR, sanitize_folder_name, slugify
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.licensing import build_provenance_metadata, evaluate_license_eligibility
from src.curation.stage5_models import DownloadAttemptRecord
from src.curation.store import CurationStore
from src.curation.verification_models import CandidateVerificationRecord
from .base import SourceDownloadAdapter, is_safe_http_url
from .morphosource import MorphoSourceDownloadAdapter
from .sketchfab import SketchfabDownloadAdapter
from .smithsonian import SmithsonianDownloadAdapter

logger = logging.getLogger("phase5_download")

STAGING_PILOT_DIR = OUTPUT_DIR / "staging" / "phase5_pilot"
DEFAULT_MAX_DOWNLOAD_BYTES = 250 * 1024 * 1024  # 250 MB ceiling per asset
MIN_FREE_DISK_BYTES = 2 * 1024 * 1024 * 1024    # 2 GB safety reserve

_MESH_EXT_PRIORITY = (".glb", ".gltf", ".obj", ".ply", ".stl")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_inside_staging(path: Path, staging_root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = staging_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe write outside staging directory blocked: {resolved}")
    return path


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> Path | None:
    """Safely extract zip without path traversal and return primary mesh path if present."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (extract_dir / info.filename).resolve()
            if not target.is_relative_to(root_resolved):
                raise ValueError(f"Blocked zip-slip entry: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_files.append(target)

    for ext in _MESH_EXT_PRIORITY:
        matches = [p for p in extracted_files if p.suffix.lower() == ext]
        if matches:
            matches.sort(key=lambda p: (len(p.parts), p.name.lower()))
            return matches[0]
    return None


class DownloadManager:
    """Strictly gated, idempotent, resumable 3D download manager targeting staging only."""

    def __init__(
        self,
        store: CurationStore,
        staging_dir: Path = STAGING_PILOT_DIR,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
        adapters: dict[str, SourceDownloadAdapter] | None = None,
    ) -> None:
        self.store = store
        self.staging_dir = Path(staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.adapters: dict[str, SourceDownloadAdapter] = adapters or {
            "sketchfab": SketchfabDownloadAdapter(),
            "morphosource": MorphoSourceDownloadAdapter(),
            "smithsonian_3d": SmithsonianDownloadAdapter(),
        }

    def _candidate_dir(self, reference_id: str, candidate: DiscoveredCandidate, slug_title: str) -> Path:
        folder = f"{sanitize_folder_name(reference_id)}_{candidate.source_name}_{candidate.source_model_id[:16]}_{slugify(slug_title)[:28]}"
        p = self.staging_dir / folder
        return _assert_inside_staging(p, self.staging_dir)

    async def download_candidate(
        self,
        client: httpx.AsyncClient,
        candidate: DiscoveredCandidate,
        verification: CandidateVerificationRecord,
        additional_reference_ids: list[str] | None = None,
    ) -> DownloadAttemptRecord:
        now_iso = datetime.now(timezone.utc).isoformat()
        provenance = build_provenance_metadata(
            candidate=candidate,
            license_classification=verification.license_classification,
            original_license=verification.original_license,
            license_url=verification.license_url,
        )
        provenance["reference_id"] = candidate.reference_id
        provenance["additional_reference_ids"] = additional_reference_ids or []
        provenance["scientific_match_class"] = verification.scientific_match_class
        provenance["verification_status"] = verification.verification_status

        # 1. Hard gate: ONLY VERIFIED_RELEVANT
        if verification.verification_status != "VERIFIED_RELEVANT":
            rec = DownloadAttemptRecord(
                candidate_id=candidate.candidate_id,
                reference_id=candidate.reference_id,
                source_name=candidate.source_name,
                source_model_id=candidate.source_model_id,
                download_status="BLOCKED_UNVERIFIED",
                error_message=f"Blocked: verification_status={verification.verification_status}",
                downloaded_at=now_iso,
                provenance=provenance,
            )
            self.store.save_download_attempt(rec)
            self.store.record_stage5_rejection(candidate.candidate_id, "pre_download_gate", rec.error_message or "")
            return rec

        # 2. Hard gate: license eligibility (UNKNOWN, CC_BY_ND, STANDARD, EDITORIAL held)
        elig = evaluate_license_eligibility(verification.license_classification, candidate.downloadable_status)
        if not elig["eligible_for_auto_download"]:
            rec = DownloadAttemptRecord(
                candidate_id=candidate.candidate_id,
                reference_id=candidate.reference_id,
                source_name=candidate.source_name,
                source_model_id=candidate.source_model_id,
                download_status="BLOCKED_LICENSE",
                error_message=elig["legal_hold_reason"] or "Blocked by licensing policy",
                downloaded_at=now_iso,
                provenance=provenance,
            )
            self.store.save_download_attempt(rec)
            self.store.record_stage5_rejection(candidate.candidate_id, "license_gate", rec.error_message or "")
            return rec

        # 3. Idempotent resume / existing-file SHA-256 verification
        prev = self.store.get_download_attempt(candidate.candidate_id)
        if prev and prev.download_status in ("DOWNLOADED", "SKIPPED_EXISTING") and prev.local_path:
            existing_path = Path(prev.local_path)
            if existing_path.is_file() and prev.sha256 and file_sha256(existing_path) == prev.sha256:
                ext_mesh = prev.extracted_mesh_path
                if existing_path.suffix.lower() == ".zip" and (not ext_mesh or not Path(ext_mesh).is_file()):
                    primary = _safe_extract_zip(existing_path, existing_path.parent / "extracted")
                    ext_mesh = str(primary) if primary else None
                resumed_rec = prev.model_copy(
                    update={
                        "download_status": "SKIPPED_EXISTING",
                        "extracted_mesh_path": ext_mesh,
                    }
                )
                self.store.save_download_attempt(resumed_rec)
                return resumed_rec

        adapter = self.adapters.get(candidate.source_name)
        if adapter is None:
            rec = DownloadAttemptRecord(
                candidate_id=candidate.candidate_id,
                reference_id=candidate.reference_id,
                source_name=candidate.source_name,
                source_model_id=candidate.source_model_id,
                download_status="UNAVAILABLE",
                error_message=f"No download adapter registered for source '{candidate.source_name}'.",
                downloaded_at=now_iso,
                provenance=provenance,
            )
            self.store.save_download_attempt(rec)
            return rec

        # 4. Resolve download URL & check permission / size
        res = await adapter.resolve_download(client, candidate, max_bytes=self.max_bytes)
        if not res.ok or not is_safe_http_url(res.download_url):
            rec = DownloadAttemptRecord(
                candidate_id=candidate.candidate_id,
                reference_id=candidate.reference_id,
                source_name=candidate.source_name,
                source_model_id=candidate.source_model_id,
                download_status=res.error_status,  # type: ignore[arg-type]
                declared_byte_size=res.declared_size,
                http_status=res.http_status,
                retry_count=res.retry_count,
                error_message=res.error_message,
                downloaded_at=now_iso,
                provenance=provenance,
            )
            self.store.save_download_attempt(rec)
            self.store.record_stage5_rejection(candidate.candidate_id, "resolve_download", res.error_message or res.error_status)
            return rec

        # 5. Disk-space safety check
        _, _, free_bytes = shutil.disk_usage(self.staging_dir)
        needed = MIN_FREE_DISK_BYTES + max(res.declared_size, 0)
        if free_bytes < needed:
            rec = DownloadAttemptRecord(
                candidate_id=candidate.candidate_id,
                reference_id=candidate.reference_id,
                source_name=candidate.source_name,
                source_model_id=candidate.source_model_id,
                download_status="FAILED_DISK_SPACE",
                download_url=res.download_url,
                resolved_format=res.file_ext,
                declared_byte_size=res.declared_size,
                error_message=f"Insufficient disk space: {free_bytes} bytes free (< {needed})",
                downloaded_at=now_iso,
                provenance=provenance,
            )
            self.store.save_download_attempt(rec)
            return rec

        # 6. Stream into staging with HTTP Range partial recovery + SHA-256
        cand_dir = self._candidate_dir(candidate.reference_id, candidate, candidate.model_title)
        cand_dir.mkdir(parents=True, exist_ok=True)
        final_name = f"{slugify(candidate.model_title)[:50]}_{candidate.source_model_id[:12]}.{res.file_ext}"
        dest_path = _assert_inside_staging(cand_dir / final_name, self.staging_dir)
        part_path = _assert_inside_staging(cand_dir / f"{final_name}.part", self.staging_dir)

        resumed_bytes = part_path.stat().st_size if part_path.exists() else 0
        dl_retries = res.retry_count
        last_err = ""
        last_status: int | None = None

        for attempt in range(1, 4):
            headers = {}
            mode = "wb"
            cur_offset = 0
            if resumed_bytes > 0:
                headers["Range"] = f"bytes={resumed_bytes}-"
                mode = "ab"
                cur_offset = resumed_bytes

            try:
                async with client.stream(
                    "GET",
                    str(res.download_url),
                    headers=headers,
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=25.0, read=45.0, write=30.0, pool=25.0),
                ) as stream:
                    last_status = stream.status_code
                    if stream.status_code == 429:
                        raw_ra = stream.headers.get("Retry-After")
                        sleep_s = min(60, int(str(raw_ra).strip())) if raw_ra and str(raw_ra).strip().isdigit() else 15 * attempt
                        await asyncio.sleep(sleep_s)
                        dl_retries += 1
                        last_err = "HTTP 429 rate limited during stream"
                        continue
                    if stream.status_code == 416:
                        # Server says range already full or invalid; reset .part and retry cleanly
                        part_path.unlink(missing_ok=True)
                        resumed_bytes = 0
                        dl_retries += 1
                        continue
                    if stream.status_code in (401, 403):
                        rec = DownloadAttemptRecord(
                            candidate_id=candidate.candidate_id,
                            reference_id=candidate.reference_id,
                            source_name=candidate.source_name,
                            source_model_id=candidate.source_model_id,
                            download_status="FAILED_AUTH",
                            download_url=res.download_url,
                            http_status=stream.status_code,
                            retry_count=dl_retries,
                            error_message=f"HTTP {stream.status_code} during asset download",
                            downloaded_at=now_iso,
                            provenance=provenance,
                        )
                        self.store.save_download_attempt(rec)
                        return rec
                    stream.raise_for_status()

                    if resumed_bytes > 0 and stream.status_code == 200:
                        # Server ignored Range and returned full file -> restart cleanly
                        mode = "wb"
                        cur_offset = 0

                    total_written = cur_offset
                    with part_path.open(mode) as fh:
                        async for chunk in stream.aiter_bytes(chunk_size=65536):
                            total_written += len(chunk)
                            if total_written > self.max_bytes:
                                fh.close()
                                part_path.unlink(missing_ok=True)
                                rec = DownloadAttemptRecord(
                                    candidate_id=candidate.candidate_id,
                                    reference_id=candidate.reference_id,
                                    source_name=candidate.source_name,
                                    source_model_id=candidate.source_model_id,
                                    download_status="FAILED_OVERSIZED",
                                    download_url=res.download_url,
                                    http_status=stream.status_code,
                                    byte_size=total_written,
                                    retry_count=dl_retries,
                                    error_message=f"Stream exceeded max_bytes ({self.max_bytes})",
                                    downloaded_at=now_iso,
                                    provenance=provenance,
                                )
                                self.store.save_download_attempt(rec)
                                self.store.record_stage5_rejection(candidate.candidate_id, "stream_download", rec.error_message or "")
                                return rec
                            fh.write(chunk)

                # Atomic promote .part -> dest_path
                part_path.replace(dest_path)
                sha = file_sha256(dest_path)
                actual_size = dest_path.stat().st_size

                extracted_mesh: Path | None = None
                if dest_path.suffix.lower() == ".zip":
                    extracted_mesh = _safe_extract_zip(dest_path, cand_dir / "extracted")
                else:
                    extracted_mesh = dest_path

                # Write full provenance manifest alongside staged file
                prov_path = _assert_inside_staging(cand_dir / f"{dest_path.stem}_provenance.json", self.staging_dir)
                prov_payload = {
                    **provenance,
                    "candidate_id": candidate.candidate_id,
                    "download_url": res.download_url,
                    "file_format": res.file_ext,
                    "byte_size": actual_size,
                    "sha256": sha,
                    "local_path": str(dest_path),
                    "extracted_mesh_path": str(extracted_mesh) if extracted_mesh else None,
                    "downloaded_at": now_iso,
                }
                prov_path.write_text(json.dumps(prov_payload, indent=2, ensure_ascii=False), encoding="utf-8")

                rec = DownloadAttemptRecord(
                    candidate_id=candidate.candidate_id,
                    reference_id=candidate.reference_id,
                    source_name=candidate.source_name,
                    source_model_id=candidate.source_model_id,
                    download_status="DOWNLOADED",
                    download_url=res.download_url,
                    resolved_format=res.file_ext,
                    declared_byte_size=res.declared_size,
                    byte_size=actual_size,
                    sha256=sha,
                    local_path=str(dest_path),
                    extracted_mesh_path=str(extracted_mesh) if extracted_mesh else None,
                    http_status=last_status,
                    resumed_partial_bytes=resumed_bytes,
                    retry_count=dl_retries,
                    downloaded_at=now_iso,
                    provenance=provenance,
                )
                self.store.save_download_attempt(rec)
                return rec
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"[:220]
                resumed_bytes = part_path.stat().st_size if part_path.exists() else 0
                dl_retries += 1
                await asyncio.sleep(1.5 * attempt)

        rec = DownloadAttemptRecord(
            candidate_id=candidate.candidate_id,
            reference_id=candidate.reference_id,
            source_name=candidate.source_name,
            source_model_id=candidate.source_model_id,
            download_status="FAILED_RATE_LIMIT" if last_status == 429 else "FAILED_NETWORK",
            download_url=res.download_url,
            http_status=last_status,
            resumed_partial_bytes=resumed_bytes,
            retry_count=dl_retries,
            error_message=last_err,
            downloaded_at=now_iso,
            provenance=provenance,
        )
        self.store.save_download_attempt(rec)
        return rec
