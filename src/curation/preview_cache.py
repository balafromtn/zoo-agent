"""Safe preview image retrieval, validation, perceptual hashing, and disk/SQLite caching.

Never downloads 3D model files or executes content.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
import logging
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import httpx
from PIL import Image, UnidentifiedImageError

from src.config import CACHE_DIR
from src.curation.store import CurationStore
from src.curation.verification_models import PreviewCacheEntry

logger = logging.getLogger(__name__)

PREVIEWS_CACHE_DIR = CACHE_DIR / "previews"
MAX_PREVIEW_BYTES = 5 * 1024 * 1024  # 5 MB strict ceiling
ALLOWED_MIME_PREFIXES = ("image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif")
MAX_IMAGE_DIM = 768  # Protects 6GB VRAM & 16GB RAM during vision inference


def normalize_preview_url(raw_url: str | None) -> str | None:
    """Validate scheme and prefer HTTPS when safe."""
    s = str(raw_url or "").strip()
    if not s:
        return None
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.scheme == "http":
        parsed = parsed._replace(scheme="https")
    return urlunparse(parsed)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) using Pillow for duplicate similarity."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.tobytes())
    bits = []
    stride = hash_size + 1
    for row in range(hash_size):
        offset = row * stride
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Return bit Hamming distance between two hex dHash strings."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def load_cached_image_base64(entry: PreviewCacheEntry) -> str | None:
    """Load cached resized preview JPEG bytes into base64 only when needed by Ollama."""
    if entry.fetch_status != "OK" or not entry.cached_image_path:
        return None
    p = Path(entry.cached_image_path)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


async def fetch_or_get_cached_preview(
    client: httpx.AsyncClient,
    store: CurationStore,
    raw_preview_url: str | None,
    cache_dir: Path = PREVIEWS_CACHE_DIR,
    timeout: float = 15.0,
) -> PreviewCacheEntry:
    """Safely retrieve and validate a preview image once per URL."""
    now = datetime.now(timezone.utc).isoformat()
    norm_url = normalize_preview_url(raw_preview_url)
    if not norm_url:
        return PreviewCacheEntry(
            preview_url=str(raw_preview_url or ""),
            fetch_status="UNAVAILABLE",
            error_message="No valid HTTP/HTTPS preview URL",
            fetched_at=now,
        )

    cached = store.get_cached_preview(norm_url)
    if cached is not None:
        # If OK and cached image file still exists (or was written previously), reuse immediately
        if cached.fetch_status != "OK" or (
            cached.cached_image_path and Path(cached.cached_image_path).exists()
        ):
            return cached

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        resp = await client.get(norm_url, timeout=timeout, follow_redirects=True)
    except Exception as exc:
        entry = PreviewCacheEntry(
            preview_url=norm_url,
            fetch_status="FETCH_FAILED",
            error_message=f"{type(exc).__name__}: {exc}"[:200],
            fetched_at=now,
        )
        store.upsert_preview_cache(entry)
        return entry

    if resp.status_code != 200:
        entry = PreviewCacheEntry(
            preview_url=norm_url,
            fetch_status="FETCH_FAILED",
            http_status=resp.status_code,
            error_message=f"HTTP {resp.status_code}",
            fetched_at=now,
        )
        store.upsert_preview_cache(entry)
        return entry

    ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    raw_bytes = resp.content
    if len(raw_bytes) > MAX_PREVIEW_BYTES:
        entry = PreviewCacheEntry(
            preview_url=norm_url,
            fetch_status="TOO_LARGE",
            http_status=200,
            content_type=ctype or None,
            byte_size=len(raw_bytes),
            error_message=f"Preview exceeds {MAX_PREVIEW_BYTES} bytes",
            fetched_at=now,
        )
        store.upsert_preview_cache(entry)
        return entry

    if ctype and not any(ctype.startswith(pfx) for pfx in ALLOWED_MIME_PREFIXES):
        entry = PreviewCacheEntry(
            preview_url=norm_url,
            fetch_status="UNSUPPORTED_FORMAT",
            http_status=200,
            content_type=ctype,
            byte_size=len(raw_bytes),
            error_message=f"Unsupported Content-Type: {ctype}",
            fetched_at=now,
        )
        store.upsert_preview_cache(entry)
        return entry

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                raise UnidentifiedImageError("Zero-dimension image")
            dhash = compute_dhash(rgb)
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            rgb.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
            out_path = cache_dir / f"{sha256}.jpg"
            if not out_path.exists():
                rgb.save(out_path, format="JPEG", quality=85, optimize=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        entry = PreviewCacheEntry(
            preview_url=norm_url,
            fetch_status="UNSUPPORTED_FORMAT",
            http_status=200,
            content_type=ctype or None,
            byte_size=len(raw_bytes),
            error_message=f"Invalid image payload: {exc}"[:200],
            fetched_at=now,
        )
        store.upsert_preview_cache(entry)
        return entry

    entry = PreviewCacheEntry(
        preview_url=norm_url,
        fetch_status="OK",
        http_status=200,
        content_type=ctype or "image/jpeg",
        byte_size=len(raw_bytes),
        width=w,
        height=h,
        image_sha256=sha256,
        perceptual_hash=dhash,
        cached_image_path=str(out_path),
        fetched_at=now,
    )
    store.upsert_preview_cache(entry)
    return entry
