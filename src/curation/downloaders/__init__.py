"""Source-specific controlled 3D downloaders (Stage B/C — staging only)."""

from .base import DownloadResolution, SourceDownloadAdapter
from .manager import STAGING_PILOT_DIR, DownloadManager, file_sha256
from .morphosource import MorphoSourceDownloadAdapter
from .sketchfab import SketchfabDownloadAdapter
from .smithsonian import SmithsonianDownloadAdapter

__all__ = [
    "DownloadManager",
    "DownloadResolution",
    "MorphoSourceDownloadAdapter",
    "STAGING_PILOT_DIR",
    "SketchfabDownloadAdapter",
    "SmithsonianDownloadAdapter",
    "SourceDownloadAdapter",
    "file_sha256",
]
