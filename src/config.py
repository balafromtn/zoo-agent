"""Centralized configuration for the Zoology Museum AI Enrichment Agent."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_CSV = BASE_DIR / "Zoology Project - Museum Specimens.csv"

OUTPUT_DIR = BASE_DIR / "zoology_output"
CACHE_DIR = OUTPUT_DIR / "cache"
CACHE_DB = CACHE_DIR / "agent_cache.sqlite"
LOGS_DIR = OUTPUT_DIR / "logs"
LOG_FILE = LOGS_DIR / "zoology_agent.log"
EXPORTS_DIR = OUTPUT_DIR / "exports"
MODELS_3D_DIR = OUTPUT_DIR / "models_3d"

SECTION_FOLDERS = ("Specimen", "Model", "Box_Specimen", "Chart")

# Local Ollama settings (6 GB VRAM safe)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
OLLAMA_MODEL_VERSION_OVERRIDE = os.getenv("OLLAMA_MODEL_VERSION", "").strip()
OLLAMA_MODEL_VERSION = OLLAMA_MODEL_VERSION_OVERRIDE or f"unverified-tag:{OLLAMA_MODEL}"
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
OLLAMA_THINK = False
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
OLLAMA_JSON_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_JSON_TIMEOUT_SECONDS", "120"))

_RESOLVED_OLLAMA_MODEL: str = ""
_RESOLVED_OLLAMA_DIGEST: str = ""


def set_resolved_ollama_digest(digest: str, *, model_name: str | None = None) -> str:
    """Record resolved Ollama model digest once (avoiding per-inference /api/tags polls)."""
    global _RESOLVED_OLLAMA_MODEL, _RESOLVED_OLLAMA_DIGEST
    clean_digest = str(digest or "").strip()
    target_model = (model_name or OLLAMA_MODEL).strip()
    _RESOLVED_OLLAMA_MODEL = target_model
    _RESOLVED_OLLAMA_DIGEST = clean_digest
    return get_effective_ollama_model_version(target_model)


def get_effective_ollama_model_version(model_name: str | None = None) -> str:
    """Return explicit env override, resolved Ollama digest identity, or explicit unverified-tag fallback."""
    if OLLAMA_MODEL_VERSION_OVERRIDE:
        return OLLAMA_MODEL_VERSION_OVERRIDE
    target_model = (model_name or OLLAMA_MODEL).strip()
    if _RESOLVED_OLLAMA_DIGEST and (
        _RESOLVED_OLLAMA_MODEL == target_model
        or _RESOLVED_OLLAMA_MODEL == f"{target_model}:latest"
        or _RESOLVED_OLLAMA_MODEL.split(":")[0] == target_model.split(":")[0]
    ):
        return f"{target_model}@{_RESOLVED_OLLAMA_DIGEST[:16]}"
    return f"unverified-tag:{target_model}"

# External API tokens / credentials
_raw_sketchfab = os.getenv("SKETCHFAB_API_TOKEN", "").strip()
SKETCHFAB_API_TOKEN = (
    "" if _raw_sketchfab.lower() in {"", "your_free_sketchfab_token_here"} else _raw_sketchfab
)
MORPHOSOURCE_API_KEY = os.getenv("MORPHOSOURCE_API_KEY", "").strip()
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "zoology-museum-agent@example.edu").strip()
BLENDER_EXECUTABLE = os.getenv("BLENDER_EXECUTABLE", "").strip()

# HTTP & concurrency settings
API_CONCURRENCY = 3
API_TIMEOUT_SECONDS = 25.0
DOWNLOAD_TIMEOUT_SECONDS = 120.0
MAX_RETRIES = 3
RATE_LIMIT_JITTER = (0.15, 0.45)

USER_AGENT = f"ZoologyMuseumAgent/1.0 (mailto:{CONTACT_EMAIL})"

# Strict description word-count window
DESC_MIN_WORDS = 95
DESC_MAX_WORDS = 105
DESC_MAX_RETRIES = 6

# Exact 10-item pilot suite specified in the master prompt
PILOT_ITEMS = [
    "aurelia",
    "sycon sponge",
    "physalia",
    "ophiocephalus",
    "human skull",
    "human skeleton male",
    "fish heart - ventral",
    "collection of beaks",
    "mitosis in animals",
    "pigeon-digestive system",
]


def ensure_directories() -> None:
    """Create all required output directories if they do not already exist."""
    for path in (OUTPUT_DIR, CACHE_DIR, LOGS_DIR, EXPORTS_DIR, MODELS_3D_DIR):
        path.mkdir(parents=True, exist_ok=True)
    for section in SECTION_FOLDERS:
        (MODELS_3D_DIR / section).mkdir(parents=True, exist_ok=True)


def configure_logging(
    *,
    include_file: bool = True,
    level: int = logging.INFO,
) -> None:
    """Configure consistent console + rotating-file logging across CLI runners."""
    ensure_directories()
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if include_file:
        handlers.append(
            RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        )
    for h in handlers:
        h.setLevel(level)
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def validate_config() -> dict[str, Any]:
    """Return non-secret configuration readiness summary for preflight checks."""
    return {
        "base_dir": str(BASE_DIR),
        "output_dir": str(OUTPUT_DIR),
        "ollama_base_url": OLLAMA_BASE_URL,
        "ollama_model": OLLAMA_MODEL,
        "sketchfab_configured": bool(SKETCHFAB_API_TOKEN),
        "morphosource_configured": bool(MORPHOSOURCE_API_KEY),
        "blender_executable_env_set": bool(BLENDER_EXECUTABLE),
    }


def sanitize_folder_name(value: str, default: str = "UNSPECIFIED") -> str:
    """Convert a section or phylum label into a safe cross-platform folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_")
    return cleaned or default


def slugify(value: str, default: str = "item") -> str:
    """Convert an item name into a lowercase ASCII filename slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower().strip()).strip("_")
    return cleaned[:80] or default
