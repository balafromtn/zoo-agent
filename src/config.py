"""Centralized configuration for the Zoology Museum AI Enrichment Agent."""

from __future__ import annotations

import os
import re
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
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
OLLAMA_THINK = False
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))

# External API tokens / credentials
_raw_sketchfab = os.getenv("SKETCHFAB_API_TOKEN", "").strip()
SKETCHFAB_API_TOKEN = (
    "" if _raw_sketchfab.lower() in {"", "your_free_sketchfab_token_here"} else _raw_sketchfab
)
MORPHOSOURCE_API_KEY = os.getenv("MORPHOSOURCE_API_KEY", "").strip()
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "zoology-museum-agent@example.edu").strip()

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


def sanitize_folder_name(value: str, default: str = "UNSPECIFIED") -> str:
    """Convert a section or phylum label into a safe cross-platform folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_")
    return cleaned or default


def slugify(value: str, default: str = "item") -> str:
    """Convert an item name into a lowercase ASCII filename slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower().strip()).strip("_")
    return cleaned[:80] or default
