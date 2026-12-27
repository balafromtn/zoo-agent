# Zoology Museum AI Enrichment & 3D Asset Agent (Local Ollama Edition)

Local-first, \$0-cost Python AI agent pipeline that enriches the college Zoology Museum catalog (`Zoology Project - Museum Specimens.csv`, 519 raw rows) using a local Ollama LLM (`qwen3.5:4b`) and free scientific REST APIs.

## Features
- **Stage 1 (`src/cleaner.py`)**: Strips embedded catalog notes (e.g., `(also in 203,234,230)`, `(see271)`), normalizes whitespace, fixes known phylum typos (`PHYLUM REPTALIA` → `PHYLUM REPTILIA`), deduplicates case-insensitively across all 519 rows (preserving every `Record_ID`), and routes each unique entity into `Species`, `Anatomy_Model`, or `Chart_Concept`.
- **Stage 2 (`src/taxonomy.py`)**: Anchors `Species` items via the GBIF Species Match API with a local `qwen3.5:4b` typo/synonym repair fallback.
- **Stage 3 (Parallel Retrieval)**:
  - **3D Models (`src/model_3d_agent.py`)**: Sketchfab Data API v3 search + authenticated `.glb`/`.gltf` download into `zoology_output/models_3d/{Section_Type}/{Phylum_or_Group}/`, with non-downloadable Sketchfab embed and MorphoSource fallbacks.
  - **Trusted Articles (`src/article_agent.py`)**: Crossref DOI journal search + Wikipedia REST Summary API fallback, with strict live HTTP 200 verification.
  - **Real-Time Geo (`src/geo_agent.py`)**: iNaturalist research-grade sightings + GBIF Occurrence API fallback (strictly for `Species` track items).
- **Stage 4 (`src/writer_agent.py`)**: Generates single-paragraph museum descriptions strictly between **95 and 105 words** using only retrieved metadata, enforced with a deterministic Python word-count validator (up to 3 corrective retries).
- **Stage 5 (`src/exporter.py`)**: Maps enriched canonical records back onto all 519 original `Record_ID` rows and exports:
  - `zoology_output/exports/museum_enriched_519_rows.csv`
  - `zoology_output/exports/museum_enriched_519_rows.xlsx`
  - `zoology_output/exports/museum_unique_426_items.json` (contains exact deduplicated canonical items)
  - `zoology_output/exports/needs_manual_review.csv`
- **Resumable Cache (`src/cache.py`)**: SQLite database (`zoology_output/cache/agent_cache.sqlite`) keyed by `canonical_key`.

## Setup
1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your free Sketchfab API token to enable `.glb`/`.gltf` downloads:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Ensure Ollama is running with `qwen3.5:4b` pulled:
   ```powershell
   ollama list
   ```

## Usage
- **10-item pilot test:**
  ```powershell
  python main.py --pilot
  ```
- **Full catalog run:**
  ```powershell
  python main.py --full
  ```
- **Force refresh cached items:**
  ```powershell
  python main.py --pilot --refresh
  ```

## Local GPU Optimizations (6 GB VRAM safe)
- `"think": False` disables chain-of-thought overhead.
- `"num_ctx": 4096` prevents KV-cache spillover.
- `"temperature": 0.3` keeps taxonomic repair and descriptions grounded.
- `asyncio.Semaphore(1)` serializes Ollama requests while external REST APIs run concurrently under `asyncio.Semaphore(3)`.
