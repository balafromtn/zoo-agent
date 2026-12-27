# Master Prompt: Zoology Museum AI Enrichment & 3D Asset Agent (Local Ollama Edition)

## Role & Objective
Act as a Senior Python AI Systems Engineer. Build a production-grade, 100% free, open-source Python AI agent pipeline in this workspace to enrich a college Zoology Museum catalog (`Zoology Project - Museum Specimens.csv`, 519 rows / 426 unique items) using a **local Ollama LLM (`qwen3.5:4b`)** and free scientific REST APIs.

For every item, the agent must:
1. Clean, normalize, and deduplicate the 519 raw rows into unique canonical entities, then map all enriched results back to every original `Record_ID` in the final export.
2. Retrieve verified 3D models (page URL, iframe embed URL, license, attribution) AND download the actual `.glb`/`.gltf`/`.obj` files into a cleanly categorized local folder structure.
3. Retrieve trustable scientific articles with explicit source citations and live verified URLs (HTTP 200 check).
4. Retrieve real-time geographical location data (for biological species only) with coordinates, observation date, and verifiable source citation.
5. Generate a scientifically accurate museum description strictly between **95 and 105 words**, grounded only in retrieved facts, using local `qwen3.5:4b`.
6. Export final datasets to CSV, Excel (`.xlsx`), and JSON, plus a `needs_manual_review.csv` file for items missing 3D models or citations.

---

## Tech Stack (Local-First, $0 Cost, Zero LLM Rate Limits)
- **Language:** Python 3.11+
- **Local LLM Engine:** Ollama (`http://localhost:11434/api/chat`) running `qwen3.5:4b`
  - **Mandatory Local GPU Optimizations (6GB VRAM safe):**
    - `"think": False` (disables chain-of-thought overhead for fast batch throughput)
    - `"num_ctx": 4096` (prevents KV-cache VRAM spillover)
    - `"temperature": 0.3` (keeps taxonomic repair and summaries deterministic)
    - **`asyncio.Semaphore(1)`** strictly for Ollama calls so the GPU processes one prompt at a time without thrashing, while external REST APIs run concurrently.
- **HTTP & Async:** `httpx` (async client with retries, timeouts, exponential backoff, and URL verification)
- **Data & Export:** `pandas`, `openpyxl`
- **Caching & Resume:** `sqlite3` (local cache keyed by `canonical_key` so interrupted runs resume instantly)
- **Config:** `python-dotenv`

---

## Project Folder Structure to Create
```text
zoology_agent/
├── .env.example                 # OLLAMA_BASE_URL, OLLAMA_MODEL, SKETCHFAB_API_TOKEN
├── requirements.txt
├── README.md
├── main.py                      # CLI entrypoint (--pilot for 10 items, --full for all 426)
├── src/
│   ├── __init__.py
│   ├── config.py                # Paths, rate limits, Ollama & API settings
│   ├── cache.py                 # SQLite cache (read/write/resume)
│   ├── llm_client.py            # Shared local Ollama async client (Semaphore(1), think=False)
│   ├── cleaner.py               # Stage 1: Clean, fix typos, deduplicate, route tracks
│   ├── taxonomy.py              # GBIF Species Match API + local LLM typo repair fallback
│   ├── geo_agent.py             # iNaturalist + GBIF Occurrence API (real-time sightings)
│   ├── article_agent.py         # Crossref DOI + Wikipedia REST API + HTTP 200 verification
│   ├── model_3d_agent.py        # Sketchfab Data/Download API v3 + MorphoSource fallback
│   ├── writer_agent.py          # Strict 95-105 word description + Python word-count guardrail
│   └── exporter.py              # Map back to 519 Record_IDs + CSV/XLSX/JSON/Review export
└── zoology_output/
    ├── cache/
    │   └── agent_cache.sqlite
    ├── exports/
    │   ├── museum_enriched_519_rows.csv
    │   ├── museum_enriched_519_rows.xlsx
    │   ├── museum_unique_426_items.json
    │   └── needs_manual_review.csv
    └── models_3d/
        ├── Specimen/
        │   └── {Phylum_or_Group}/
        │       └── {canonical_slug}_{source}.{ext}
        ├── Model/
        │   └── {Phylum_or_Group}/
        │       └── {canonical_slug}_{source}.{ext}
        ├── Box_Specimen/
        └── Chart/
```

---

## Environment Configuration (`.env.example`)
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b
SKETCHFAB_API_TOKEN=your_free_sketchfab_token_here
# Optional:
MORPHOSOURCE_API_KEY=
```

---

## Detailed Pipeline Specifications

### Step 0: Local LLM Client (`src/llm_client.py`)
- Create a singleton async helper `query_ollama(client, prompt, system_prompt=None)` protected by `OLLAMA_SEMAPHORE = asyncio.Semaphore(1)`.
- Before starting a batch, run a quick health check against `GET {OLLAMA_BASE_URL}/api/tags` to verify Ollama is running and `qwen3.5:4b` is pulled.
- Always send:
  ```python
  {
      "model": OLLAMA_MODEL,
      "messages": messages,
      "stream": False,
      "think": False,
      "options": {"temperature": 0.3, "num_ctx": 4096}
  }
  ```

### Step 1: Cleaning, Normalization & Track Routing (`src/cleaner.py`)
- Read `Zoology Project - Museum Specimens.csv`.
- Strip embedded catalog notes such as `(also in 203,234,230)` and extra whitespace.
- Fix known phylum typos (e.g., `PHYLUM REPTALIA` -> `PHYLUM REPTILIA`).
- Deduplicate case-insensitively on cleaned `Item_Name` while preserving all associated `Record_ID`s.
- Route each unique item into one of three tracks:
  - **`Species`**: Biological specimens and single-species charts (runs Taxonomy + 3D + Articles + Real-Time Geo + Description).
  - **`Anatomy_Model`**: Skulls, skeletons, organs, box specimen collections, anatomical models (runs 3D + Articles + Description; skips Geo).
  - **`Chart_Concept`**: Biological processes, histological structures, life cycles, cell diagrams (runs 3D if available + Articles + Description; skips Geo).

### Step 2: Taxonomic Anchor (`src/taxonomy.py`)
- For `Species` track items, query `https://api.gbif.org/v1/species/match?name={item_name}`.
- If GBIF returns no exact match (e.g., typos or outdated genera like `OPHIOCEPHALUS` -> *Channa*), call `query_ollama()` passing both `Item_Name` and `Phylum_or_Group` to get the modern scientific name, then re-query GBIF.
- Store `Canonical_Name`, `Taxon_GBIF_Key`, and `Match_Type`.

### Step 3: Parallel Retrieval Agents
Run external APIs concurrently with `asyncio.gather` and polite rate limiting (`asyncio.Semaphore(3)` + jitter):

1. **3D Model Agent (`src/model_3d_agent.py`)**:
   - **Primary:** Sketchfab Data API v3 (`/v3/search?type=models&q={query}&downloadable=true`).
   - Extract `viewerUrl`, iframe embed URL (`https://sketchfab.com/models/{uid}/embed`), license, and author attribution.
   - Call `/v3/models/{uid}/download` to download the `.glb` (or `.gltf` zip) file directly into `zoology_output/models_3d/{Section_Type}/{Phylum_or_Group}/{slug}_sketchfab.{ext}`.
   - **Fallback:** If no downloadable model is found on Sketchfab, search non-downloadable Sketchfab models (`Embed_Only`) or query MorphoSource API for biological specimens/skulls. If still not found, mark `Model_Status = Not_Found` and log to `needs_manual_review.csv`.

2. **Trusted Article Agent (`src/article_agent.py`)**:
   - **Primary:** Crossref API (`https://api.crossref.org/works`) for peer-reviewed journal articles with DOI.
   - **Secondary/Fallback:** Wikipedia REST Summary API (`https://en.wikipedia.org/api/rest_v1/page/summary/{slug}`).
   - **Strict Guardrail:** Never let the LLM invent URLs or DOIs. Verify every returned URL with an async `HTTP HEAD/GET` check (`status_code == 200`).
   - Format a clear citation string showing exact source, publisher/platform, year/access date, and URL.

3. **Real-Time Geographical Location Agent (`src/geo_agent.py`)**:
   - **Only run for `Species` track.** For `Anatomy_Model` and `Chart_Concept`, set `Geo_Status = Not_Applicable`.
   - Query iNaturalist API (`https://api.inaturalist.org/v1/observations?q={canonical_name}&quality_grade=research&geo=true&per_page=1&order_by=observed_on`).
   - Fallback to GBIF Occurrence API (`https://api.gbif.org/v1/occurrence/search?taxonKey={gbif_key}&hasCoordinate=true&limit=1`).
   - Extract `Latest_Location_Name`, `Latitude`, `Longitude`, `Observation_Date`, `Geo_Source_URL`, and `Geo_Citation`.

### Step 4: 100-Word Description Synthesizer (`src/writer_agent.py`)
- Pass only verified metadata (canonical name, phylum, track, article title/snippet, location) to `query_ollama()`.
- Prompt for a single-paragraph zoological museum description covering taxonomy/type, morphology/structure, and habitat/significance.
- **Deterministic Validator:** Count words in Python (`len(text.split())`). If outside `95-105` words, automatically retry up to 3 times with the exact word count delta (free and fast locally).

### Step 5: Final Mapping & Export (`src/exporter.py`)
- Join the 426 enriched unique records back onto all 519 rows of `Zoology Project - Museum Specimens.csv` using `Canonical_Key`.
- Export:
  - `zoology_output/exports/museum_enriched_519_rows.csv`
  - `zoology_output/exports/museum_enriched_519_rows.xlsx`
  - `zoology_output/exports/museum_unique_426_items.json`
  - `zoology_output/exports/needs_manual_review.csv` (all rows where `Model_Status != Downloaded` or `Article_URL` is empty).

---

## Execution & Verification Plan (Follow Step-by-Step)
1. Scaffold the entire folder structure, `requirements.txt`, and `.env.example`.
2. Implement all modules in `src/` and `main.py` with clean logging and error handling.
3. Run a **10-item pilot test** (`python main.py --pilot`) covering `aurelia`, `sycon sponge`, `physalia`, `ophiocephalus`, `human skull`, `human skeleton male`, `fish heart - ventral`, `collection of beaks`, `mitosis in animals`, and `pigeon-digestive system`.
4. Verify that:
   - Ollama (`qwen3.5:4b`) responds with `think: False` and no VRAM errors.
   - The SQLite cache populates properly.
   - `.glb` files download into the right `models_3d/{Section_Type}/{Phylum_or_Group}/` folders.
   - All descriptions are strictly 95-105 words.
   - All URLs return HTTP 200.
5. Report the pilot test results and wait for my approval before running `python main.py --full`.