# Zoo Agent — Virtual Zoological Museum 3D Curation System

AI-assisted scientific 3D asset discovery, multi-stage verification, technical geometry inspection, presentation optimization, and manual curator review pipeline for the Virtual Zoological Museum (`391` reference catalogue records; `362` eligible 3D candidates).

## Architecture Overview
- **Authoritative Input:** `Museum_Ready_to_Scrape_Reference.xlsx` (`391` curated entries: `362` 3D model candidates, `14` excluded 2D charts, `15` collection manual inspection entries).
- **Authoritative Database:** `zoology_output/cache/agent_cache.sqlite` (resumable 16-table SQLite store).
- **Local Vision & Semantics:** Ollama (`qwen3.5:4b`) with `OLLAMA_THINK = False` and single-slot concurrency safe for 6 GB VRAM.
- **Technical Geometry Validation & Rendering:** `trimesh` + headless Blender 5.3.1 (`src/curation/blender_inspect.py`, `src/curation/blender_optimize.py`, shared `src/curation/blender_common.py`).
- **Project Documentation:** Start with [project_docs/PROJECT_CONTEXT.md](project_docs/PROJECT_CONTEXT.md), [project_docs/CURRENT_STATE.md](project_docs/CURRENT_STATE.md), [project_docs/ARCHITECTURE.md](project_docs/ARCHITECTURE.md), and [project_docs/NEXT_TASK.md](project_docs/NEXT_TASK.md).

## Setup
```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt      # for running pytest
Copy-Item .env.example .env            # configure SKETCHFAB_API_TOKEN & MORPHOSOURCE_API_KEY
```

## Active Curation & Audit Workflows
- **Run Full Test Suite:**
  ```powershell
  python -m pytest tests/ -v
  ```
- **Collection Coverage Audit (read-only 362-record matrix & Batch 003 shortlist):**
  ```powershell
  python run_collection_coverage_audit.py
  ```
- **Prepare & Record Individual Batch 002 Curator Decisions:**
  ```powershell
  python prepare_phase6_2_4_review.py
  python record_curator_decision.py --reference-id <MUS-XXX> --source-model-id <ID> --decision APPROVED --asset-variant <VARIANT> --curator "<NAME>" --notes "<REASON>" --confirm
  ```
- **Historical Phase Runners (`scripts/run_phase2.py` – `scripts/run_phase6_2_3_optimization.py`)** remain preserved under `scripts/` for reproducible execution, and legacy v1 enrichment scripts (`main.py`, `scripts/backfill_3d.py`, `requirements-legacy.txt`) remain intact as archival provenance.
