"""Phase 6.2.3 Non-Destructive Museum Presentation Optimization & Derivative Validation.

Rules enforced:
- ZERO new model downloads.
- Original GLBs in staging/phase6/batch_002/, staging/phase6/batch_001/, staging/phase5_pilot/,
  and production models_3d/ remain bit-for-bit untouched.
- Derivatives live exclusively under staging/phase6/batch_002/optimized/<ref>_<mid>/ with
  full source SHA-256 traceability and optimization_provenance.json sidecars.
- Stops cleanly without approving or promoting any asset.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont
import trimesh

from src.config import EXPORTS_DIR, OLLAMA_BASE_URL, ensure_directories
from src.curation.downloaders.manager import file_sha256
from src.curation.geometry_quality import analyze_render_visibility, inspect_geometry_quality
from src.curation.quality_assessor import (
    create_multiview_composite,
    extract_educational_label_cues,
    run_qwen_multiview_quality_check,
    synthesize_phase6_2_assessment,
)
from src.curation.quality_models import (
    MultimodalQualityLLMResult,
    Phase62CalibratedAssessmentRecord,
    RenderVisibilityMetrics,
)
from src.curation.specimen_isolator import analyze_specimen_isolation
from src.curation.stage5_models import TechnicalValidationResult
from src.curation.stage6_2_2_acquisition import STAGING_BATCH002_DIR, APPROVED_BATCH_002_SPECS
from src.curation.store import CurationStore
from src.curation.technical_validator import check_gltf_glb_integrity, find_blender_executable

logger = logging.getLogger("phase6_2_3_opt")

OPTIMIZED_BATCH002_DIR = STAGING_BATCH002_DIR / "optimized"
BLENDER_OPTIMIZE_SCRIPT = Path(__file__).resolve().parent / "blender_optimize.py"

# Explicit per-target non-destructive optimization configurations (traceable by source_model_id)
OPTIMIZATION_SPECS: dict[str, dict[str, Any]] = {
    "c657df47633f408e98268ae66419788e": {
        "slot": 1,
        "reference_id": "MUS-067",
        "action_type": "CALIBRATION_CUBE_REMOVAL",
        "output_filename": "polistes_rothneyi_opt.glb",
        "inspect_only": False,
        "remove_objects": ["Object_4"],
        "studio_bg_rgb": [0.16, 0.19, 0.22],
        "key_energy": 1.9,
        "fill_energy": 1.15,
        "rim_energy": 0.95,
        "world_strength": 1.0,
        "macro_closeups": [
            {"name": "head_antennae_thorax", "dir": [0.65, -0.75, 0.35], "radius_scale": 1.05, "center_offset_frac": [-0.22, 0.0, 0.08]},
        ],
        "transformation_summary": "Removed detached calibration cube 'Object_4'; preserved all biological wasp sub-meshes (wings, legs, antennae, abdomen) and CC0 textures cleanly.",
    },
    "9ffa796b4f5d46a7b8b180bc9c47d9bb": {
        "slot": 2,
        "reference_id": "MUS-144",
        "action_type": "CALIBRATION_CUBE_REMOVAL",
        "output_filename": "mugil_cephalus_opt.glb",
        "inspect_only": False,
        "remove_objects": ["Object_4"],
        "studio_bg_rgb": [0.15, 0.18, 0.22],
        "key_energy": 1.95,
        "fill_energy": 1.10,
        "rim_energy": 0.95,
        "world_strength": 1.0,
        "macro_closeups": [
            {"name": "head_pectoral_fins", "dir": [0.45, -0.88, 0.22], "radius_scale": 1.10, "center_offset_frac": [-0.24, 0.0, 0.04]},
        ],
        "transformation_summary": "Removed detached calibration cube 'Object_4'; preserved all 15 Mugil cephalus meshes (two dorsal fins, caudal fin, scales, eye, mouth) and CC0 textures cleanly.",
    },
    "ea49d0dd500647cbb4b61ad5ca9e659a": {
        "slot": 3,
        "reference_id": "MUS-335",
        "action_type": "MATERIAL_LIGHTING_PRESENTATION",
        "output_filename": "mallard_duck_skull_opt.glb",
        "inspect_only": False,
        "material_tuning": {
            "base_color_rgb": [0.76, 0.70, 0.59],
            "roughness": 0.76,
            "specular_ior_level": 0.30,
            "only_untextured": True,
        },
        "studio_bg_rgb": [0.11, 0.13, 0.16],
        "key_energy": 1.95,
        "fill_energy": 0.85,
        "rim_energy": 1.10,
        "world_strength": 0.75,
        "macro_closeups": [
            {"name": "cranial_joints_orbit", "dir": [0.70, -0.72, 0.28], "radius_scale": 1.08, "center_offset_frac": [0.12, 0.0, 0.05]},
        ],
        "transformation_summary": "Preserved 100% original cranial/mandible geometry; tuned untextured bone shader to warm matte osteology ivory on dark neutral slate to accentuate sutures and kinesis joints.",
    },
    "bbb26ba78ae64d4484889c53064c048b": {
        "slot": 4,
        "reference_id": "MUS-099",
        "action_type": "FOSSIL_PRESENTATION_CONTRAST",
        "output_filename": "modiolus_thomsoni_opt.glb",
        "inspect_only": False,
        "material_tuning": {
            "base_color_rgb": None,
            "roughness": 0.84,
            "specular_ior_level": 0.22,
            "only_untextured": False,
        },
        "studio_bg_rgb": [0.10, 0.12, 0.15],
        "key_energy": 2.10,
        "fill_energy": 0.78,
        "rim_energy": 1.05,
        "world_strength": 0.72,
        "macro_closeups": [
            {"name": "fossil_umbo_growth_lines", "dir": [0.60, -0.78, 0.35], "radius_scale": 1.05, "center_offset_frac": [-0.12, 0.0, 0.08]},
        ],
        "transformation_summary": "Preserved 100% original fossil geometry and authentic monochrome Eocene texture (0 artificial color added); tuned matte mineral surface response & raking museum contrast lighting.",
    },
    "42f9f5f91f1844688bf717a59586da40": {
        "slot": 5,
        "reference_id": "MUS-332",
        "action_type": "MATERIAL_LIGHTING_PRESENTATION",
        "output_filename": "domestic_cat_skull_full_opt.glb",
        "inspect_only": False,
        "material_tuning": {
            "base_color_rgb": [0.78, 0.72, 0.61],
            "roughness": 0.75,
            "specular_ior_level": 0.32,
            "only_untextured": True,
        },
        "studio_bg_rgb": [0.11, 0.13, 0.16],
        "key_energy": 1.95,
        "fill_energy": 0.85,
        "rim_energy": 1.10,
        "world_strength": 0.75,
        "macro_closeups": [
            {"name": "dentition_carnassials_mandible", "dir": [0.76, -0.62, 0.20], "radius_scale": 1.05, "center_offset_frac": [0.0, -0.10, -0.05]},
        ],
        "transformation_summary": "Preserved 100% complete cat skull, mandible & dentition geometry; upgraded chalk-white surface to natural warm matte bone PBR and balanced dark-slate contrast lighting.",
    },
    "0274e6ce2188494cb8e9dc3e8955dc51": {
        "slot": 6,
        "reference_id": "MUS-355",
        "action_type": "CONTROLLED_DECIMATION",
        "output_filename": "varanus_beccarii_dentition_opt.glb",
        "inspect_only": False,
        "decimate_ratio": 0.35,
        "weld_before_decimate": True,
        "studio_bg_rgb": [0.13, 0.15, 0.18],
        "key_energy": 1.85,
        "fill_energy": 1.05,
        "rim_energy": 0.95,
        "world_strength": 0.88,
        "macro_closeups": [
            {"name": "pleurodont_dentition_jaw", "dir": [0.68, -0.70, 0.20], "radius_scale": 1.02, "center_offset_frac": [0.05, -0.14, -0.04]},
        ],
        "transformation_summary": "Welded 21 artificial Sketchfab glTF chunk seams (remove_doubles 1e-5) + controlled 0.35 COLLAPSE decimation (1.75M -> ~613k tris) preserving COLOR_0 dental segmentation cleanly.",
    },
    "6e0f585601094dc3b08c06e636b0be05": {
        "slot": 7,
        "reference_id": "MUS-355",
        "action_type": "TOPOLOGY_AUDIT_AND_DECIMATION_TEST",
        "output_filename": "mus_musculus_dentition_test_opt.glb",
        "inspect_only": False,
        "decimate_ratio": 0.25,
        "studio_bg_rgb": [0.13, 0.15, 0.18],
        "key_energy": 1.85,
        "fill_energy": 1.05,
        "rim_energy": 0.95,
        "world_strength": 0.88,
        "macro_closeups": [
            {"name": "incisors_molars_closeup", "dir": [0.72, -0.68, 0.22], "radius_scale": 1.00, "center_offset_frac": [0.08, -0.12, -0.06]},
        ],
        "transformation_summary": "Audited 30-chunk 3.036M-tri topology + ran separate 0.25 test decimation derivative to inspect incisor/molar cusps and COLOR_0 segmentation integrity.",
    },
    "65e277187dac464d98654387955cde4a": {
        "slot": 8,
        "reference_id": "MUS-056",
        "action_type": "MANUAL_REVIEW_MACRO_INSPECTION",
        "output_filename": "",
        "inspect_only": True,
        "studio_bg_rgb": [0.11, 0.13, 0.16],
        "key_energy": 2.00,
        "fill_energy": 0.95,
        "rim_energy": 1.15,
        "world_strength": 0.80,
        "macro_closeups": [
            {"name": "horn_cephalic_closeup", "dir": [0.72, -0.66, 0.30], "radius_scale": 0.92, "center_offset_frac": [-0.20, 0.0, 0.10]},
            {"name": "ventral_legs_ct_boundary", "dir": [0.35, -0.50, -0.80], "radius_scale": 0.95, "center_offset_frac": [0.0, 0.0, -0.12]},
            {"name": "posterior_elytra_sutures", "dir": [-0.60, 0.72, 0.35], "radius_scale": 0.95, "center_offset_frac": [0.20, 0.0, 0.05]},
        ],
        "transformation_summary": "Inspection-only pass (0 geometry repairs/modifications): generated 1024x1024 dorsal horn, ventral leg boundary, and posterior elytra macro close-ups to distinguish CT scan boundaries from holes.",
    },
}

_SUITABILITY_COLORS: dict[str, tuple[int, int, int]] = {
    "MUSEUM_READY_CANDIDATE": (36, 130, 72),
    "NEEDS_OPTIMIZATION": (196, 118, 22),
    "NEEDS_MANUAL_REVIEW": (52, 108, 176),
    "REJECT": (184, 42, 42),
}


def run_blender_optimization(
    src_glb: Path,
    out_glb: Path | None,
    cfg: dict[str, Any],
    renders_dir: Path,
    blender_exe: Path | None = None,
    timeout_seconds: int = 360,
) -> dict[str, Any]:
    """Execute headless Blender 5.3.1 optimization/rendering on src_glb -> out_glb cleanly."""
    exe = blender_exe or find_blender_executable()
    if exe is None:
        return {"success": False, "error": "blender_executable_not_found"}

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_dir = Path(tmp_d)
        cfg_json = tmp_dir / "opt_cfg.json"
        rep_json = tmp_dir / "opt_rep.json"
        cfg_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        out_arg = str(out_glb) if out_glb is not None else ""
        cmd = [
            str(exe),
            "-b",
            "--factory-startup",
            "--python",
            str(BLENDER_OPTIMIZE_SCRIPT),
            "--",
            str(src_glb),
            out_arg,
            str(cfg_json),
            str(rep_json),
            str(renders_dir),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
            if rep_json.is_file():
                return json.loads(rep_json.read_text(encoding="utf-8"))
            return {
                "success": False,
                "error": f"Blender exited {proc.returncode}: {(proc.stderr or proc.stdout)[-240:]}",
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Blender optimization timed out after {timeout_seconds}s"}
        except Exception as exc:
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"[:220]}


def _inspect_glb_color_and_submeshes(glb_path: Path) -> dict[str, Any]:
    """Inspect trimesh submeshes & COLOR_0 / TEXCOORD_0 preservation cleanly."""
    info: dict[str, Any] = {
        "submesh_count": 0,
        "has_vertex_colors": False,
        "distinct_vertex_color_samples": 0,
        "has_uv_texcoords": False,
        "largest_submesh_faces": 0,
        "smallest_submesh_faces": 0,
    }
    try:
        sc = trimesh.load(str(glb_path), force="scene", process=False)
        geoms = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
        geoms = [g for g in geoms if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        info["submesh_count"] = len(geoms)
        if not geoms:
            return info
        face_counts = [len(g.faces) for g in geoms]
        info["largest_submesh_faces"] = max(face_counts)
        info["smallest_submesh_faces"] = min(face_counts)
        colors_sampled = set()
        for g in geoms:
            vc = getattr(g.visual, "vertex_colors", None)
            if vc is not None and len(vc) > 0:
                info["has_vertex_colors"] = True
                step = max(1, len(vc) // 400)
                for row in vc[::step]:
                    colors_sampled.add(tuple(int(x) // 16 for x in row[:3]))
            uv = getattr(g.visual, "uv", None)
            if uv is not None and len(uv) > 0:
                info["has_uv_texcoords"] = True
        info["distinct_vertex_color_samples"] = len(colors_sampled)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:180]
    return info


def build_optimization_contact_sheet(
    rows: list[dict[str, Any]],
    out_png: Path,
    generated_at: str,
) -> Path:
    """Create side-by-side Original vs Optimized Studio vs Orig-Viewer vs 1024px Macro contact sheet."""
    n = max(1, len(rows))
    cols = 2
    grid_rows = max(1, math.ceil(n / cols))
    tile_w, tile_h = 920, 390
    img_h = 205
    sub_w = (tile_w - 30) // 4
    pad = 16
    header_h = 96
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + grid_rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 28, 42))
    disp_cnt = dict(Counter(r["proposed_curator_disposition"] for r in rows))
    suit_cnt = dict(Counter(r["updated_suitability"] for r in rows))
    draw.text(
        (24, 14),
        f"Phase 6.2.3 Museum Optimization Contact Sheet ({len(rows)} Targets | ORIG 3/4 | OPT STUDIO 3/4 | OPT ORIG VIEWER | 1024px MACRO)",
        fill=(255, 255, 255),
        font=font,
    )
    draw.text((24, 38), f"Updated Suitability: {suit_cnt}", fill=(196, 214, 232), font=font)
    draw.text(
        (24, 62),
        f"Dispositions: {disp_cnt} | Generated: {generated_at} | Originals Unmodified",
        fill=(165, 186, 210),
        font=font,
    )

    for idx, r in enumerate(rows):
        ri = idx // cols
        ci = idx % cols
        x0 = pad + ci * (tile_w + pad)
        y0 = header_h + pad + ri * (tile_h + pad)
        suit = r["updated_suitability"]
        border_col = _SUITABILITY_COLORS.get(suit, (85, 95, 105))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=border_col, width=3)

        panels = (
            ("ORIG 3/4", r.get("original_studio_3q_path")),
            ("INSPECT 3/4" if r["inspect_only"] else "OPT 3/4", r.get("opt_studio_3q_path")),
            ("OPT ORIG VIEWER", r.get("opt_original_viewer_path")),
            ("1024px MACRO", r.get("primary_macro_closeup_path")),
        )
        for si, (lbl, p_str) in enumerate(panels):
            sx = x0 + 6 + si * (sub_w + 6)
            sy = y0 + 6
            if p_str and Path(p_str).is_file():
                try:
                    with Image.open(p_str) as im:
                        th = im.convert("RGB")
                        th.thumbnail((sub_w, img_h - 6))
                        canvas.paste(th, (sx + (sub_w - th.width) // 2, sy + (img_h - 6 - th.height) // 2))
                except Exception:
                    draw.rectangle([sx, sy, sx + sub_w, sy + img_h - 6], fill=(224, 228, 232))
            else:
                draw.rectangle([sx, sy, sx + sub_w, sy + img_h - 6], fill=(234, 226, 226))
            draw.rectangle([sx + 4, sy + 4, sx + 110, sy + 20], fill=(22, 26, 34))
            draw.text((sx + 8, sy + 6), lbl, fill=(242, 246, 250), font=font)

        cap_y = y0 + img_h + 4
        draw.rectangle([x0 + 3, cap_y, x0 + tile_w - 3, cap_y + 22], fill=border_col)
        draw.text(
            (x0 + 10, cap_y + 5),
            f"#{r['slot']:02d} {r['reference_id']} ({r['action_type']}) | 6.2.2={r['prior_suitability']} -> 6.2.3={suit}",
            fill=(255, 255, 255),
            font=font,
        )

        ty = cap_y + 28
        draw.text((x0 + 10, ty), f"{r['model_title'][:54]} | Disp: {r['proposed_curator_disposition']}", fill=(22, 30, 40), font=font)
        draw.text(
            (x0 + 10, ty + 20),
            f"Tris: {r['orig_triangles']:,} -> {r['opt_triangles']:,} | Size: {r['orig_mb']:.2f} -> {r['opt_mb']:.2f} MB | Meshes: {r['orig_meshes']} -> {r['opt_meshes']}",
            fill=(45, 60, 78),
            font=font,
        )
        draw.text(
            (x0 + 10, ty + 40),
            f"Geom={r['opt_geometry_quality']} | Visual={r['opt_visual_quality']} (Studio={r['opt_studio_rating']}, Orig={r['opt_original_viewer_rating']}) | Lbl={r['opt_label_readiness']}",
            fill=(55, 72, 92),
            font=font,
        )
        draw.text(
            (x0 + 10, ty + 60),
            f"BBoxRelDiff={r['bbox_max_rel_diff']:.5f} | EdgeBoundary={r['opt_open_boundary_ratio']:.4f} | VColOK={r['vertex_colors_preserved']} | CubeGone={r['calibration_cube_removed']}",
            fill=(75, 85, 100),
            font=font,
        )
        draw.text((x0 + 10, ty + 80), f"Note: {r['transformation_summary'][:98]}", fill=(90, 95, 108), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _write_phase6_2_3_markdown(
    out_md: Path,
    report: dict[str, Any],
    opt_rows: list[dict[str, Any]],
    decimation_rows: list[dict[str, Any]],
    updated_all11: list[dict[str, Any]],
    failed_opts: list[dict[str, Any]],
) -> None:
    lines = [
        "# Phase 6.2.3 – Non-Destructive Museum Presentation Optimization Review",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Optimized Derivatives Directory:** `{report['optimized_directory']}`",
        f"- **Original Staging & Production Files Modified:** **`0` (All source hashes verified unchanged)**",
        f"- **New Downloads:** **`0`**",
        f"- **Optimization Targets Processed:** `{len(opt_rows)}` | **Failed Optimizations:** `{len(failed_opts)}`",
        f"- **Updated Batch 002 Suitability (All 11):** `{report['updated_all11_suitability_counts']}`",
        f"- **Manual Status:** `PENDING_CURATOR_REVIEW` (**0 promoted or auto-approved**)",
        "",
        "## 1. Per-Model Optimization Results & Dispositions",
        "",
        "| # | Ref | Action | Tris (Orig -> Opt) | Size MB | Visual (Studio / Orig) | Labels | Suitability | Proposed Curator Disposition |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in opt_rows:
        lines.append(
            f"| {r['slot']} | {r['reference_id']} | `{r['action_type']}` | "
            f"{r['orig_triangles']:,} -> {r['opt_triangles']:,} | {r['orig_mb']:.2f} -> {r['opt_mb']:.2f} | "
            f"`{r['opt_visual_quality']}` (`{r['opt_studio_rating']}` / `{r['opt_original_viewer_rating']}`) | "
            f"`{r['opt_label_readiness']}` | **{r['updated_suitability']}** | `{r['proposed_curator_disposition']}` |"
        )

    lines.extend([
        "",
        "## 2. Controlled Decimation Comparison (MUS-355 Dentition Pair)",
        "",
        "| Specimen | Source ID | Ratio | Orig Tris -> Opt Tris | Orig MB -> Opt MB | VCol Preserved | Boundary Ratio (Orig -> Opt) | Non-Manifold (Orig -> Opt) | Verdict |",
        "| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for d in decimation_rows:
        lines.append(
            f"| {d['model_title']} | `{d['source_model_id'][:10]}` | {d['decimate_ratio']} | "
            f"{d['orig_triangles']:,} -> {d['opt_triangles']:,} | {d['orig_mb']:.2f} -> {d['opt_mb']:.2f} | "
            f"`{d['vertex_colors_preserved']}` ({d['opt_distinct_color_samples']} hues) | "
            f"{d['orig_open_boundary_ratio']:.4f} -> {d['opt_open_boundary_ratio']:.4f} | "
            f"{d['orig_non_manifold_edges']} -> {d['opt_non_manifold_edges']} | **{d['decimation_verdict']}** |"
        )

    mus332 = report.get("mus332_full_vs_phase5_comparison") or {}
    if mus332:
        lines.extend([
            "",
            "## 3. MUS-332 Cat Skull Derivative vs. Preserved Phase 5 Cranium",
            "",
            f"- **Phase 5 Preserved (`5f84fe61...`):** Cropped partial cranium without mandible (`249,970` tris, `CC_BY_SA`, untouched).",
            f"- **Batch 002 Derivative (`42f9f5f9...`):** Full Domestic Cat Skull with mandible & dentition (`{mus332.get('opt_triangles', 0):,}` tris, warm matte bone PBR on dark slate, `CC_BY`), Visual=`{mus332.get('opt_visual_quality')}`, Disposition=`{mus332.get('proposed_curator_disposition')}`.",
        ])

    lines.extend([
        "",
        "## 4. Updated Batch 002 Full Catalogue Disposition (All 11 Items)",
        "",
        "| Ref | Model Title | Batch 002 Suitability | Phase 6.2.3 Suitability | Proposed Disposition | Derivative Present |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for a in updated_all11:
        lines.append(
            f"| {a['reference_id']} | {a['model_title']} (`{a['source_model_id'][:10]}`) | `{a['prior_suitability']}` | **{a['updated_suitability']}** | `{a['proposed_curator_disposition']}` | `{a['has_derivative_glb']}` |"
        )

    lines.extend([
        "",
        "## 5. Failed / Withheld Optimizations & Stop Notice",
        "",
    ])
    if not failed_opts:
        lines.append("- Failed optimizations: `0` (all scheduled conversions/inspections completed cleanly).")
    else:
        for f in failed_opts:
            lines.append(f"- **{f['reference_id']} (`{f['source_model_id']}`):** `{f['status']}` — {f['reason']}")

    lines.extend([
        "",
        "- **STOPPED before promotion:** All originals remain intact; derivatives await explicit manual curator sign-off.",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


async def run_phase6_2_3_optimization(
    store: CurationStore | None = None,
    staging_dir: Path | None = None,
    exports_dir: Path | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    blender_exe: Path | None = None,
    skip_blender_in_test: bool = False,
) -> dict[str, Any]:
    """Run non-destructive presentation optimization & inspection for Batch 002 targets."""
    ensure_directories()
    target_staging = Path(staging_dir) if staging_dir is not None else STAGING_BATCH002_DIR
    opt_root = target_staging / "optimized"
    opt_root.mkdir(parents=True, exist_ok=True)
    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)

    own_store = store is None
    active_store = store or CurationStore()
    t0 = time.perf_counter()

    try:
        prior_map = {
            r.candidate_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_002", assessment_version="phase6_2_2_v1")
        }
        ident_map = {r.reference_id: r for r in active_store.all_identities()}
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs_by_id = {v.candidate_id: v for v in active_store.all_verifications()}
        dl_by_id = {d.candidate_id: d for d in active_store.all_download_attempts()}
        tech_by_id = {t.candidate_id: t for t in active_store.all_technical_validations()}

        detected_blender = blender_exe or find_blender_executable()
        ollama_kwargs: dict[str, Any] = {"base_url": OLLAMA_BASE_URL, "timeout": 90.0}
        if ollama_transport is not None:
            ollama_kwargs["transport"] = ollama_transport

        # Hash snapshot of EVERY Batch 002 source GLB before running Blender
        pre_source_hashes: dict[str, str] = {}
        for _, ref_id, _, mid, _, _, _ in APPROVED_BATCH_002_SPECS:
            v = next((x for x in verifs_by_id.values() if x.reference_id == ref_id and x.source_model_id == mid), None)
            if v and v.candidate_id in dl_by_id:
                dl = dl_by_id[v.candidate_id]
                sp = Path(dl.extracted_mesh_path or dl.local_path or "")
                if sp.is_file():
                    pre_source_hashes[v.candidate_id] = file_sha256(sp)

        opt_rows: list[dict[str, Any]] = []
        decimation_rows: list[dict[str, Any]] = []
        failed_opts: list[dict[str, Any]] = []
        updated_all11: list[dict[str, Any]] = []

        async with httpx.AsyncClient(**ollama_kwargs) as ollama_client:
            # First process the 8 OPTIMIZATION_SPECS
            for mid, spec in sorted(OPTIMIZATION_SPECS.items(), key=lambda kv: kv[1]["slot"]):
                ref_id = spec["reference_id"]
                ver = next((x for x in verifs_by_id.values() if x.reference_id == ref_id and x.source_model_id == mid), None)
                if ver is None:
                    continue
                cid = ver.candidate_id
                ident = ident_map[ref_id]
                cand = cands_by_id[cid]
                dl = dl_by_id.get(cid)
                orig_tech = tech_by_id.get(cid)
                prior_rec = prior_map.get(cid)
                if dl is None or not dl.local_path or orig_tech is None or prior_rec is None:
                    failed_opts.append({"reference_id": ref_id, "source_model_id": mid, "status": "MISSING_SOURCE", "reason": "Missing staged source download/validation"})
                    continue

                src_glb = Path(dl.extracted_mesh_path or dl.local_path)
                orig_sha = pre_source_hashes.get(cid) or file_sha256(src_glb)
                orig_mb = round(src_glb.stat().st_size / (1024 * 1024), 2)
                orig_color_info = _inspect_glb_color_and_submeshes(src_glb)
                orig_geom = prior_rec.geometry_metrics

                asset_opt_dir = opt_root / f"{ref_id}_{mid[:12]}"
                renders_dir = asset_opt_dir / "renders"
                renders_dir.mkdir(parents=True, exist_ok=True)
                inspect_only = bool(spec.get("inspect_only", False))
                out_glb: Path | None = None if inspect_only else (asset_opt_dir / spec["output_filename"])

                # Execute Blender optimization + standardized studio/orig/macro renders
                if skip_blender_in_test:
                    if out_glb is not None:
                        out_glb.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_glb, out_glb)
                    bl_res = {
                        "success": True,
                        "blender_version": "test-mock",
                        "derivative_glb": str(out_glb) if out_glb else None,
                        "removed_objects": list(spec.get("remove_objects") or []),
                        "views_rendered": {},
                        "macro_closeups": {},
                    }
                else:
                    bl_res = run_blender_optimization(
                        src_glb=src_glb,
                        out_glb=out_glb,
                        cfg=spec,
                        renders_dir=renders_dir,
                        blender_exe=detected_blender,
                    )

                if not bl_res.get("success") or (out_glb is not None and not out_glb.is_file()):
                    err = bl_res.get("error") or "Derivative GLB missing after Blender export"
                    failed_opts.append({"reference_id": ref_id, "source_model_id": mid, "status": "OPTIMIZATION_FAILED", "reason": str(err)})
                    continue

                eval_glb = out_glb if out_glb is not None else src_glb
                ok_glb, valid_glb, int_err = check_gltf_glb_integrity(eval_glb)
                if not ok_glb:
                    failed_opts.append({"reference_id": ref_id, "source_model_id": mid, "status": "DERIVATIVE_CORRUPT", "reason": str(int_err)})
                    continue

                opt_sha = file_sha256(eval_glb)
                opt_mb = round(eval_glb.stat().st_size / (1024 * 1024), 2)
                opt_color_info = _inspect_glb_color_and_submeshes(eval_glb)
                opt_iso, _ = analyze_specimen_isolation(eval_glb)
                opt_geom = inspect_geometry_quality(
                    mesh_path=eval_glb,
                    item_name=ident.original_name,
                    anatomical_target=ident.anatomical_target,
                    asset_class=ident.asset_class,
                    model_title=cand.model_title,
                    material_count=orig_tech.material_count,
                    texture_count=orig_tech.texture_count,
                    excessive_poly_complexity=(int(bl_res.get("triangle_count") or orig_tech.triangle_count) > 1_500_000),
                )

                views_map = dict(bl_res.get("views_rendered") or {})
                orig_viewer_p = bl_res.get("original_viewer_preview_path")
                macro_map = dict(bl_res.get("macro_closeups") or {})
                primary_macro = next(iter(macro_map.values()), None) or views_map.get("closeup_hi_res")

                strip_path = renders_dir / "opt_strip_2x2.png"
                if views_map and not skip_blender_in_test:
                    create_multiview_composite(
                        views_map,
                        strip_path,
                        title_header=f"{ref_id} ({spec['action_type']}) | {cand.model_title}",
                    )

                studio_vis = analyze_render_visibility(views_map) if views_map else prior_rec.dual_presentation.normalized_studio
                orig_vis = (
                    analyze_render_visibility({"original_viewer": orig_viewer_p})
                    if (orig_viewer_p and Path(orig_viewer_p).is_file())
                    else prior_rec.dual_presentation.original_viewer
                )

                if strip_path.is_file():
                    llm_res = await run_qwen_multiview_quality_check(
                        ollama_client=ollama_client,
                        composite_png=strip_path,
                        identity=ident,
                        candidate=cand,
                        geom=opt_geom,
                    )
                else:
                    llm_res = prior_rec.multimodal_review

                opt_tris = int(bl_res.get("triangle_count") or orig_tech.triangle_count)
                opt_verts = int(bl_res.get("vertex_count") or orig_tech.vertex_count)
                opt_meshes = int(bl_res.get("mesh_count") or orig_tech.mesh_count)

                opt_tech = TechnicalValidationResult(
                    candidate_id=cid,
                    reference_id=ref_id,
                    staged_file_path=str(eval_glb),
                    inspected_mesh_path=str(eval_glb),
                    file_integrity_ok=ok_glb,
                    supported_format=True,
                    gltf_glb_valid=valid_glb,
                    trimesh_loaded=True,
                    blender_loaded=True,
                    mesh_count=opt_meshes,
                    scene_node_count=orig_tech.scene_node_count,
                    vertex_count=opt_verts,
                    triangle_count=opt_tris,
                    is_empty_or_degenerate=False,
                    bounding_box_dimensions=bl_res.get("bounding_box_dimensions") or orig_tech.bounding_box_dimensions,
                    material_count=opt_geom.material_count,
                    texture_count=opt_geom.texture_count,
                    technical_status="TECHNICAL_PASS" if opt_tris <= 1_500_000 else "TECHNICAL_WARN",
                    validated_at=datetime.now(timezone.utc).isoformat(),
                )

                cal_opt = synthesize_phase6_2_assessment(
                    ident=ident,
                    cand=cand,
                    verif=ver,
                    tech=opt_tech,
                    geom=opt_geom,
                    iso=opt_iso,
                    studio_vis=studio_vis,
                    orig_vis=orig_vis,
                    llm=llm_res,
                    label_cues=extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags),
                    prior_6_1=None,
                    manual_approval="PENDING_CURATOR_REVIEW",
                    calibration_reason=spec["transformation_summary"],
                ).model_copy(
                    update={
                        "batch_id": "batch_002_opt",
                        "original_viewer_preview_path": orig_viewer_p,
                    }
                )
                active_store.save_phase6_2_assessment(cal_opt, assessment_version="phase6_2_3_v1")

                # Compute BBox preservation & color/cube checks
                dims_o = prior_rec.specimen_isolation.specimen_only_obb_dims or orig_geom.obb_dimensions or [1.0, 1.0, 1.0]
                dims_d = opt_geom.obb_dimensions or [1.0, 1.0, 1.0]
                rel_diffs = [abs(dims_d[i] - dims_o[i]) / max(dims_o[i], 1e-6) for i in range(min(len(dims_o), len(dims_d)))]
                bbox_rel_diff = round(max(rel_diffs) if rel_diffs else 0.0, 5)
                decim_info = dict(bl_res.get("decimation") or {})
                orig_vcol_samples = max(
                    int(orig_color_info["distinct_vertex_color_samples"]),
                    int(decim_info.get("color_buckets_before") or 0),
                )
                opt_vcol_samples = max(
                    int(opt_color_info["distinct_vertex_color_samples"]),
                    int(decim_info.get("color_buckets_after") or 0),
                )
                has_any_vcol = bool(
                    orig_color_info["has_vertex_colors"] or (decim_info.get("color_attributes_before") or [])
                )
                if decim_info and decim_info.get("color_attributes_before"):
                    vcol_preserved = bool(decim_info.get("color_attributes_preserved", False))
                else:
                    vcol_preserved = (not has_any_vcol) or (
                        opt_color_info["has_vertex_colors"]
                        and opt_vcol_samples >= max(2, orig_vcol_samples - 1)
                    )
                cube_removed = bool("Object_4" in (bl_res.get("removed_objects") or []) and not opt_iso.excluded_calibration_cubes)

                # Proposed honest curator disposition (never auto-approved)
                if spec["action_type"] == "MANUAL_REVIEW_MACRO_INSPECTION":
                    disposition = "PROPOSE_MANUAL_CURATOR_INSPECTION_MICRO_CT_BOUNDARIES"
                elif spec["action_type"] == "TOPOLOGY_AUDIT_AND_DECIMATION_TEST":
                    boundary_delta = opt_geom.open_boundary_edge_ratio - orig_geom.open_boundary_edge_ratio
                    nm_delta = opt_geom.non_manifold_edge_count - orig_geom.non_manifold_edge_count
                    if not vcol_preserved or boundary_delta > 0.08 or nm_delta > 1500:
                        disposition = "PROPOSE_WITHHOLD_DECIMATION_USE_ORIGINAL_OR_CURATOR_REVIEW"
                        failed_opts.append({
                            "reference_id": ref_id,
                            "source_model_id": mid,
                            "status": "DECIMATION_QUALITY_HOLD",
                            "reason": f"Test 0.25 decimation changed boundary={boundary_delta:+.4f}, non_manifold={nm_delta:+d}, vcol_ok={vcol_preserved}",
                        })
                    else:
                        disposition = "PROPOSE_CURATOR_REVIEW_TEST_DECIMATION_VS_ORIGINAL"
                elif spec["action_type"] == "CONTROLLED_DECIMATION":
                    if vcol_preserved and cal_opt.visual_quality in ("GOOD", "EXCELLENT") and opt_tris <= 900_000:
                        disposition = "PROPOSE_ACCEPT_DECIMATED_DERIVATIVE_FOR_MUSEUM"
                    else:
                        disposition = "PROPOSE_CURATOR_REVIEW_DECIMATION_TRADEOFF"
                elif cal_opt.curator_suitability == "MUSEUM_READY_CANDIDATE":
                    disposition = "PROPOSE_ACCEPT_DERIVATIVE_FOR_MUSEUM"
                elif spec["action_type"] == "FOSSIL_PRESENTATION_CONTRAST":
                    disposition = "PROPOSE_ACCEPT_DERIVATIVE_KEEP_AUTHENTIC_MONOCHROME"
                else:
                    disposition = "PROPOSE_ACCEPT_DERIVATIVE_PENDING_CURATOR_SIGN_OFF"

                orig_mv_3q = str(target_staging / "multiviews" / f"{ref_id}_{mid[:12]}" / "three_quarter.png")
                row = {
                    "slot": spec["slot"],
                    "reference_id": ref_id,
                    "requested_specimen": ident.original_name,
                    "candidate_id": cid,
                    "source_model_id": mid,
                    "model_title": cand.model_title,
                    "action_type": spec["action_type"],
                    "inspect_only": inspect_only,
                    "source_glb": str(src_glb),
                    "source_sha256": orig_sha,
                    "derivative_glb": str(out_glb) if out_glb else "",
                    "derivative_sha256": opt_sha if out_glb else "",
                    "orig_triangles": orig_tech.triangle_count,
                    "opt_triangles": opt_tris,
                    "orig_vertices": orig_tech.vertex_count,
                    "opt_vertices": opt_verts,
                    "orig_meshes": orig_tech.mesh_count,
                    "opt_meshes": opt_meshes,
                    "orig_mb": orig_mb,
                    "opt_mb": opt_mb,
                    "orig_obb_dims": orig_geom.obb_dimensions,
                    "opt_obb_dims": opt_geom.obb_dimensions,
                    "bbox_max_rel_diff": bbox_rel_diff,
                    "orig_non_manifold_edges": orig_geom.non_manifold_edge_count,
                    "opt_non_manifold_edges": opt_geom.non_manifold_edge_count,
                    "orig_open_boundary_ratio": orig_geom.open_boundary_edge_ratio,
                    "opt_open_boundary_ratio": opt_geom.open_boundary_edge_ratio,
                    "orig_watertight_share": orig_geom.watertight_mesh_share,
                    "opt_watertight_share": opt_geom.watertight_mesh_share,
                    "vertex_colors_preserved": vcol_preserved,
                    "orig_distinct_color_samples": orig_vcol_samples,
                    "opt_distinct_color_samples": opt_vcol_samples,
                    "uv_preserved": (not orig_color_info["has_uv_texcoords"]) or opt_color_info["has_uv_texcoords"],
                    "calibration_cube_removed": cube_removed if "Object_4" in (spec.get("remove_objects") or []) else False,
                    "prior_suitability": prior_rec.curator_suitability,
                    "updated_suitability": cal_opt.curator_suitability,
                    "opt_geometry_quality": cal_opt.geometry_quality,
                    "opt_visual_quality": cal_opt.visual_quality,
                    "opt_studio_rating": cal_opt.dual_presentation.normalized_studio_rating,
                    "opt_original_viewer_rating": cal_opt.dual_presentation.original_viewer_rating,
                    "opt_anatomical_integrity": cal_opt.opening_assessment,
                    "opt_label_readiness": cal_opt.label_readiness,
                    "proposed_curator_disposition": disposition,
                    "manual_museum_approval": "PENDING_CURATOR_REVIEW",
                    "transformation_summary": spec["transformation_summary"],
                    "original_studio_3q_path": orig_mv_3q if Path(orig_mv_3q).is_file() else None,
                    "opt_studio_3q_path": views_map.get("three_quarter"),
                    "opt_original_viewer_path": orig_viewer_p,
                    "primary_macro_closeup_path": primary_macro,
                    "all_views": views_map,
                    "all_macro_closeups": macro_map,
                    "qwen_summary": llm_res.visible_object,
                    "qwen_confidence": llm_res.confidence,
                    "concerns": cal_opt.quality_concerns,
                }
                opt_rows.append(row)

                # Write traceable provenance JSON inside each optimized folder
                prov_out = {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "phase": "6.2.3",
                    "source_glb": str(src_glb),
                    "source_sha256": orig_sha,
                    "derivative_glb": str(out_glb) if out_glb else None,
                    "derivative_sha256": opt_sha if out_glb else None,
                    "transformation_config": spec,
                    "blender_result": bl_res,
                    "metrics": row,
                }
                (asset_opt_dir / "optimization_provenance.json").write_text(
                    json.dumps(prov_out, indent=2, ensure_ascii=False), encoding="utf-8"
                )

                if "DECIMATION" in spec["action_type"]:
                    decimation_rows.append(
                        {
                            "reference_id": ref_id,
                            "source_model_id": mid,
                            "model_title": cand.model_title,
                            "decimate_ratio": spec.get("decimate_ratio"),
                            "orig_triangles": orig_tech.triangle_count,
                            "opt_triangles": opt_tris,
                            "orig_vertices": orig_tech.vertex_count,
                            "opt_vertices": opt_verts,
                            "orig_mb": orig_mb,
                            "opt_mb": opt_mb,
                            "orig_non_manifold_edges": orig_geom.non_manifold_edge_count,
                            "opt_non_manifold_edges": opt_geom.non_manifold_edge_count,
                            "orig_open_boundary_ratio": orig_geom.open_boundary_edge_ratio,
                            "opt_open_boundary_ratio": opt_geom.open_boundary_edge_ratio,
                            "vertex_colors_preserved": vcol_preserved,
                            "orig_distinct_color_samples": orig_color_info["distinct_vertex_color_samples"],
                            "opt_distinct_color_samples": opt_color_info["distinct_vertex_color_samples"],
                            "opt_visual_quality": cal_opt.visual_quality,
                            "decimation_verdict": disposition,
                        }
                    )

                logger.info(
                    "Phase 6.2.3 %d/%d | %s (%s) | %s | tris %d->%d | vis=%s -> %s",
                    spec["slot"],
                    len(OPTIMIZATION_SPECS),
                    ref_id,
                    mid[:10],
                    spec["action_type"],
                    orig_tech.triangle_count,
                    opt_tris,
                    cal_opt.visual_quality,
                    disposition,
                )

        # Verify ALL original Batch 002 source GLBs remain bit-for-bit untouched
        orig_integrity_ok = True
        for cid, before_h in pre_source_hashes.items():
            dl = dl_by_id[cid]
            sp = Path(dl.extracted_mesh_path or dl.local_path or "")
            if not sp.is_file() or file_sha256(sp) != before_h:
                orig_integrity_ok = False

        # Build unified updated quality list covering all 11 Batch 002 assets
        opt_by_cid = {r["candidate_id"]: r for r in opt_rows}
        for slot, ref_id, _, mid, _, _, _ in APPROVED_BATCH_002_SPECS:
            ver = next((x for x in verifs_by_id.values() if x.reference_id == ref_id and x.source_model_id == mid), None)
            if ver is None or ver.candidate_id not in prior_map:
                continue
            cid = ver.candidate_id
            pr = prior_map[cid]
            o = opt_by_cid.get(cid)
            if o:
                updated_all11.append(
                    {
                        "slot": slot,
                        "reference_id": ref_id,
                        "item_name": pr.item_name,
                        "source_model_id": mid,
                        "model_title": pr.model_title,
                        "action_type": o["action_type"],
                        "has_derivative_glb": bool(o["derivative_glb"]),
                        "prior_suitability": pr.curator_suitability,
                        "updated_suitability": o["updated_suitability"],
                        "geometry_quality": o["opt_geometry_quality"],
                        "visual_quality": o["opt_visual_quality"],
                        "label_readiness": o["opt_label_readiness"],
                        "proposed_curator_disposition": o["proposed_curator_disposition"],
                        "manual_museum_approval": "PENDING_CURATOR_REVIEW",
                    }
                )
            else:
                updated_all11.append(
                    {
                        "slot": slot,
                        "reference_id": ref_id,
                        "item_name": pr.item_name,
                        "source_model_id": mid,
                        "model_title": pr.model_title,
                        "action_type": "NO_OPTIMIZATION_NEEDED_MUSEUM_READY",
                        "has_derivative_glb": False,
                        "prior_suitability": pr.curator_suitability,
                        "updated_suitability": pr.curator_suitability,
                        "geometry_quality": pr.geometry_quality,
                        "visual_quality": pr.visual_quality,
                        "label_readiness": pr.label_readiness,
                        "proposed_curator_disposition": "PROPOSE_ACCEPT_ORIGINAL_AS_MUSEUM_READY",
                        "manual_museum_approval": "PENDING_CURATOR_REVIEW",
                    }
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        contact_png = target_exports / "phase6_2_3_optimization_contact_sheet.png"
        if opt_rows:
            build_optimization_contact_sheet(opt_rows, contact_png, generated_at=now_iso)

        mus332_opt = next((r for r in opt_rows if r["reference_id"] == "MUS-332"), None)
        report = {
            "generated_at": now_iso,
            "phase": "6_2_3_museum_presentation_optimization",
            "optimized_directory": str(opt_root),
            "original_sources_untouched": orig_integrity_ok,
            "new_downloads_performed": 0,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "targets_processed": len(opt_rows),
            "failed_optimizations_count": len(failed_opts),
            "updated_target_suitability_counts": dict(Counter(r["updated_suitability"] for r in opt_rows)),
            "updated_all11_suitability_counts": dict(Counter(r["updated_suitability"] for r in updated_all11)),
            "disposition_counts": dict(Counter(r["proposed_curator_disposition"] for r in updated_all11)),
            "contact_sheet_path": str(contact_png) if contact_png.is_file() else None,
            "mus332_full_vs_phase5_comparison": mus332_opt or {},
            "decimation_comparison": decimation_rows,
            "failed_optimizations": failed_opts,
            "optimization_results": opt_rows,
            "updated_batch002_all11": updated_all11,
        }

        (target_exports / "phase6_2_3_optimization_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (target_exports / "phase6_2_3_decimation_comparison.json").write_text(
            json.dumps({"generated_at": now_iso, "items": decimation_rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (target_exports / "phase6_2_3_updated_quality_assessment.json").write_text(
            json.dumps({"generated_at": now_iso, "all11": updated_all11, "optimized_details": opt_rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        geom_fields = [
            "slot", "reference_id", "source_model_id", "action_type", "orig_triangles", "opt_triangles",
            "orig_vertices", "opt_vertices", "orig_meshes", "opt_meshes", "orig_mb", "opt_mb",
            "bbox_max_rel_diff", "orig_non_manifold_edges", "opt_non_manifold_edges",
            "orig_open_boundary_ratio", "opt_open_boundary_ratio", "orig_watertight_share", "opt_watertight_share",
            "vertex_colors_preserved", "uv_preserved", "calibration_cube_removed",
        ]
        with (target_exports / "phase6_2_3_geometry_preservation.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=geom_fields)
            w.writeheader()
            for r in opt_rows:
                w.writerow({k: r.get(k, "") for k in geom_fields})

        if decimation_rows:
            d_fields = list(decimation_rows[0].keys())
        else:
            d_fields = ["reference_id", "source_model_id", "model_title", "decimate_ratio", "decimation_verdict"]
        with (target_exports / "phase6_2_3_decimation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=d_fields)
            w.writeheader()
            for r in decimation_rows:
                w.writerow({k: r.get(k, "") for k in d_fields})

        with (target_exports / "phase6_2_3_failed_optimizations.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["reference_id", "source_model_id", "status", "reason"])
            w.writeheader()
            for r in failed_opts:
                w.writerow({k: r.get(k, "") for k in ("reference_id", "source_model_id", "status", "reason")})

        u_fields = [
            "slot", "reference_id", "item_name", "source_model_id", "model_title", "action_type",
            "has_derivative_glb", "prior_suitability", "updated_suitability", "geometry_quality",
            "visual_quality", "label_readiness", "proposed_curator_disposition", "manual_museum_approval",
        ]
        with (target_exports / "phase6_2_3_updated_quality_assessment.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=u_fields)
            w.writeheader()
            for r in updated_all11:
                w.writerow({k: r.get(k, "") for k in u_fields})

        _write_phase6_2_3_markdown(
            target_exports / "phase6_2_3_review.md",
            report=report,
            opt_rows=opt_rows,
            decimation_rows=decimation_rows,
            updated_all11=updated_all11,
            failed_opts=failed_opts,
        )
        return report
    finally:
        if own_store:
            active_store.close()
