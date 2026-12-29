"""Stage D technical validator using glTF/GLB integrity checks, trimesh, and headless Blender 5.3.1."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import trimesh

from src.config import BLENDER_EXECUTABLE
from src.curation.stage5_models import PolyComplexityTier, TechnicalStatus, TechnicalValidationResult

DEFAULT_BLENDER_PATHS = (
    Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"),
)
BLENDER_INSPECT_SCRIPT = Path(__file__).resolve().parent / "blender_inspect.py"
SUPPORTED_MESH_EXTENSIONS = frozenset({".glb", ".gltf", ".obj", ".ply", ".stl"})
EXCESSIVE_TRIANGLES_THRESHOLD = 1_500_000


def find_blender_executable() -> Path | None:
    if BLENDER_EXECUTABLE:
        env_path = Path(BLENDER_EXECUTABLE)
        if env_path.is_file():
            return env_path
    w = shutil.which("blender")
    if w:
        return Path(w)
    for p in DEFAULT_BLENDER_PATHS:
        if p.is_file():
            return p
    return None


def check_gltf_glb_integrity(mesh_path: Path) -> tuple[bool, bool, str | None]:
    """Validate container integrity for GLB/glTF or supported mesh formats without modifying files.

    Returns (file_integrity_ok, gltf_glb_valid, error_message).
    """
    if not mesh_path.is_file():
        return False, False, f"Mesh file missing: {mesh_path}"
    size = mesh_path.stat().st_size
    if size < 64:
        return False, False, f"Mesh file too small ({size} bytes)"

    ext = mesh_path.suffix.lower()
    if ext not in SUPPORTED_MESH_EXTENSIONS:
        return False, False, f"Unsupported mesh format: {ext}"

    if ext == ".glb":
        try:
            with mesh_path.open("rb") as fh:
                hdr = fh.read(12)
                if len(hdr) < 12 or hdr[:4] != b"glTF":
                    return False, False, "Invalid GLB magic header"
                _magic, ver, decl_len = struct.unpack("<4sII", hdr)
                if ver != 2 or decl_len != size:
                    return False, False, f"GLB header mismatch (version={ver}, decl={decl_len}, actual={size})"
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    return False, False, "Truncated GLB JSON chunk header"
                c0_len, c0_type = struct.unpack("<II", chunk_hdr)
                if c0_type != 0x4E4F534A:  # 'JSON'
                    return False, False, "First GLB chunk is not JSON"
                gltf_json = json.loads(fh.read(c0_len).decode("utf-8"))
                if not gltf_json.get("meshes"):
                    return False, False, "GLB contains zero glTF meshes"
                return True, True, None
        except Exception as exc:
            return False, False, f"GLB parse failure: {exc}"

    if ext == ".gltf":
        try:
            data = json.loads(mesh_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data.get("meshes"):
                return False, False, "glTF JSON has zero meshes"
            for buf in data.get("buffers") or []:
                uri = str(buf.get("uri") or "")
                if uri and not uri.startswith("data:"):
                    if not (mesh_path.parent / uri).is_file():
                        return False, False, f"Missing external glTF buffer: {uri}"
            return True, True, None
        except Exception as exc:
            return False, False, f"glTF JSON parse failure: {exc}"

    return True, False, None


def inspect_with_trimesh(mesh_path: Path) -> dict[str, Any]:
    """Run trimesh inspection safely (process=False preserves original geometry)."""
    out: dict[str, Any] = {
        "trimesh_loaded": False,
        "mesh_count": 0,
        "vertex_count": 0,
        "triangle_count": 0,
        "is_empty_or_degenerate": True,
        "bounding_box_min": [],
        "bounding_box_max": [],
        "bounding_box_dimensions": [],
        "has_duplicate_geometry_hint": False,
        "warnings": [],
        "error": None,
    }
    try:
        loaded = trimesh.load(str(mesh_path), force="scene", process=False)
        geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
        valid_geoms = [g for g in geoms if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not valid_geoms:
            out["error"] = "trimesh loaded zero non-empty triangle meshes"
            return out

        vert_total = 0
        tri_total = 0
        fps: set[tuple[int, int, tuple[float, ...]]] = set()
        dup_hint = False
        has_nan = False

        for g in valid_geoms:
            v_arr = np.asarray(g.vertices)
            if not np.all(np.isfinite(v_arr)):
                has_nan = True
            vc = int(len(g.vertices))
            fc = int(len(g.faces)) if g.faces is not None else 0
            vert_total += vc
            tri_total += fc
            b = tuple(round(float(x), 3) for x in g.bounds.flatten()) if g.bounds is not None else ()
            fp = (vc, fc, b)
            if fp in fps and vc > 10:
                dup_hint = True
            fps.add(fp)

        bounds = loaded.bounds
        if bounds is None or not np.all(np.isfinite(bounds)):
            out["error"] = "Non-finite or missing scene bounding box"
            return out

        bmin = [round(float(x), 6) for x in bounds[0]]
        bmax = [round(float(x), 6) for x in bounds[1]]
        dims = [round(bmax[i] - bmin[i], 6) for i in range(3)]
        degenerate = has_nan or vert_total == 0 or tri_total == 0 or all(abs(d) <= 1e-7 for d in dims)

        if has_nan:
            out["warnings"].append("non_finite_vertex_coordinates")

        out.update(
            {
                "trimesh_loaded": True,
                "mesh_count": len(valid_geoms),
                "vertex_count": vert_total,
                "triangle_count": tri_total,
                "is_empty_or_degenerate": degenerate,
                "bounding_box_min": bmin,
                "bounding_box_max": bmax,
                "bounding_box_dimensions": dims,
                "has_duplicate_geometry_hint": dup_hint,
            }
        )
        return out
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:220]
        return out


def run_blender_inspection(
    mesh_path: Path,
    preview_png_path: Path,
    blender_exe: Path | None = None,
    timeout_seconds: int = 180,
    views_dir: Path | None = None,
    iso_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke headless Blender 5.3.1 to validate import, materials/textures, and render previews."""
    exe = blender_exe or find_blender_executable()
    if exe is None or not exe.is_file():
        return {"blender_loaded": False, "error": "Blender executable not found"}

    with tempfile.TemporaryDirectory(prefix="agy_blender_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        report_json = tmp_p / "blender_report.json"
        blender_cfg = tmp_p / "cfg"
        blender_cfg.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["BLENDER_USER_CONFIG"] = str(blender_cfg)

        cmd = [
            str(exe),
            "--background",
            "--factory-startup",
            "--python",
            str(BLENDER_INSPECT_SCRIPT),
            "--",
            str(mesh_path),
            str(report_json),
            str(preview_png_path),
        ]
        if views_dir is not None or iso_config is not None:
            cmd.append(str(views_dir) if views_dir is not None else "")
        if iso_config is not None:
            iso_json = tmp_p / "iso_config.json"
            iso_json.write_text(json.dumps(iso_config), encoding="utf-8")
            cmd.append(str(iso_json))
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            if report_json.is_file():
                return json.loads(report_json.read_text(encoding="utf-8"))
            return {
                "blender_loaded": False,
                "error": f"Blender exited {proc.returncode} without writing report: {(proc.stderr or proc.stdout)[-200:]}",
            }
        except subprocess.TimeoutExpired:
            return {"blender_loaded": False, "error": f"Blender inspection timed out after {timeout_seconds}s"}
        except Exception as exc:
            return {"blender_loaded": False, "error": f"{type(exc).__name__}: {exc}"[:220]}


def _complexity_tier(tris: int) -> PolyComplexityTier:
    if tris <= 0:
        return "UNKNOWN"
    if tris < 50_000:
        return "LOW"
    if tris < 300_000:
        return "MEDIUM"
    if tris <= EXCESSIVE_TRIANGLES_THRESHOLD:
        return "HIGH"
    return "EXCESSIVE"


def validate_staged_asset(
    candidate_id: str,
    reference_id: str,
    staged_file_path: Path,
    inspected_mesh_path: Path | None,
    preview_out_path: Path,
    blender_exe: Path | None = None,
    skip_blender: bool = False,
) -> TechnicalValidationResult:
    """Validate geometry integrity with trimesh + Blender 5.3.1 without altering originals."""
    t0 = time.perf_counter()
    now_iso = datetime.now(timezone.utc).isoformat()
    mesh_target = inspected_mesh_path or staged_file_path
    ext_ok = mesh_target.suffix.lower() in SUPPORTED_MESH_EXTENSIONS

    warnings: list[str] = []
    errors: list[str] = []

    integrity_ok, gltf_valid, int_err = check_gltf_glb_integrity(mesh_target)
    if int_err:
        errors.append(int_err)

    tm_res = inspect_with_trimesh(mesh_target) if integrity_ok else {"trimesh_loaded": False, "error": int_err}
    if tm_res.get("error"):
        errors.append(f"trimesh:{tm_res['error']}")
    warnings.extend(tm_res.get("warnings") or [])

    if skip_blender:
        bl_res = {"blender_loaded": False, "error": "blender_skipped_in_test"}
    elif integrity_ok:
        bl_res = run_blender_inspection(mesh_target, preview_out_path, blender_exe=blender_exe)
        if bl_res.get("error"):
            errors.append(f"blender:{bl_res['error']}")
    else:
        bl_res = {"blender_loaded": False, "error": "skipped_invalid_container"}

    vert_count = max(int(tm_res.get("vertex_count") or 0), int(bl_res.get("vertex_count") or 0))
    tri_count = max(int(tm_res.get("triangle_count") or 0), int(bl_res.get("triangle_count") or 0))
    mesh_count = max(int(tm_res.get("mesh_count") or 0), int(bl_res.get("mesh_count") or 0))
    degen = bool(tm_res.get("is_empty_or_degenerate", True)) or mesh_count == 0 or vert_count == 0

    bmin = bl_res.get("bounding_box_min") or tm_res.get("bounding_box_min") or []
    bmax = bl_res.get("bounding_box_max") or tm_res.get("bounding_box_max") or []
    dims = bl_res.get("bounding_box_dimensions") or tm_res.get("bounding_box_dimensions") or []

    dup_hint = bool(tm_res.get("has_duplicate_geometry_hint"))
    if dup_hint:
        warnings.append("duplicate_geometry_fingerprint_within_scene")

    missing_tex = int(bl_res.get("missing_textures_count") or 0)
    if missing_tex > 0:
        warnings.append(f"missing_textures:{missing_tex}")

    tier = _complexity_tier(tri_count)
    excessive = tier == "EXCESSIVE"
    if excessive:
        warnings.append(f"excessive_polygon_complexity:{tri_count}_triangles")

    bl_loaded = bool(bl_res.get("blender_loaded"))
    tm_loaded = bool(tm_res.get("trimesh_loaded"))

    if not integrity_ok or not tm_loaded or degen or (not skip_blender and not bl_loaded):
        tech_status: TechnicalStatus = "TECHNICAL_FAIL"
    elif warnings:
        tech_status = "TECHNICAL_WARN"
    else:
        tech_status = "TECHNICAL_PASS"

    return TechnicalValidationResult(
        candidate_id=candidate_id,
        reference_id=reference_id,
        staged_file_path=str(staged_file_path),
        inspected_mesh_path=str(mesh_target),
        file_integrity_ok=integrity_ok,
        supported_format=ext_ok,
        gltf_glb_valid=gltf_valid if mesh_target.suffix.lower() in (".glb", ".gltf") else None,
        trimesh_loaded=tm_loaded,
        blender_loaded=bl_loaded,
        mesh_count=mesh_count,
        scene_node_count=int(bl_res.get("scene_node_count") or mesh_count),
        vertex_count=vert_count,
        triangle_count=tri_count,
        is_empty_or_degenerate=degen,
        bounding_box_min=bmin,
        bounding_box_max=bmax,
        bounding_box_dimensions=dims,
        material_count=int(bl_res.get("material_count") or 0),
        texture_count=int(bl_res.get("texture_count") or 0),
        missing_textures_count=missing_tex,
        has_duplicate_geometry_hint=dup_hint,
        excessive_poly_complexity=excessive,
        poly_complexity_tier=tier,
        rendered_preview_path=bl_res.get("rendered_preview_path"),
        blender_version=bl_res.get("blender_version"),
        technical_status=tech_status,
        warnings=warnings,
        errors=errors,
        validation_duration_seconds=round(time.perf_counter() - t0, 2),
        validated_at=now_iso,
    )
