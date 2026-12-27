"""Phase 6.2 conservative specimen isolation separating true specimens from calibration cubes & floating labels."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import trimesh

from src.curation.quality_models import SpecimenIsolationReport

_LABEL_NAME_RE = re.compile(r"(?:^|[^a-z])(label|text|annotation|callout|banner|sign|lobus|title|caption)(?:$|[^a-z])", re.I)
_CUBE_NAME_RE = re.compile(r"(?:^|[^a-z])(checker|checkerboard|scale[_\s-]?bar|scale[_\s-]?cube|calib|reference[_\s-]?cube|color[_\s-]?card)(?:$|[^a-z])", re.I)


def _mesh_obb_metrics(pts: np.ndarray, normals: np.ndarray | None = None, areas: np.ndarray | None = None) -> tuple[list[float], float, float]:
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 4:
        if len(pts) == 0:
            return [0.0, 0.0, 0.0], 0.0, 0.0
        dims = sorted(float(x) for x in (pts.max(axis=0) - pts.min(axis=0)))
        return dims, round(dims[0] / max(dims[2], 1e-9), 4), 0.0

    sample = pts[:: max(1, len(pts) // 12_000)]
    try:
        _xf, ext = trimesh.bounds.oriented_bounds(sample)
        dims = sorted(float(x) for x in ext)
    except Exception:
        dims = sorted(float(x) for x in (sample.max(axis=0) - sample.min(axis=0)))
    flat = dims[0] / max(dims[2], 1e-9)

    planarity = 0.0
    if normals is not None and areas is not None and len(normals) > 0:
        valid = np.all(np.isfinite(normals), axis=1)
        fn = normals[valid]
        fa = np.maximum(areas[valid], 1e-12)
        if len(fn):
            w_fn = fn * np.sqrt(fa)[:, None]
            cov = w_fn.T @ w_fn
            eigvals, eigvecs = np.linalg.eigh(cov)
            dom_vec = eigvecs[:, int(np.argmax(eigvals))]
            planarity = float(np.sum(np.abs(fn @ dom_vec) * fa) / max(float(np.sum(fa)), 1e-9))

    return [round(d, 6) for d in dims], round(flat, 4), round(planarity, 4)


def _aabb_gap(b1_min: np.ndarray, b1_max: np.ndarray, b2_min: np.ndarray, b2_max: np.ndarray) -> float:
    """Minimum Euclidean gap between two 3D AABBs (0.0 if overlapping or touching)."""
    delta = np.maximum(0.0, np.maximum(b1_min - b2_max, b2_min - b1_max))
    return float(np.linalg.norm(delta))


def _vertex_gap_to_core(inst_pts: np.ndarray, core_instances: list[dict[str, Any]], exclude_node: str) -> float:
    """Minimum Euclidean distance from inst_pts (<=500 pts) to any core specimen vertex."""
    other_chunks = [c["w_pts"][:: max(1, len(c["w_pts"]) // 1500)] for c in core_instances if c["node_name"] != exclude_node]
    if not other_chunks:
        return 0.0
    core_pts = np.vstack(other_chunks)
    p_sub = inst_pts[:: max(1, len(inst_pts) // 250)]
    dists = np.linalg.norm(p_sub[:, None, :] - core_pts[None, :, :], axis=2)
    return float(dists.min()) if dists.size else 0.0


def analyze_specimen_isolation(mesh_path: Path) -> tuple[SpecimenIsolationReport, dict[str, Any]]:
    """Inspect original GLB scene hierarchy and conservatively separate non-specimen clutter.

    Returns (SpecimenIsolationReport, bounds_payload_for_blender) WITHOUT altering the source file.
    """
    try:
        scene = trimesh.load(str(mesh_path), force="scene", process=False)
    except Exception as exc:
        return SpecimenIsolationReport(notes=[f"trimesh_load_failed:{type(exc).__name__}"]), {}

    instances: list[dict[str, Any]] = []
    if isinstance(scene, trimesh.Scene) and len(scene.graph.nodes_geometry) > 0:
        for node_name in scene.graph.nodes_geometry:
            matrix, geom_key = scene.graph[node_name]
            g = scene.geometry.get(geom_key)
            if not isinstance(g, trimesh.Trimesh) or len(g.vertices) == 0 or len(g.faces) == 0:
                continue
            step = max(1, len(g.vertices) // 25_000)
            w_pts = trimesh.transform_points(np.asarray(g.vertices)[::step], matrix)
            if len(w_pts) == 0:
                continue
            bmin = w_pts.min(axis=0)
            bmax = w_pts.max(axis=0)
            wdims = sorted(float(x) for x in (bmax - bmin))
            # Transform face normals only by upper-left linear matrix (inverse transpose approx for orientation)
            rot = np.asarray(matrix)[:3, :3]
            f_step = max(1, len(g.faces) // 8000)
            w_normals = np.asarray(g.face_normals[::f_step]) @ rot.T
            n_norm = np.linalg.norm(w_normals, axis=1, keepdims=True)
            w_normals = np.divide(w_normals, np.maximum(n_norm, 1e-9))
            scale_area = abs(float(np.linalg.det(rot))) ** (2.0 / 3.0) if np.linalg.det(rot) != 0 else 1.0
            w_areas = np.asarray(g.area_faces[::f_step]) * scale_area

            obb_dims, obb_ratio, planarity = _mesh_obb_metrics(w_pts, w_normals, w_areas)
            instances.append(
                {
                    "node_name": str(node_name),
                    "geom_key": str(geom_key),
                    "faces": int(len(g.faces)),
                    "vertices": int(len(g.vertices)),
                    "w_pts": w_pts,
                    "w_normals": w_normals,
                    "w_areas": w_areas,
                    "bmin": bmin,
                    "bmax": bmax,
                    "center": (bmin + bmax) * 0.5,
                    "world_dims": wdims,
                    "obb_dims": obb_dims,
                    "obb_ratio": obb_ratio,
                    "planarity": planarity,
                }
            )
    else:
        geoms = [
            g for g in (scene.geometry.values() if isinstance(scene, trimesh.Scene) else [scene])
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0
        ]
        for idx, g in enumerate(geoms):
            step = max(1, len(g.vertices) // 25_000)
            w_pts = np.asarray(g.vertices)[::step]
            bmin = w_pts.min(axis=0)
            bmax = w_pts.max(axis=0)
            wdims = sorted(float(x) for x in (bmax - bmin))
            f_step = max(1, len(g.faces) // 8000)
            w_normals = np.asarray(g.face_normals[::f_step])
            w_areas = np.asarray(g.area_faces[::f_step])
            obb_dims, obb_ratio, planarity = _mesh_obb_metrics(w_pts, w_normals, w_areas)
            instances.append(
                {
                    "node_name": f"geom_{idx}",
                    "geom_key": f"geom_{idx}",
                    "faces": int(len(g.faces)),
                    "vertices": int(len(g.vertices)),
                    "w_pts": w_pts,
                    "w_normals": w_normals,
                    "w_areas": w_areas,
                    "bmin": bmin,
                    "bmax": bmax,
                    "center": (bmin + bmax) * 0.5,
                    "world_dims": wdims,
                    "obb_dims": obb_dims,
                    "obb_ratio": obb_ratio,
                    "planarity": planarity,
                }
            )

    if not instances:
        return SpecimenIsolationReport(notes=["zero_mesh_instances"]), {}

    all_pts = np.vstack([i["w_pts"] for i in instances])
    scene_obb_dims, scene_flat, _scene_plan = _mesh_obb_metrics(all_pts)
    total_faces = sum(i["faces"] for i in instances)
    scene_diag = max(float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0))), 1e-6)

    # Identify substantial anchor meshes (candidate biological core)
    max_faces = max(i["faces"] for i in instances)
    substantial = [i for i in instances if i["faces"] >= max(500, int(0.05 * total_faces))]
    if not substantial:
        substantial = [max(instances, key=lambda i: i["faces"])]

    core_bmin = np.min(np.vstack([i["bmin"] for i in substantial]), axis=0)
    core_bmax = np.max(np.vstack([i["bmax"] for i in substantial]), axis=0)
    core_diag = max(float(np.linalg.norm(core_bmax - core_bmin)), 1e-6)

    specimen_list: list[dict[str, Any]] = []
    preserved_small: list[str] = []
    calib_cubes: list[str] = []
    floating_labels: list[str] = []
    aux_meshes: list[str] = []
    notes: list[str] = []

    # First identify calibration cubes so they do not artificially inflate label-cluster counts
    pre_calib_names: set[str] = set()
    for inst in instances:
        name_blob = f"{inst['node_name']} {inst['geom_key']}"
        fc = inst["faces"]
        vc = inst["vertices"]
        wdims = inst["world_dims"]
        cube_ratio = wdims[0] / max(wdims[2], 1e-9)
        gap_to_core = _aabb_gap(inst["bmin"], inst["bmax"], core_bmin, core_bmax)
        vgap_to_core = _vertex_gap_to_core(inst["w_pts"], substantial, inst["node_name"]) if (fc <= 48 and vc <= 48 and len(instances) >= 2) else gap_to_core
        effective_gap = max(gap_to_core, vgap_to_core)
        is_explicit_cube = bool(_CUBE_NAME_RE.search(name_blob)) and fc <= 200
        is_geom_calib_cube = (
            len(instances) >= 2
            and fc <= 48
            and vc <= 48
            and cube_ratio >= 0.72
            and fc < 0.01 * total_faces
            and effective_gap >= 0.01 * core_diag
        )
        if is_explicit_cube or is_geom_calib_cube:
            pre_calib_names.add(inst["node_name"])

    # Pre-scan for micro-text/callout strip clusters excluding calibration cubes
    # Only flag flat/planar detached strips — never rounded anatomical sub-parts embedded inside specimen core!
    callout_candidates = {
        inst["node_name"]
        for inst in instances
        if (
            inst["node_name"] not in pre_calib_names
            and max_faces >= 10_000
            and inst["faces"] <= 2_500
            and inst["faces"] <= 0.06 * max_faces
            and inst["world_dims"][0] <= 0.055 * core_diag
            and inst["obb_dims"][1] <= 0.14 * core_diag
            and inst["obb_ratio"] < 0.28
            and _vertex_gap_to_core(inst["w_pts"], substantial, inst["node_name"]) >= 0.008 * core_diag
        )
    }

    for inst in instances:
        name_blob = f"{inst['node_name']} {inst['geom_key']}"
        fc = inst["faces"]
        vc = inst["vertices"]
        wdims = inst["world_dims"]
        cube_ratio = wdims[0] / max(wdims[2], 1e-9)
        gap_to_core = _aabb_gap(inst["bmin"], inst["bmax"], core_bmin, core_bmax)

        # 1. Calibration / checkerboard cube detection (very strict geometric 12-48 tri box signature)
        if inst["node_name"] in pre_calib_names:
            calib_cubes.append(inst["node_name"])
            notes.append(f"Excluded calibration cube {inst['node_name']} (faces={fc}, cube_ratio={cube_ratio:.2f}, gap={gap_to_core:.3f})")
            continue

        # 2. Floating label / detached 3D text detection (strict: never drop dense anatomical parts)
        is_explicit_label = bool(_LABEL_NAME_RE.search(name_blob)) and fc < 0.15 * max_faces and fc < 8000
        is_callout_cluster_member = (len(callout_candidates) >= 3) and (inst["node_name"] in callout_candidates)
        is_detached_planar_billboard = (
            len(instances) >= 3
            and max_faces >= 10_000
            and fc <= 2_000
            and fc <= 0.05 * max_faces
            and gap_to_core >= 0.15 * core_diag
            and inst["obb_ratio"] < 0.12
            and inst["planarity"] >= 0.72
        )
        if is_explicit_label or is_callout_cluster_member or is_detached_planar_billboard:
            floating_labels.append(inst["node_name"])
            notes.append(f"Excluded floating label/callout {inst['node_name']} (faces={fc}, obb={inst['obb_ratio']:.3f})")
            continue

        # 3. Biological appendages & anatomical parts MUST be preserved!
        if fc < 0.05 * total_faces:
            preserved_small.append(inst["node_name"])
        specimen_list.append(inst)

    # Conservative guardrail: never isolate if < 65% of scene faces remain or nothing excluded cleanly
    kept_faces = sum(i["faces"] for i in specimen_list)
    uncertain = False
    isolation_applied = bool(calib_cubes or floating_labels or aux_meshes)
    if not specimen_list or (isolation_applied and kept_faces < int(0.65 * total_faces)):
        uncertain = True
        isolation_applied = False
        notes.append("Isolation kept <65% of total faces; retained complete scene conservatively.")
        specimen_list = instances
        calib_cubes = []
        floating_labels = []
        aux_meshes = []

    spec_pts = np.vstack([i["w_pts"] for i in specimen_list])
    spec_normals = np.vstack([i["w_normals"] for i in specimen_list])
    spec_areas = np.concatenate([i["w_areas"] for i in specimen_list])
    spec_obb_dims, spec_flat, spec_plan = _mesh_obb_metrics(spec_pts, spec_normals, spec_areas)

    # Compute individual substantial mesh OBB ratios for transparency (Task 2)
    indiv_ratios = [
        {
            "node_name": i["node_name"],
            "geom_key": i["geom_key"],
            "faces": i["faces"],
            "obb_dims": i["obb_dims"],
            "obb_min_max_ratio": i["obb_ratio"],
            "planarity": i["planarity"],
        }
        for i in sorted(substantial, key=lambda x: -x["faces"])[:8]
    ]

    spec_bmin = [round(float(x), 6) for x in spec_pts.min(axis=0).tolist()]
    spec_bmax = [round(float(x), 6) for x in spec_pts.max(axis=0).tolist()]
    spec_wdims = [round(spec_bmax[k] - spec_bmin[k], 6) for k in range(3)]

    report = SpecimenIsolationReport(
        isolation_applied=isolation_applied,
        uncertain_isolation=uncertain,
        total_scene_instances=len(instances),
        specimen_mesh_names=[i["node_name"] for i in specimen_list][:40],
        preserved_small_appendages=preserved_small[:25],
        excluded_calibration_cubes=calib_cubes,
        excluded_floating_labels=floating_labels,
        excluded_auxiliary_meshes=aux_meshes,
        complete_scene_obb_dims=scene_obb_dims,
        complete_scene_obb_min_max=scene_flat,
        specimen_only_obb_dims=spec_obb_dims,
        specimen_only_obb_min_max=spec_flat,
        specimen_only_normal_planarity=spec_plan,
        individual_substantial_mesh_ratios=indiv_ratios,
        notes=notes,
    )
    blender_bounds = {
        "isolation_applied": isolation_applied,
        "specimen_bmin": spec_bmin,
        "specimen_bmax": spec_bmax,
        "specimen_dims": spec_wdims,
        "exclude_node_names": calib_cubes + floating_labels + aux_meshes,
        "complete_scene_diag": round(scene_diag, 6),
    }
    return report, blender_bounds
