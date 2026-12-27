"""Phase 6.1 volumetric, topological, floating-label, and render visibility quality inspection."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
import trimesh

from src.curation.quality_models import (
    GeometryQualityClass,
    GeometryQualityMetrics,
    OpeningAssessment,
    RenderVisibilityMetrics,
)

_GENERIC_NAME_RE = re.compile(
    r"^(object|mesh[\d._]*|node|primitive|geom|geometry|scene|default|root|rootnode|gltf_scenerootnode|gltf_not_used|sketchfab[_\w.-]*|collada.*|model(?:_material\d*)*|cube|cylinder|sphere|plane|camera|light|empty|geode|[0-9a-f]{16,}.*|.*\.(obj|stl|ply|fbx|glb|gltf)(?:\.cleaner.*)?)$",
    re.I,
)
_LABEL_TEXT_RE = re.compile(r"\b(label|text|annotation|callout|banner|slide|chart|poster|plaque|letter)\b", re.I)

# Specimens that naturally compress along one axis (avoid false flat-card rejection)
_NATURALLY_THIN_KEYWORDS = (
    "butterfly",
    "moth",
    "wing",
    "feather",
    "leaf",
    "stingray",
    "manta",
    "ray",
    "sole",
    "flounder",
    "flatworm",
    "tapeworm",
    "skin",
    "oyster",
    "mussel",
    "clam",
    "bivalve",
    "pecten",
    "scallop",
)

# Anatomical organs & skeletal structures where cavities/openings are biologically expected
_EXPECTED_OPENING_KEYWORDS = (
    "skull",
    "cranium",
    "jaw",
    "mandible",
    "heart",
    "lung",
    "larynx",
    "trachea",
    "stomach",
    "ear",
    "eye",
    "reproductive",
    "uterus",
    "digestive",
    "excretory",
    "kidney",
    "shell",
    "oyster",
    "mussel",
    "urchin",
    "sponge",
    "siphonia",
    "bone",
    "pelvis",
    "vertebra",
)


def _expects_natural_openings(item_name: str, anatomical_target: str | None, asset_class: str | None) -> bool:
    blob = f"{item_name} {anatomical_target or ''} {asset_class or ''}".lower()
    return any(kw in blob for kw in _EXPECTED_OPENING_KEYWORDS)


def _allows_thin_profile(item_name: str, model_title: str) -> bool:
    blob = f"{item_name} {model_title}".lower()
    return any(kw in blob for kw in _NATURALLY_THIN_KEYWORDS)


def inspect_geometry_quality(
    mesh_path: Path,
    item_name: str = "",
    anatomical_target: str | None = None,
    asset_class: str | None = None,
    model_title: str = "",
    material_count: int = 0,
    texture_count: int = 0,
    excessive_poly_complexity: bool = False,
) -> GeometryQualityMetrics:
    """Inspect volumetric OBB depth, planarity, openings, non-manifold edges & floating labels."""
    flags: list[str] = []
    try:
        scene = trimesh.load(str(mesh_path), force="scene", process=False)
    except Exception as exc:
        return GeometryQualityMetrics(
            material_count=material_count,
            texture_count=texture_count,
            excessive_poly_complexity=excessive_poly_complexity,
            opening_assessment="UNCERTAIN_MANUAL_REVIEW",
            geometry_quality="UNVERIFIED",
            geometry_flags=[f"trimesh_load_error:{type(exc).__name__}"],
        )

    geoms = [
        g for g in (scene.geometry.values() if isinstance(scene, trimesh.Scene) else [scene])
        if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0
    ]
    if not geoms:
        return GeometryQualityMetrics(
            material_count=material_count,
            texture_count=texture_count,
            excessive_poly_complexity=excessive_poly_complexity,
            opening_assessment="MISSING_GEOMETRY_SUSPECTED",
            geometry_quality="INCOMPLETE",
            geometry_flags=["empty_geometry"],
        )

    # Extract semantic mesh names without counting generic/Sketchfab wrapper names
    raw_names: list[str] = []
    if isinstance(scene, trimesh.Scene):
        for n in scene.graph.nodes_geometry:
            _m, gk = scene.graph[n]
            raw_names.append(str(n))
            raw_names.append(str(gk))
    semantic_names = sorted(
        {
            n.strip()
            for n in raw_names
            if n and n.strip() and not _GENERIC_NAME_RE.match(n.strip()) and not _GENERIC_NAME_RE.match(re.sub(r"[_\s.-]*\d+$", "", n.strip())) and not n.strip().startswith("_")
        }
    )[:25]
    # Require >= 2 distinct meaningful semantic names (single file-derived mesh title is not labelled parts)
    has_semantic = len(semantic_names) >= 2

    # World-transformed per-instance meshes preserve node scales (critical for floating cards vs main model)
    world_meshes: list[trimesh.Trimesh] = []
    if isinstance(scene, trimesh.Scene) and len(scene.graph.nodes_geometry) > 0:
        for node_name in scene.graph.nodes_geometry:
            try:
                matrix, geom_key = scene.graph[node_name]
                g = scene.geometry.get(geom_key)
                if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0:
                    if len(g.vertices) <= 400_000:
                        gm = g.copy()
                        gm.apply_transform(matrix)
                        world_meshes.append(gm)
                    else:
                        # Avoid expensive deep copy on multi-million vertex meshes; sample transform on vertices
                        step = max(1, len(g.vertices) // 50_000)
                        pts = trimesh.transform_points(g.vertices[::step], matrix)
                        world_meshes.append(trimesh.Trimesh(vertices=pts, faces=np.empty((0, 3), dtype=np.int64), process=False))
            except Exception:
                continue
    if not world_meshes:
        world_meshes = geoms

    # Merge sampled world points for accurate OBB aspect ratio (catches tilted 2D cards)
    pts_chunks = []
    for wm in world_meshes:
        v = np.asarray(wm.vertices)
        if len(v) > 8000:
            v = v[:: max(1, len(v) // 8000)]
        if len(v):
            pts_chunks.append(v)
    all_pts = np.vstack(pts_chunks) if pts_chunks else np.zeros((0, 3))
    all_pts = all_pts[np.all(np.isfinite(all_pts), axis=1)]

    if len(all_pts) >= 4:
        try:
            _xf, obb_ext = trimesh.bounds.oriented_bounds(all_pts)
            obb_dims = sorted(float(x) for x in obb_ext)
        except Exception:
            obb_dims = sorted(float(x) for x in (all_pts.max(axis=0) - all_pts.min(axis=0)))
    elif len(all_pts) > 0:
        obb_dims = sorted(float(x) for x in (all_pts.max(axis=0) - all_pts.min(axis=0)))
    else:
        obb_dims = [0.0, 0.0, 0.0]

    obb_min, obb_mid, obb_max = obb_dims
    flat_max = obb_min / max(obb_max, 1e-9)
    flat_mid = obb_min / max(obb_mid, 1e-9)

    # Normal concentration + welded vertex-coordinate topology (so UV/chunk splits don't fake 100% open edges)
    total_faces = sum(len(g.faces) for g in geoms)
    largest_geom = max(geoms, key=lambda g: len(g.faces))
    sampled_normals_list: list[np.ndarray] = []
    sampled_areas_list: list[np.ndarray] = []
    degen_total = 0
    edge_boundary = 0
    edge_non_manifold = 0
    edge_total = 0
    watertight_faces = 0

    for g in geoms:
        fc = len(g.faces)
        fa = np.asarray(g.area_faces)
        degen_total += int(np.sum(~np.isfinite(fa) | (fa <= 1e-12)))
        step = max(1, fc // 8000)
        fn = np.asarray(g.face_normals[::step])
        fa_s = np.maximum(fa[::step], 1e-12)
        valid_n = np.all(np.isfinite(fn), axis=1)
        if np.any(valid_n):
            sampled_normals_list.append(fn[valid_n])
            sampled_areas_list.append(fa_s[valid_n])

    # Merge world-transformed triangles (when total faces <= 900k) and weld coincident vertices in-memory
    full_world_tris: list[np.ndarray] = []
    full_world_verts: list[np.ndarray] = []
    v_offset = 0
    if total_faces <= 2_500_000 and isinstance(scene, trimesh.Scene) and len(scene.graph.nodes_geometry) > 0:
        for node_name in scene.graph.nodes_geometry:
            try:
                matrix, gk = scene.graph[node_name]
                g = scene.geometry.get(gk)
                if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0:
                    w_verts = trimesh.transform_points(np.asarray(g.vertices), matrix)
                    full_world_verts.append(w_verts)
                    full_world_tris.append(np.asarray(g.faces) + v_offset)
                    v_offset += len(w_verts)
            except Exception:
                continue
    elif total_faces <= 2_500_000:
        for g in geoms:
            full_world_verts.append(np.asarray(g.vertices))
            full_world_tris.append(np.asarray(g.faces) + v_offset)
            v_offset += len(g.vertices)

    if full_world_verts and full_world_tris:
        merged_v = np.vstack(full_world_verts)
        merged_f = np.vstack(full_world_tris)
        diag = max(float(np.linalg.norm(obb_dims)), 1e-6)
        tol = max(1e-7, diag * 2e-4)
        q_pts = np.round(merged_v / tol).astype(np.int64)
        # Map each original vertex to a unique welded vertex ID purely in-memory
        _uniq_q, inverse_idx = np.unique(q_pts, axis=0, return_inverse=True)
        w_faces = inverse_idx[merged_f]
        # Ignore degenerate triangles whose 2+ vertices weld onto the exact same point
        valid_tri = (w_faces[:, 0] != w_faces[:, 1]) & (w_faces[:, 1] != w_faces[:, 2]) & (w_faces[:, 0] != w_faces[:, 2])
        wf = w_faces[valid_tri]
        if len(wf):
            e0 = wf[:, [0, 1]]
            e1 = wf[:, [1, 2]]
            e2 = wf[:, [2, 0]]
            all_edges = np.sort(np.vstack([e0, e1, e2]), axis=1)
            # Pack pair of int64 into structured/1D view or unique axis=0
            _ue, e_counts = np.unique(all_edges, axis=0, return_counts=True)
            edge_total = len(e_counts)
            edge_boundary = int(np.sum(e_counts == 1))
            edge_non_manifold = int(np.sum(e_counts > 2))
            if edge_boundary == 0:
                watertight_faces = total_faces
    else:
        for g in geoms:
            if g.is_watertight:
                watertight_faces += len(g.faces)

    if sampled_normals_list:
        all_fn = np.vstack(sampled_normals_list)
        all_fa = np.concatenate(sampled_areas_list)
        # Measure concentration of normals along the dominant spatial axis via SVD of weighted normals
        w_fn = all_fn * np.sqrt(all_fa)[:, None]
        cov = w_fn.T @ w_fn
        eigvals, eigvecs = np.linalg.eigh(cov)
        dom_vec = eigvecs[:, int(np.argmax(eigvals))]
        dom_planarity = float(np.sum(np.abs(all_fn @ dom_vec) * all_fa) / max(float(np.sum(all_fa)), 1e-9))
    else:
        dom_planarity = 0.0

    # World-space per-instance surface area & fragment dispersion
    inst_areas: list[float] = []
    planar_submeshes = 0
    for wm in world_meshes:
        if len(wm.faces) > 0:
            inst_areas.append(float(wm.area))
            wb = wm.bounds
            if wb is not None:
                wdims = sorted((wb[1] - wb[0]).tolist())
                if wdims[2] > 1e-7 and (wdims[0] / wdims[2]) < 0.08 and len(wm.faces) < 2500:
                    planar_submeshes += 1
    tot_area = max(sum(inst_areas), 1e-9)
    largest_share = (max(inst_areas) / tot_area) if inst_areas else 0.0
    tiny_fragments = sum(1 for a in inst_areas if a < 0.015 * tot_area)

    # Also detect disconnected sub-components inside small single-mesh GLBs (< 120k faces)
    comp_count = len(geoms)
    if len(geoms) == 1 and len(largest_geom.faces) <= 120_000 and len(largest_geom.faces) > 0:
        try:
            parts = largest_geom.split(only_watertight=False)
            if parts:
                comp_count = len(parts)
                part_areas = sorted((float(p.area) for p in parts), reverse=True)
                p_tot = max(sum(part_areas), 1e-9)
                tiny_fragments = max(tiny_fragments, sum(1 for pa in part_areas if pa < 0.01 * p_tot))
        except Exception:
            pass

    wt_share = watertight_faces / max(total_faces, 1)
    boundary_ratio = edge_boundary / max(edge_total, 1)
    degen_ratio = degen_total / max(total_faces, 1)

    # Detect thin/flat 2D GLB cards & floating text labels
    thin_allowed = _allows_thin_profile(item_name, model_title)
    thin_suspected = False
    if not thin_allowed:
        if flat_max < 0.095:
            thin_suspected = True
            flags.append(f"thin_obb_aspect:min/max={flat_max:.3f}")
        elif flat_max < 0.18 and dom_planarity >= 0.78:
            thin_suspected = True
            flags.append(f"planar_extrusion_suspected:planarity={dom_planarity:.2f}")
        elif dom_planarity >= 0.86 and flat_mid < 0.28:
            thin_suspected = True
            flags.append(f"flat_card_normals:planarity={dom_planarity:.2f}")

    floating_suspected = False
    if any(_LABEL_TEXT_RE.search(n) for n in semantic_names) and comp_count >= 3:
        floating_suspected = True
        flags.append("explicit_floating_text_or_label_meshes")
    elif planar_submeshes >= 3 and tiny_fragments >= 3:
        floating_suspected = True
        flags.append(f"floating_planar_cards_or_text:{planar_submeshes}")
    elif comp_count >= 6 and tiny_fragments >= 5 and flat_max < 0.20:
        floating_suspected = True
        flags.append(f"fragmented_flat_components:comp={comp_count},tiny={tiny_fragments}")

    if degen_ratio > 0.03:
        flags.append(f"high_degenerate_faces:{degen_ratio:.3f}")
    if edge_non_manifold > max(300, int(0.025 * max(edge_total, 1))):
        flags.append(f"non_manifold_edges:{edge_non_manifold}")

    # Biological opening assessment (distinguish expected cavities from missing surfaces/defects)
    expects_open = _expects_natural_openings(item_name, anatomical_target, asset_class)
    if edge_total == 0:
        opening_assess: OpeningAssessment = "UNCERTAIN_MANUAL_REVIEW"
    elif degen_ratio > 0.05 or edge_non_manifold > max(500, int(0.04 * edge_total)):
        opening_assess = "POSSIBLE_SCAN_DEFECT"
    elif edge_boundary == 0:
        opening_assess = "NONE_OR_WATERTIGHT"
    elif thin_suspected and boundary_ratio > 0.08:
        opening_assess = "MISSING_GEOMETRY_SUSPECTED"
    elif boundary_ratio > 0.24 and not expects_open:
        opening_assess = "MISSING_GEOMETRY_SUSPECTED"
    elif expects_open and boundary_ratio <= 0.45:
        opening_assess = "ANATOMICALLY_EXPECTED_OPENINGS"
    elif boundary_ratio <= 0.06:
        opening_assess = "ANATOMICALLY_EXPECTED_OPENINGS"
    else:
        opening_assess = "UNCERTAIN_MANUAL_REVIEW"

    # Overall geometry classification
    if thin_suspected:
        geom_quality: GeometryQualityClass = "THIN_OR_FLAT"
    elif opening_assess == "MISSING_GEOMETRY_SUSPECTED":
        geom_quality = "INCOMPLETE"
    elif (
        opening_assess == "POSSIBLE_SCAN_DEFECT"
        or degen_ratio > 0.03
        or (floating_suspected and flat_max < 0.20)
    ):
        geom_quality = "POSSIBLE_DEFECT"
    else:
        geom_quality = "GENUINE_3D"

    return GeometryQualityMetrics(
        obb_dimensions=[round(x, 6) for x in obb_dims],
        obb_flatness_min_max_ratio=round(flat_max, 4),
        obb_flatness_min_mid_ratio=round(flat_mid, 4),
        dominant_normal_planarity=round(dom_planarity, 4),
        watertight_mesh_share=round(wt_share, 4),
        open_boundary_edge_ratio=round(boundary_ratio, 4),
        non_manifold_edge_count=edge_non_manifold,
        degenerate_face_ratio=round(degen_ratio, 5),
        connected_component_count=comp_count,
        submesh_count=len(geoms),
        tiny_fragment_count=tiny_fragments,
        largest_component_area_share=round(largest_share, 4),
        floating_label_suspected=floating_suspected,
        thin_or_flat_suspected=thin_suspected,
        excessive_poly_complexity=excessive_poly_complexity,
        semantic_node_names=semantic_names,
        has_semantic_part_names=has_semantic,
        material_count=material_count,
        texture_count=texture_count,
        opening_assessment=opening_assess,
        geometry_quality=geom_quality,
        geometry_flags=flags,
    )


def analyze_render_visibility(
    views_rendered: dict[str, str | Path],
    bg_rgb: tuple[int, int, int] | None = None,
) -> RenderVisibilityMetrics:
    """Measure brightness, contrast, clipping/framing, and saturation across studio preview PNGs."""
    valid_paths = {k: str(v) for k, v in views_rendered.items() if v and Path(v).is_file()}
    if not valid_paths:
        return RenderVisibilityMetrics(
            views_rendered={},
            low_visibility_suspected=True,
            visibility_flags=["no_rendered_views_available"],
        )

    lumas: list[float] = []
    stds: list[float] = []
    covs: list[float] = []
    sats: list[float] = []

    for _vname, p_str in valid_paths.items():
        with Image.open(p_str) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        if bg_rgb is not None:
            bg = np.array(bg_rgb, dtype=np.float32)
        else:
            # Measure actual rendered background border dynamically (handles Blender AgX/Filmic sRGB gamma)
            h, w, _ = arr.shape
            b = min(8, max(2, h // 16), max(2, w // 16))
            border_pixels = np.vstack([
                arr[:b, :, :].reshape(-1, 3),
                arr[-b:, :, :].reshape(-1, 3),
                arr[:, :b, :].reshape(-1, 3),
                arr[:, -b:, :].reshape(-1, 3),
            ])
            bg = np.median(border_pixels, axis=0)
        dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
        fg_mask = dist > 14.0
        cov = float(np.mean(fg_mask))
        covs.append(cov)
        fg = arr[fg_mask] if np.any(fg_mask) else arr.reshape(-1, 3)
        luma = 0.2126 * fg[:, 0] + 0.7152 * fg[:, 1] + 0.0722 * fg[:, 2]
        lumas.append(float(np.mean(luma)))
        stds.append(float(np.std(luma)))
        cmax = np.max(fg, axis=1)
        cmin = np.min(fg, axis=1)
        sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
        sats.append(float(np.mean(sat)))

    mean_luma = round(float(np.mean(lumas)), 2)
    mean_std = round(float(np.mean(stds)), 2)
    mean_cov = round(float(np.mean(covs)), 4)
    mean_sat = round(float(np.mean(sats)), 4)
    flags: list[str] = []

    if mean_cov < 0.04:
        flags.append(f"tiny_or_missing_foreground:cov={mean_cov:.3f}")
    if mean_cov > 0.88:
        flags.append(f"possible_camera_clipping:cov={mean_cov:.3f}")
    if mean_luma < 45.0:
        flags.append(f"very_dark_surface:luma={mean_luma:.1f}")
    if mean_std < 18.0:
        flags.append(f"low_tonal_contrast:std={mean_std:.1f}")
    if mean_sat < 0.04:
        flags.append(f"achromatic_uncolored_surface:sat={mean_sat:.3f}")

    low_vis = (mean_cov < 0.04) or (mean_luma < 42.0 and mean_std < 22.0) or (mean_std < 12.0)

    return RenderVisibilityMetrics(
        views_rendered=valid_paths,
        mean_luminance=mean_luma,
        luminance_contrast_std=mean_std,
        foreground_coverage_ratio=mean_cov,
        color_saturation_mean=mean_sat,
        low_visibility_suspected=low_vis,
        visibility_flags=flags,
    )
