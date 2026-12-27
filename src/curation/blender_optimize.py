"""Headless Blender 5.3.1 non-destructive derivative optimizer & museum studio renderer.

Never modifies the source GLB on disk: loads source into a clean factory scene,
applies requested derivative transformations in memory, renders standardized 768x768
studio + original-viewer + 1024x1024 high-res close-up views, and optionally exports
a separate optimized GLB derivative.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_glb(mesh_path: Path) -> None:
    bpy.ops.import_scene.gltf(filepath=str(mesh_path))


def _clear_lights_and_cameras() -> None:
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)


def _compute_world_bounds(mesh_objs: list[bpy.types.Object]) -> tuple[list[float], list[float], list[float]]:
    if not mesh_objs:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]
    for obj in mesh_objs:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            for i in range(3):
                mins[i] = min(mins[i], float(wc[i]))
                maxs[i] = max(maxs[i], float(wc[i]))
    if not all(math.isfinite(v) for v in mins + maxs):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    dims = [round(maxs[i] - mins[i], 6) for i in range(3)]
    return [round(v, 6) for v in mins], [round(v, 6) for v in maxs], dims


def _has_image_texture(mat: bpy.types.Material) -> bool:
    if not mat.use_nodes or not mat.node_tree:
        return False
    return any(n.type == "TEX_IMAGE" and n.image is not None for n in mat.node_tree.nodes)


def _has_vertex_color_link(mat: bpy.types.Material) -> bool:
    if not mat.use_nodes or not mat.node_tree:
        return False
    return any(n.type in ("VERTEX_COLOR", "ATTRIBUTE") for n in mat.node_tree.nodes)


def _apply_material_tuning(
    mesh_objs: list[bpy.types.Object],
    tuning: dict,
) -> dict:
    """Tune PBR material properties non-destructively without destroying textures or vertex colors."""
    base_rgb = tuning.get("base_color_rgb")
    roughness = tuning.get("roughness")
    spec = tuning.get("specular_ior_level")
    only_untextured = bool(tuning.get("only_untextured", True))

    updated_mats: list[str] = []
    skipped_mats: list[str] = []

    seen: set[str] = set()
    for obj in mesh_objs:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen:
                continue
            seen.add(mat.name)
            has_tex = _has_image_texture(mat)
            has_vcol = _has_vertex_color_link(mat)
            if only_untextured and (has_tex or has_vcol):
                skipped_mats.append(mat.name)
                continue

            if not mat.use_nodes:
                mat.use_nodes = True
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            # Update Base Color ONLY when material has no image texture or vertex color input
            if base_rgb and not has_tex and not has_vcol and "Base Color" in bsdf.inputs:
                bc_in = bsdf.inputs["Base Color"]
                if not bc_in.is_linked:
                    bc_in.default_value = (float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2]), 1.0)
            if roughness is not None and "Roughness" in bsdf.inputs:
                r_in = bsdf.inputs["Roughness"]
                if not r_in.is_linked:
                    r_in.default_value = float(roughness)
            if spec is not None and "Specular IOR Level" in bsdf.inputs:
                s_in = bsdf.inputs["Specular IOR Level"]
                if not s_in.is_linked:
                    s_in.default_value = float(spec)
            updated_mats.append(mat.name)

    return {"updated_materials": updated_mats, "skipped_materials": skipped_mats}


def _sample_color_attribute_buckets(mesh_objs: list[bpy.types.Object]) -> int:
    """Count quantized RGB buckets across Blender mesh color_attributes."""
    buckets: set[tuple[int, int, int]] = set()
    for obj in mesh_objs:
        for attr in obj.data.color_attributes:
            data = attr.data
            n = len(data)
            if n == 0:
                continue
            step = max(1, n // 8000)
            for idx in range(0, n, step):
                c = data[idx].color
                buckets.add((int(c[0] * 15), int(c[1] * 15), int(c[2] * 15)))
    return len(buckets)


def _apply_controlled_decimation(
    mesh_objs: list[bpy.types.Object],
    ratio: float,
    weld_before_decimate: bool = False,
) -> dict:
    """Apply Collapse Decimate modifier while optionally welding split glTF chunk seams and preserving vertex colors."""
    bpy.context.view_layer.update()
    before_tris = sum(max(0, len(p.vertices) - 2) for o in mesh_objs for p in o.data.polygons)
    before_verts = sum(len(o.data.vertices) for o in mesh_objs)
    color_attrs_before = sorted({attr.name for o in mesh_objs for attr in o.data.color_attributes})
    color_buckets_before = _sample_color_attribute_buckets(mesh_objs)

    target_objs = list(mesh_objs)
    welded_chunks = False
    if weld_before_decimate and len(target_objs) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in target_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = target_objs[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.view_layer.objects.active
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=1e-5)
        bpy.ops.object.mode_set(mode="OBJECT")
        merged_obj.select_set(False)
        target_objs = [merged_obj]
        welded_chunks = True

    for obj in target_objs:
        if len(obj.data.polygons) < 40:
            continue
        bpy.ops.object.select_all(action="DESELECT")
        mod = obj.modifiers.new(name="MuseumDecimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = float(ratio)
        if hasattr(mod, "use_collapse_triangulate"):
            mod.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    bpy.context.view_layer.update()
    after_tris = sum(max(0, len(p.vertices) - 2) for o in target_objs for p in o.data.polygons)
    after_verts = sum(len(o.data.vertices) for o in target_objs)
    color_attrs_after = sorted({attr.name for o in target_objs for attr in o.data.color_attributes})
    color_buckets_after = _sample_color_attribute_buckets(target_objs)

    return {
        "ratio_requested": ratio,
        "weld_before_decimate": welded_chunks,
        "before_triangles": int(before_tris),
        "after_triangles": int(after_tris),
        "before_vertices": int(before_verts),
        "after_vertices": int(after_verts),
        "actual_reduction_ratio": round(after_tris / max(before_tris, 1), 4),
        "color_attributes_before": color_attrs_before,
        "color_attributes_after": color_attrs_after,
        "color_buckets_before": color_buckets_before,
        "color_buckets_after": color_buckets_after,
        "color_attributes_preserved": (
            color_attrs_before == color_attrs_after
            and (color_buckets_before == 0 or color_buckets_after >= max(2, min(color_buckets_before, 8)))
        ),
    }


def _setup_museum_lighting(
    bmin: list[float],
    bmax: list[float],
    dims: list[float],
    bg_rgb: list[float],
    key_energy: float = 2.0,
    fill_energy: float = 1.15,
    rim_energy: float = 0.95,
    world_strength: float = 1.05,
    res: int = 768,
) -> tuple[bpy.types.Object, Vector, float]:
    _clear_lights_and_cameras()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = scene.world or bpy.data.worlds.new("MuseumOptWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]), 1.0)
        bg.inputs[1].default_value = float(world_strength)

    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    diag = math.sqrt(sum(d * d for d in dims))
    radius = max(diag * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("MuseumOptCam")
    cam_data.lens = 45.0
    cam_data.clip_start = max(0.0002, radius * 0.002)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new("MuseumOptCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    lights = (
        ("OptKeyLight", float(key_energy), (42.0, 15.0, 35.0)),
        ("OptFillLight", float(fill_energy), (110.0, -25.0, -140.0)),
        ("OptRimLight", float(rim_energy), (65.0, 10.0, 165.0)),
    )
    for lname, energy, rot_deg in lights:
        ldata = bpy.data.lights.new(lname, type="SUN")
        ldata.energy = energy
        lobj = bpy.data.objects.new(lname, ldata)
        scene.collection.objects.link(lobj)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    return cam_obj, center, radius


def _render_view(
    cam_obj: bpy.types.Object,
    center: Vector,
    direction_vec: Vector,
    distance: float,
    out_path: Path,
    res: int | None = None,
) -> None:
    scene = bpy.context.scene
    if res is not None:
        scene.render.resolution_x = res
        scene.render.resolution_y = res
    cam_loc = center + direction_vec.normalized() * distance
    cam_obj.location = cam_loc
    look_dir = center - cam_loc
    cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def _render_original_viewer(bmin: list[float], bmax: list[float], dims: list[float], out_path: Path) -> str | None:
    _clear_lights_and_cameras()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = scene.world or bpy.data.worlds.new("OptOrigWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.045, 0.050, 1.0)
        bg.inputs[1].default_value = 0.45

    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    diag = math.sqrt(sum(d * d for d in dims))
    radius = max(diag * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("OptOrigCam")
    cam_data.lens = 45.0
    cam_data.clip_start = max(0.0002, radius * 0.002)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new("OptOrigCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    ldata = bpy.data.lights.new("OptOrigHeadlamp", type="SUN")
    ldata.energy = 1.4
    lobj = bpy.data.objects.new("OptOrigHeadlamp", ldata)
    scene.collection.objects.link(lobj)
    lobj.rotation_euler = (math.radians(52.0), math.radians(10.0), math.radians(38.0))

    _render_view(cam_obj, center, Vector((0.72, -0.72, 0.42)), radius * 2.35, out_path, res=768)
    return str(out_path) if out_path.is_file() else None


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("Expected '-- <src_glb> <out_glb> <cfg_json> <report_json> <renders_dir>'")
    args = sys.argv[sys.argv.index("--") + 1 :]
    src_glb = Path(args[0])
    out_glb = Path(args[1]) if args[1].strip() else None
    cfg = json.loads(Path(args[2]).read_text(encoding="utf-8"))
    report_path = Path(args[3])
    renders_dir = Path(args[4])
    renders_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "success": False,
        "source_glb": str(src_glb),
        "derivative_glb": None,
        "removed_objects": [],
        "material_tuning": {},
        "decimation": {},
        "views_rendered": {},
        "macro_closeups": {},
        "original_viewer_preview_path": None,
        "error": None,
    }

    try:
        _clear_scene()
        _import_glb(src_glb)

        # 1. Remove auxiliary/calibration objects if specified
        remove_names = set(cfg.get("remove_objects") or [])
        removed: list[str] = []
        if remove_names:
            for obj in list(bpy.data.objects):
                if obj.type == "MESH" and obj.name in remove_names:
                    removed.append(obj.name)
                    bpy.data.objects.remove(obj, do_unlink=True)
            bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        result["removed_objects"] = removed

        mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data is not None]
        if not mesh_objs:
            raise ValueError("Zero mesh objects remain after optimization step")

        # 2. Optional PBR material / surface response tuning (non-destructive)
        if cfg.get("material_tuning"):
            result["material_tuning"] = _apply_material_tuning(mesh_objs, cfg["material_tuning"])

        # 3. Optional controlled decimation (with optional glTF chunk seam welding & COLOR_0 check)
        if cfg.get("decimate_ratio") is not None:
            result["decimation"] = _apply_controlled_decimation(
                mesh_objs,
                float(cfg["decimate_ratio"]),
                weld_before_decimate=bool(cfg.get("weld_before_decimate", False)),
            )
            mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data is not None]

        bpy.context.view_layer.update()
        bmin, bmax, dims = _compute_world_bounds(mesh_objs)
        result["bounding_box_min"] = bmin
        result["bounding_box_max"] = bmax
        result["bounding_box_dimensions"] = dims
        result["vertex_count"] = sum(len(o.data.vertices) for o in mesh_objs)
        result["triangle_count"] = sum(max(0, len(p.vertices) - 2) for o in mesh_objs for p in o.data.polygons)
        result["mesh_count"] = len(mesh_objs)

        # 4. Export separate derivative GLB (never touches source_glb)
        if out_glb is not None and not cfg.get("inspect_only", False):
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.export_scene.gltf(
                filepath=str(out_glb),
                export_format="GLB",
                export_vertex_color="ACTIVE",
                export_all_vertex_colors=True,
                export_attributes=True,
                export_normals=True,
                export_texcoords=True,
                export_materials="EXPORT",
                export_apply=True,
                export_yup=True,
            )
            if out_glb.is_file():
                result["derivative_glb"] = str(out_glb)

        # 5. Standardized 5-view museum studio renders (768x768) + 1024x1024 annotation close-up
        bg_rgb = cfg.get("studio_bg_rgb") or [0.16, 0.18, 0.21]
        key_e = float(cfg.get("key_energy", 2.0))
        fill_e = float(cfg.get("fill_energy", 1.15))
        rim_e = float(cfg.get("rim_energy", 0.95))
        w_str = float(cfg.get("world_strength", 1.05))
        cam_obj, center, radius = _setup_museum_lighting(
            bmin, bmax, dims, bg_rgb=bg_rgb, key_energy=key_e, fill_energy=fill_e, rim_energy=rim_e, world_strength=w_str, res=768
        )
        base_dist = radius * 2.28
        view_specs = (
            ("three_quarter", Vector((0.72, -0.72, 0.42)), base_dist, 768),
            ("front", Vector((0.0, -1.0, 0.08)), base_dist, 768),
            ("side", Vector((1.0, 0.0, 0.08)), base_dist, 768),
            ("rear", Vector((0.0, 1.0, 0.08)), base_dist, 768),
            ("close_up", Vector((0.68, -0.68, 0.28)), radius * 1.38, 768),
            ("closeup_hi_res", Vector((0.66, -0.70, 0.24)), radius * 1.16, 1024),
        )
        views_rendered: dict[str, str] = {}
        for vname, dvec, dist, r_px in view_specs:
            out_p = renders_dir / f"{vname}.png"
            _render_view(cam_obj, center, dvec, dist, out_p, res=r_px)
            if out_p.is_file():
                views_rendered[vname] = str(out_p)
        result["views_rendered"] = views_rendered

        # Extra macro close-ups if requested (e.g. MUS-056 dorsal horn / ventral boundary / posterior elytra)
        macro_specs = cfg.get("macro_closeups") or []
        macro_out: dict[str, str] = {}
        for spec in macro_specs:
            mname = str(spec["name"])
            dvec = Vector(spec["dir"])
            zoom = float(spec.get("radius_scale", 1.08))
            offset = Vector(spec.get("center_offset_frac", [0.0, 0.0, 0.0]))
            m_center = center + Vector((offset.x * dims[0], offset.y * dims[1], offset.z * dims[2]))
            mp = renders_dir / f"macro_{mname}.png"
            _render_view(cam_obj, m_center, dvec, radius * zoom, mp, res=1024)
            if mp.is_file():
                macro_out[mname] = str(mp)
        result["macro_closeups"] = macro_out

        # 6. Original-material viewer comparison render (768x768)
        result["original_viewer_preview_path"] = _render_original_viewer(
            bmin, bmax, dims, renders_dir / "original_viewer.png"
        )
        result["success"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
