"""Headless Blender 5.3.1 inspection, normalized multi-view, isolated & original-viewer renderer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import bpy
from mathutils import Vector

_GENERIC_OBJ_NAME_RE = re.compile(
    r"^(object|mesh[\d._]*|node|primitive|geom|geometry|scene|default|root|rootnode|gltf_scenerootnode|sketchfab[_\w.-]*|collada.*|model(?:_material\d*)*|cube|cylinder|sphere|plane|camera|light|empty|geode|[0-9a-f]{16,}.*|.*\.(obj|stl|ply|fbx|fbx.*)\.cleaner.*|.*\.(fbx|obj|stl|ply))$",
    re.I,
)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_model(mesh_path: Path) -> None:
    ext = mesh_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(mesh_path))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(mesh_path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(mesh_path))
    else:
        raise ValueError(f"Unsupported mesh extension for Blender import: {ext}")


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


def _clear_lights_and_cameras() -> None:
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)


def _setup_studio_lighting(bmin: list[float], bmax: list[float], dims: list[float]) -> tuple[bpy.types.Object, Vector, float]:
    _clear_lights_and_cameras()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = scene.world or bpy.data.worlds.new("AuditStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.20, 0.22, 0.25, 1.0)
        bg.inputs[1].default_value = 1.35

    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    diag = math.sqrt(sum(d * d for d in dims))
    radius = max(diag * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("AuditCam")
    cam_data.lens = 45.0
    cam_data.clip_start = max(0.0002, radius * 0.002)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new("AuditCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    lights = (
        ("AuditKeyLight", 2.4, (42.0, 15.0, 35.0)),
        ("AuditFillLight", 1.35, (110.0, -25.0, -140.0)),
        ("AuditRimLight", 1.15, (65.0, 10.0, 165.0)),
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
) -> None:
    scene = bpy.context.scene
    cam_loc = center + direction_vec.normalized() * distance
    cam_obj.location = cam_loc
    look_dir = center - cam_loc
    cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def _render_original_viewer_presentation(
    bmin: list[float],
    bmax: list[float],
    dims: list[float],
    out_path: Path,
) -> str | None:
    """Render first-glance standard glTF viewer approximation (single headlamp, #242424 bg, unboosted)."""
    _clear_lights_and_cameras()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = scene.world or bpy.data.worlds.new("AuditOrigViewerWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        # Neutral dark web-viewer background (~#333336 after AgX/sRGB) + low ambient
        bg.inputs[0].default_value = (0.045, 0.045, 0.050, 1.0)
        bg.inputs[1].default_value = 0.45

    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    diag = math.sqrt(sum(d * d for d in dims))
    radius = max(diag * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("ViewerCam")
    cam_data.lens = 45.0
    cam_data.clip_start = max(0.0002, radius * 0.002)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new("ViewerCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Single soft viewer directional light from camera quadrant (realistic glTF viewer look)
    ldata = bpy.data.lights.new("ViewerHeadlamp", type="SUN")
    ldata.energy = 1.4
    lobj = bpy.data.objects.new("ViewerHeadlamp", ldata)
    scene.collection.objects.link(lobj)
    lobj.rotation_euler = (math.radians(52.0), math.radians(10.0), math.radians(38.0))

    _render_view(cam_obj, center, Vector((0.72, -0.72, 0.42)), radius * 2.35, out_path)
    return str(out_path) if out_path.is_file() else None


def _render_multiview_set(
    bmin: list[float],
    bmax: list[float],
    dims: list[float],
    preview_out: Path | None,
    views_dir: Path | None,
    prefix: str = "",
) -> dict[str, str]:
    cam_obj, center, radius = _setup_studio_lighting(bmin, bmax, dims)
    base_dist = radius * 2.35
    rendered: dict[str, str] = {}

    if views_dir is None:
        if preview_out is not None:
            _render_view(cam_obj, center, Vector((0.72, -0.72, 0.42)), base_dist, preview_out)
            if preview_out.is_file():
                rendered["three_quarter"] = str(preview_out)
        return rendered

    tq_target = preview_out or (views_dir / f"{prefix}three_quarter.png")
    view_specs = (
        ("three_quarter", Vector((0.72, -0.72, 0.42)), base_dist, tq_target),
        ("front", Vector((0.0, -1.0, 0.08)), base_dist, views_dir / f"{prefix}front.png"),
        ("side", Vector((1.0, 0.0, 0.08)), base_dist, views_dir / f"{prefix}side.png"),
        ("rear", Vector((0.0, 1.0, 0.08)), base_dist, views_dir / f"{prefix}rear.png"),
        ("close_up", Vector((0.68, -0.68, 0.28)), radius * 1.42, views_dir / f"{prefix}close_up.png"),
    )
    for vname, vec, dist, out_p in view_specs:
        _render_view(cam_obj, center, vec, dist, out_p)
        if out_p.is_file():
            rendered[vname] = str(out_p)
            if vname == "three_quarter":
                tq_copy = views_dir / f"{prefix}three_quarter.png"
                if tq_copy.resolve() != out_p.resolve():
                    tq_copy.parent.mkdir(parents=True, exist_ok=True)
                    tq_copy.write_bytes(out_p.read_bytes())
                    rendered["three_quarter"] = str(tq_copy)
    return rendered


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("Expected '-- <mesh_path> <report_json> <preview_png> [views_dir] [iso_config_json]'")
    args = sys.argv[sys.argv.index("--") + 1 :]
    mesh_path = Path(args[0])
    report_path = Path(args[1])
    preview_path = Path(args[2])
    views_dir = Path(args[3]) if len(args) >= 4 and args[3].strip() else None
    iso_cfg_path = Path(args[4]) if len(args) >= 5 and args[4].strip() else None

    result: dict = {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "blender_loaded": False,
        "mesh_count": 0,
        "scene_node_count": 0,
        "vertex_count": 0,
        "triangle_count": 0,
        "bounding_box_min": [],
        "bounding_box_max": [],
        "bounding_box_dimensions": [],
        "material_count": 0,
        "texture_count": 0,
        "missing_textures": [],
        "missing_textures_count": 0,
        "object_names": [],
        "material_names": [],
        "semantic_object_names": [],
        "has_semantic_part_names": False,
        "rendered_preview_path": None,
        "views_rendered": {},
        "isolated_views_rendered": {},
        "original_viewer_preview_path": None,
        "error": None,
    }

    try:
        _clear_scene()
        _import_model(mesh_path)

        all_objs = list(bpy.data.objects)
        mesh_objs = [o for o in all_objs if o.type == "MESH" and o.data is not None]
        if not mesh_objs:
            raise ValueError("Blender imported 0 mesh objects")

        bpy.context.view_layer.update()
        vert_cnt = sum(len(o.data.vertices) for o in mesh_objs)
        tri_cnt = sum(max(0, len(p.vertices) - 2) for o in mesh_objs for p in o.data.polygons)
        bmin, bmax, dims = _compute_world_bounds(mesh_objs)

        obj_names = [o.name for o in mesh_objs if o.name]
        sem_names = [
            n for n in obj_names
            if not _GENERIC_OBJ_NAME_RE.match(n.strip())
            and not _GENERIC_OBJ_NAME_RE.match(re.sub(r"[_\s.-]*\d+$", "", n.strip()))
            and not n.strip().startswith("_")
        ]
        mat_names = [m.name for m in bpy.data.materials if m.name]

        images = [im for im in bpy.data.images if im.name not in ("Render Result", "Viewer Node")]
        missing_tex: list[str] = []
        for im in images:
            if im.packed_file is None and im.source == "FILE":
                abs_p = Path(bpy.path.abspath(im.filepath)) if im.filepath else None
                if not abs_p or not abs_p.exists():
                    missing_tex.append(im.filepath or im.name)

        iso_cfg = json.loads(iso_cfg_path.read_text(encoding="utf-8")) if (iso_cfg_path and iso_cfg_path.is_file()) else {}

        # Optional: skip full-scene multiview if caller only requested original viewer + isolated render
        render_scene = bool(iso_cfg.get("render_full_scene", True))
        views_rendered: dict[str, str] = {}
        if render_scene:
            views_rendered = _render_multiview_set(bmin, bmax, dims, preview_path, views_dir=views_dir)

        orig_viewer_path: str | None = None
        if iso_cfg.get("render_original_viewer") and views_dir is not None:
            orig_viewer_path = _render_original_viewer_presentation(
                bmin, bmax, dims, views_dir / "original_viewer.png"
            )

        isolated_views: dict[str, str] = {}
        if iso_cfg.get("render_isolated") and views_dir is not None:
            excl = set(iso_cfg.get("exclude_node_names") or [])
            kept_objs = [o for o in mesh_objs if o.name not in excl] or mesh_objs
            for o in mesh_objs:
                o.hide_render = (o.name in excl)
            ibmin, ibmax, idims = _compute_world_bounds(kept_objs)
            isolated_views = _render_multiview_set(
                ibmin, ibmax, idims, preview_out=None, views_dir=views_dir, prefix="iso_"
            )
            for o in mesh_objs:
                o.hide_render = False

        result.update(
            {
                "blender_loaded": True,
                "mesh_count": len(mesh_objs),
                "scene_node_count": len(all_objs),
                "vertex_count": vert_cnt,
                "triangle_count": tri_cnt,
                "bounding_box_min": bmin,
                "bounding_box_max": bmax,
                "bounding_box_dimensions": dims,
                "material_count": len(bpy.data.materials),
                "texture_count": len(images),
                "missing_textures": missing_tex,
                "missing_textures_count": len(missing_tex),
                "object_names": obj_names[:40],
                "material_names": mat_names[:30],
                "semantic_object_names": sem_names[:25],
                "has_semantic_part_names": len(sem_names) >= 2,
                "rendered_preview_path": str(preview_path) if preview_path.is_file() else None,
                "views_rendered": views_rendered,
                "isolated_views_rendered": isolated_views,
                "original_viewer_preview_path": orig_viewer_path,
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
