"""Shared headless Blender 5.3.1 scene, bounds, lighting, and view-rendering utilities."""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector


def clear_scene() -> None:
    """Reset Blender to an empty factory scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def clear_lights_and_cameras() -> None:
    """Remove existing camera and light objects from the current Blender scene."""
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)


def compute_world_bounds(mesh_objs: list[bpy.types.Object]) -> tuple[list[float], list[float], list[float]]:
    """Compute axis-aligned world-space `(min, max, dimensions)` across `mesh_objs`."""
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


def render_view(
    cam_obj: bpy.types.Object,
    center: Vector,
    direction_vec: Vector,
    distance: float,
    out_path: Path,
    res: int | None = None,
) -> None:
    """Aim camera at `center` along `direction_vec * distance` and render PNG to `out_path`."""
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


def render_original_viewer_presentation(
    bmin: list[float],
    bmax: list[float],
    dims: list[float],
    out_path: Path,
    *,
    res: int = 512,
    world_name: str = "AuditOrigViewerWorld",
    cam_name: str = "ViewerCam",
    light_name: str = "ViewerHeadlamp",
) -> str | None:
    """Render first-glance standard glTF viewer approximation (single headlamp, dark bg, unboosted)."""
    clear_lights_and_cameras()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = scene.world or bpy.data.worlds.new(world_name)
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.045, 0.050, 1.0)
        bg.inputs[1].default_value = 0.45

    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    diag = math.sqrt(sum(d * d for d in dims))
    radius = max(diag * 0.5, 0.05)

    cam_data = bpy.data.cameras.new(cam_name)
    cam_data.lens = 45.0
    cam_data.clip_start = max(0.0002, radius * 0.002)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    ldata = bpy.data.lights.new(light_name, type="SUN")
    ldata.energy = 1.4
    lobj = bpy.data.objects.new(light_name, ldata)
    scene.collection.objects.link(lobj)
    lobj.rotation_euler = (math.radians(52.0), math.radians(10.0), math.radians(38.0))

    render_view(cam_obj, center, Vector((0.72, -0.72, 0.42)), radius * 2.35, out_path, res=res)
    return str(out_path) if out_path.is_file() else None
