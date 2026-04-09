#!/usr/bin/env python3
"""Blender Python script for rendering LEGO build-step images.

This script is invoked by Blender in headless mode::

    blender --background --python blender_script.py -- input.json

It reads a JSON scene description, creates brick meshes with studs,
sets up an isometric camera, and renders to PNG.

**Performance notes** — all bricks sharing the same material colour are
batched into a *single* mesh object via ``bmesh``, and studs are stamped
from a pre-built template rather than spawned with ``bpy.ops``.  Context
(dimmed) bricks skip studs entirely.  This keeps the Blender scene at
O(colours) objects instead of O(bricks × studs).

JSON schema
-----------
{
  "bricks": [
    {
      "x": 0, "y": 0, "z": 0,
      "width": 1, "depth": 1, "height_plates": 3,
      "rotation_deg": 0,
      "color_rgb": [196, 40, 27],
      "highlight": true
    },
    ...
  ],
  "output_path": "/tmp/step_01.png",
  "resolution": [800, 600],
  "thumbnail": false,
  "camera_azimuth": 45,
  "camera_elevation": 30,
  "zoom_factor": 1.0
}
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict

# Blender's bpy is only available inside Blender
import bpy  # type: ignore
import bmesh  # type: ignore
from mathutils import Vector, Matrix  # type: ignore

# ---------------------------------------------------------------------------
# LEGO dimensions in millimetres (used as Blender units)
# ---------------------------------------------------------------------------
STUD_PITCH = 8.0       # mm between stud centres
PLATE_HEIGHT = 3.2     # mm per plate unit
STUD_RADIUS = 2.4      # mm
STUD_HEIGHT = 1.8      # mm
WALL_INSET = 0.1       # mm visual gap between adjacent bricks
STUD_SEGMENTS = 12     # vertex count per stud ring (lower = faster)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clear_scene() -> None:
    """Remove all default objects from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in bpy.data.meshes:
        if block.users == 0:
            bpy.data.meshes.remove(block)
    for block in bpy.data.materials:
        if block.users == 0:
            bpy.data.materials.remove(block)


def _make_material(name: str, rgb: tuple[int, int, int],
                   alpha: float = 1.0) -> bpy.types.Material:
    """Create a simple diffuse material with the given RGB color."""
    mat = bpy.data.materials.new(name=name)
    # Forward-compatible: only enable nodes if not already present (Blender 6.0+)
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)

    # Handle transparency for context (previous-step) bricks
    if alpha < 1.0:
        # Context bricks: semi-transparent so new bricks stand out
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Roughness"].default_value = 0.6
    else:
        # New-step bricks: fully opaque, solid plastic look
        if hasattr(mat, "blend_method"):
            mat.blend_method = "OPAQUE"
        bsdf.inputs["Alpha"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.3
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Transmission" in bsdf.inputs:
            bsdf.inputs["Transmission"].default_value = 0.0

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.5

    return mat


# ---------------------------------------------------------------------------
# Pre-built stud template (unit cylinder at origin, Z-up)
# ---------------------------------------------------------------------------

def _stud_template_geometry(
    segments: int = STUD_SEGMENTS,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    """Return (verts, faces) for a unit stud cylinder centred at origin.

    The cylinder has radius ``STUD_RADIUS``, height ``STUD_HEIGHT``,
    base at z=0.  Caller offsets the verts to the desired position.
    """
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []

    r = STUD_RADIUS
    h = STUD_HEIGHT

    # Bottom ring (indices 0..seg-1)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        verts.append((r * math.cos(angle), r * math.sin(angle), 0.0))

    # Top ring (indices seg..2*seg-1)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        verts.append((r * math.cos(angle), r * math.sin(angle), h))

    # Bottom cap
    bottom_center = len(verts)
    verts.append((0.0, 0.0, 0.0))
    for i in range(segments):
        ni = (i + 1) % segments
        faces.append((bottom_center, ni, i))

    # Top cap
    top_center = len(verts)
    verts.append((0.0, 0.0, h))
    for i in range(segments):
        ni = (i + 1) % segments
        faces.append((top_center, segments + i, segments + ni))

    # Side faces
    for i in range(segments):
        ni = (i + 1) % segments
        faces.append((i, ni, segments + ni, segments + i))

    return verts, faces


# Pre-compute once at module load
_STUD_VERTS, _STUD_FACES = _stud_template_geometry()


def _box_verts_faces(
    cx: float, cy: float, cz: float,
    sx: float, sy: float, sz: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    """Return (verts, faces) for an axis-aligned box.

    ``cx, cy, cz`` = centre;  ``sx, sy, sz`` = full extents.
    """
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    v = [
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
    ]
    f = [
        (0, 1, 2, 3),  # bottom
        (4, 7, 6, 5),  # top
        (0, 4, 5, 1),  # front
        (2, 6, 7, 3),  # back
        (0, 3, 7, 4),  # left
        (1, 5, 6, 2),  # right
    ]
    return v, f


# ---------------------------------------------------------------------------
# Batched mesh builder
# ---------------------------------------------------------------------------

def _add_geometry_to_bmesh(
    bm: bmesh.types.BMesh,
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
) -> None:
    """Append raw verts/faces into an existing bmesh."""
    base = len(bm.verts)
    for v in verts:
        bm.verts.new(v)
    bm.verts.ensure_lookup_table()
    for f in faces:
        try:
            bm.faces.new([bm.verts[base + i] for i in f])
        except ValueError:
            pass  # duplicate face — skip silently


def _stamp_stud(
    bm: bmesh.types.BMesh,
    x_center: float,
    y_center: float,
    z_base: float,
) -> None:
    """Stamp a stud into *bm* at the given world position."""
    offset_verts = [
        (v[0] + x_center, v[1] + y_center, v[2] + z_base)
        for v in _STUD_VERTS
    ]
    _add_geometry_to_bmesh(bm, offset_verts, _STUD_FACES)


def _add_brick_to_bmesh(
    bm: bmesh.types.BMesh,
    bx: float, by: float, bz: float,
    width_studs: int, depth_studs: int, height_plates: int,
    rotation_deg: int,
    add_studs: bool = True,
) -> None:
    """Add one brick's geometry (body + optional studs) into *bm*."""
    w_mm = width_studs * STUD_PITCH - WALL_INSET * 2
    d_mm = depth_studs * STUD_PITCH - WALL_INSET * 2
    h_mm = height_plates * PLATE_HEIGHT

    cx = bx + (width_studs * STUD_PITCH) / 2.0
    cy = by + (depth_studs * STUD_PITCH) / 2.0
    cz = bz + h_mm / 2.0

    # Collect all geometry for this brick so we can rotate as a group
    pre_verts_count = len(bm.verts)

    # Body
    box_v, box_f = _box_verts_faces(cx, cy, cz, w_mm, d_mm, h_mm)
    _add_geometry_to_bmesh(bm, box_v, box_f)

    # Studs on top
    if add_studs:
        z_top = bz + h_mm
        for sx in range(width_studs):
            for sy in range(depth_studs):
                stud_cx = bx + sx * STUD_PITCH + STUD_PITCH / 2.0
                stud_cy = by + sy * STUD_PITCH + STUD_PITCH / 2.0
                _stamp_stud(bm, stud_cx, stud_cy, z_top)

    # Rotate around the brick's grid origin if needed
    if rotation_deg != 0:
        bm.verts.ensure_lookup_table()
        rad = math.radians(rotation_deg)
        rot_matrix = Matrix.Rotation(rad, 4, "Z")
        pivot = Vector((bx, by, 0.0))
        for i in range(pre_verts_count, len(bm.verts)):
            v = bm.verts[i]
            co = Vector(v.co) - pivot
            co = rot_matrix @ co
            v.co = co + pivot


def _build_batched_scene(bricks: list[dict]) -> None:
    """Create all brick geometry batched by material key.

    Each unique ``(r, g, b, highlight)`` combination gets ONE mesh object,
    keeping the Blender scene tiny regardless of brick count.
    """
    # Group bricks by material key
    MaterialKey = tuple  # (r, g, b, alpha)
    groups: dict[MaterialKey, list[dict]] = defaultdict(list)
    for brick in bricks:
        rgb = tuple(brick.get("color_rgb", [163, 162, 164]))
        is_highlight = brick.get("highlight", True)
        alpha = 1.0 if is_highlight else 0.3
        key = (rgb[0], rgb[1], rgb[2], alpha)
        groups[key].append(brick)

    # Build one mesh per material group
    for mat_key, group_bricks in groups.items():
        r, g, b, alpha = mat_key
        is_highlight = alpha >= 1.0

        bm = bmesh.new()

        for brick in group_bricks:
            bx = brick["x"] * STUD_PITCH
            by = brick["y"] * STUD_PITCH
            bz = brick["z"] * PLATE_HEIGHT

            _add_brick_to_bmesh(
                bm,
                bx, by, bz,
                brick["width"],
                brick["depth"],
                brick["height_plates"],
                brick.get("rotation_deg", 0),
                add_studs=is_highlight,  # skip studs for context bricks
            )

        # Convert bmesh → Blender mesh → object
        mesh = bpy.data.meshes.new(f"batch_{r}_{g}_{b}_{int(alpha*100)}")
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.scene.collection.objects.link(obj)

        # Assign shared material
        mat_name = f"mat_{r}_{g}_{b}_{int(alpha*100)}"
        mat = _make_material(mat_name, (r, g, b), alpha=alpha)
        obj.data.materials.append(mat)

        # Smooth shading for nicer studs
        if is_highlight:
            for poly in mesh.polygons:
                poly.use_smooth = True

        # Tag highlighted objects for Freestyle edge rendering
        # We'll use this to apply thicker edges to new pieces
        if is_highlight:
            obj["is_new_piece"] = True
        else:
            obj["is_new_piece"] = False


# ---------------------------------------------------------------------------
# Camera & lighting
# ---------------------------------------------------------------------------

def _setup_camera_isometric(
    target: Vector,
    distance: float,
    azimuth_deg: float = 45.0,
    elevation_deg: float = 30.0,
    resolution: tuple[int, int] = (800, 600),
) -> None:
    """Set up an orthographic camera with an isometric-like angle."""
    scene = bpy.context.scene
    scene.render.resolution_x = resolution[0]
    scene.render.resolution_y = resolution[1]
    scene.render.resolution_percentage = 100

    cam_data = bpy.data.cameras.new(name="InstructionCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = distance * 1.0
    cam_obj = bpy.data.objects.new("InstructionCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cam_x = target.x + distance * math.cos(el) * math.cos(az)
    cam_y = target.y + distance * math.cos(el) * math.sin(az)
    cam_z = target.z + distance * math.sin(el)
    cam_obj.location = Vector((cam_x, cam_y, cam_z))

    direction = target - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def _setup_lighting(target: Vector, distance: float) -> None:
    """Add key + fill lights for clean instruction renders."""
    # Key light
    key_data = bpy.data.lights.new(name="KeyLight", type="SUN")
    key_data.energy = 3.0
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    key_obj.location = target + Vector((distance, -distance * 0.5, distance * 1.5))
    key_obj.rotation_euler = (math.radians(45), 0, math.radians(45))
    bpy.context.scene.collection.objects.link(key_obj)

    # Fill light
    fill_data = bpy.data.lights.new(name="FillLight", type="SUN")
    fill_data.energy = 1.5
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = target + Vector((-distance, distance * 0.5, distance))
    fill_obj.rotation_euler = (math.radians(45), 0, math.radians(-135))
    bpy.context.scene.collection.objects.link(fill_obj)

    # World background
    world = bpy.data.worlds.get("World")
    if world is None:
        world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    # Forward-compatible: only enable nodes if not already present (Blender 6.0+)
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.95, 0.95, 0.95, 1.0)
        bg.inputs["Strength"].default_value = 0.8


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render_scene(config: dict) -> None:
    """Build and render the scene from a JSON config dict."""
    t_start = time.time()
    _clear_scene()

    bricks = config.get("bricks", [])
    output_path = config["output_path"]
    resolution = tuple(config.get("resolution", [800, 600]))
    azimuth = config.get("camera_azimuth", 45)
    elevation = config.get("camera_elevation", 30)
    is_thumbnail = config.get("thumbnail", False)
    enable_freestyle = config.get("enable_freestyle", True)
    zoom_factor = config.get("zoom_factor", 1.0)

    print(f"[rubric] Rendering {len(bricks)} bricks → {output_path}")

    if not bricks:
        scene = bpy.context.scene
        scene.render.resolution_x = resolution[0]
        scene.render.resolution_y = resolution[1]
        scene.render.filepath = output_path
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)
        return

    # Build all geometry using batched bmesh approach
    t_geo = time.time()
    _build_batched_scene(bricks)
    print(f"[rubric] Geometry built in {time.time() - t_geo:.2f}s")

    # Compute bounding box from NEW bricks only (highlighted pieces)
    # This ensures camera centers on the parts being added in this step
    new_min = Vector((1e9, 1e9, 1e9))
    new_max = Vector((-1e9, -1e9, -1e9))
    new_brick_count = 0
    for brick in bricks:
        if not brick.get("highlight", True):
            continue

        new_brick_count += 1
        bx = brick["x"] * STUD_PITCH
        by = brick["y"] * STUD_PITCH
        bz = brick["z"] * PLATE_HEIGHT
        w_mm = brick["width"] * STUD_PITCH
        d_mm = brick["depth"] * STUD_PITCH
        h_mm = brick["height_plates"] * PLATE_HEIGHT
        corner_min = Vector((bx, by, bz))
        corner_max = Vector((bx + w_mm, by + d_mm, bz + h_mm + STUD_HEIGHT))
        new_min.x = min(new_min.x, corner_min.x)
        new_min.y = min(new_min.y, corner_min.y)
        new_min.z = min(new_min.z, corner_min.z)
        new_max.x = max(new_max.x, corner_max.x)
        new_max.y = max(new_max.y, corner_max.y)
        new_max.z = max(new_max.z, corner_max.z)

    if new_brick_count > 0:
        center = (new_min + new_max) / 2.0
        extent = (new_max - new_min).length
        extent = extent * 1.5
    else:
        center = Vector((0, 0, 0))
        extent = 100.0

    # Apply zoom_factor: >1.0 zooms out, <1.0 zooms in
    distance = max(extent * 1.0 * zoom_factor, 50.0)
    if is_thumbnail:
        distance = max(extent * 0.87, 30.0)

    _setup_camera_isometric(center, distance, azimuth, elevation, resolution)
    _setup_lighting(center, distance)

    # Render settings
    scene = bpy.context.scene
    scene.render.filepath = output_path
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = True

    # Detect available render engines and use EEVEE
    scene.render.engine = "BLENDER_EEVEE"

    # EEVEE optimization settings
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 8
        if hasattr(scene.eevee, "use_gtao"):
            scene.eevee.use_gtao = False
        if hasattr(scene.eevee, "use_bloom"):
            scene.eevee.use_bloom = False
        if hasattr(scene.eevee, "use_ssr"):
            scene.eevee.use_ssr = False

    scene.render.image_settings.color_mode = "RGBA"

    # Enable Freestyle for edge rendering (only for step images, not cover/part key)
    if enable_freestyle:
        scene.render.use_freestyle = True

        # Remove all existing linesets safely
        view_layer = scene.view_layers[0]
        if hasattr(view_layer, "freestyle_settings"):
            freestyle = view_layer.freestyle_settings
            if hasattr(freestyle, "linesets"):
                for lineset in list(freestyle.linesets):
                    freestyle.linesets.remove(lineset)

        # Context pieces lineset (thinner, gray edges) — renders first (background)
        lineset_context = scene.view_layers[0].freestyle_settings.linesets.new("ContextPieces")
        lineset_context.select_by_collection = False
        lineset_context.select_silhouette = True
        lineset_context.select_border = False
        lineset_context.select_crease = False
        lineset_context.visibility = 'VISIBLE'
        lineset_context.linestyle.thickness = 0.8
        lineset_context.linestyle.color = (0.3, 0.3, 0.3)
        lineset_context.linestyle.alpha = 0.6

        # New pieces lineset (thicker, black edges) — renders second (on top)
        lineset_new = scene.view_layers[0].freestyle_settings.linesets.new("NewPieces")
        lineset_new.select_by_collection = False
        lineset_new.select_silhouette = True
        lineset_new.select_border = True
        lineset_new.select_crease = True
        # Use VISIBLE mode so new-piece edges only show where they are
        # actually visible — not through context bricks.  This ensures
        # new bricks look solid and opaque rather than wireframe/ghostly.
        lineset_new.visibility = 'VISIBLE'

        # Move highlighted objects to a dedicated collection for filtering
        if hasattr(lineset_new, "collection"):
            new_pieces_col = bpy.data.collections.get("NewPieces")
            if new_pieces_col is None:
                new_pieces_col = bpy.data.collections.new("NewPieces")
                scene.collection.children.link(new_pieces_col)

            for obj in list(scene.collection.objects):
                if obj.get("is_new_piece", False):
                    scene.collection.objects.unlink(obj)
                    new_pieces_col.objects.link(obj)

            lineset_new.collection = new_pieces_col
            lineset_new.select_by_collection = True

        lineset_new.linestyle.thickness = 3.5
        lineset_new.linestyle.color = (0.0, 0.0, 0.0)
        lineset_new.linestyle.alpha = 1.0
    else:
        scene.render.use_freestyle = False

    t_render = time.time()
    print("[rubric] Starting render...")
    try:
        bpy.ops.render.render(write_still=True)
        print(f"[rubric] Render complete.")
        print(f"[rubric] Render done in {time.time() - t_render:.2f}s "
              f"(total {time.time() - t_start:.2f}s)")
    except Exception as e:
        print(f"[rubric] ERROR: Render failed: {e}")
        raise


# ---------------------------------------------------------------------------
# Entry point (called by Blender)
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse command-line args and render."""
    argv = sys.argv
    separator_idx = argv.index("--") if "--" in argv else -1
    if separator_idx < 0 or separator_idx + 1 >= len(argv):
        print("Usage: blender --background --python blender_script.py -- input.json")
        sys.exit(1)

    json_path = argv[separator_idx + 1]
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    render_scene(config)


if __name__ == "__main__":
    main()

