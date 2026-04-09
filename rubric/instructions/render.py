"""Render build-step images by calling Blender in headless mode.

Falls back to a simple matplotlib-based renderer if Blender is not
available on the system PATH.

Public API
----------
render_step_image : Render one build step to a PNG file.
render_part_thumbnail : Render a single part type to a small PNG thumbnail.
find_blender : Locate the Blender executable.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from rubric.catalog.catalog import Catalog, PartDef
from rubric.instructions.decompose import BuildStep, _get_rotated_dims
from rubric.instructions.ordering import OrderedStep, VizMode
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# Common LDraw color code → RGB mapping (subset for rendering)
LDRAW_COLOR_RGB: dict[int, tuple[int, int, int]] = {
    0: (33, 33, 33),        # Black
    1: (0, 85, 191),        # Blue
    2: (0, 127, 23),        # Green
    3: (0, 181, 166),       # Dark Turquoise
    4: (196, 40, 27),       # Red
    5: (223, 102, 149),     # Dark Pink
    6: (92, 32, 0),         # Brown
    7: (163, 162, 164),     # Light Gray
    8: (99, 95, 97),        # Dark Gray
    9: (107, 171, 220),     # Light Blue
    10: (75, 151, 74),      # Bright Green
    11: (85, 165, 175),     # Light Turquoise
    12: (242, 112, 94),     # Salmon
    13: (252, 151, 172),    # Pink
    14: (245, 205, 47),     # Yellow
    15: (242, 243, 242),    # White
    19: (232, 207, 161),    # Tan
    22: (129, 0, 123),      # Purple
    25: (254, 138, 24),     # Orange
    26: (218, 0, 170),      # Magenta
    27: (159, 195, 18),     # Lime
    28: (73, 103, 59),      # Dark Tan → actually Sand Green
    29: (228, 173, 200),    # Medium Lavender
    33: (0, 32, 160),       # Trans Dark Blue
    36: (201, 26, 9),       # Trans Red
    46: (245, 205, 47),     # Trans Yellow (same as yellow)
    47: (252, 252, 252),    # Trans Clear
    70: (105, 64, 39),      # Reddish Brown
    71: (163, 162, 164),    # Light Bluish Gray
    72: (99, 95, 97),       # Dark Bluish Gray
    73: (110, 153, 201),    # Medium Blue
    78: (247, 209, 166),    # Light Nougat
    84: (204, 163, 115),    # Medium Nougat
    85: (76, 47, 146),      # Dark Purple
    226: (253, 234, 140),   # Bright Light Yellow
    272: (46, 85, 127),     # Dark Blue
    288: (39, 70, 44),      # Dark Green
    308: (53, 33, 0),       # Dark Brown
    320: (120, 0, 28),      # Dark Red
    326: (226, 249, 154),   # Yellowish Green
    330: (119, 201, 119),   # Bright Green (alt)
    378: (160, 188, 172),   # Sand Green
    379: (106, 121, 68),    # Sand Green (alt)
    484: (171, 97, 52),     # Dark Orange
}

# Blender unit constants (must match blender_script.py)
_STUD_PITCH = 8.0       # mm between stud centres
_PLATE_HEIGHT = 3.2      # mm per plate unit
_STUD_HEIGHT = 1.8       # mm


def _color_for_id(color_id: int) -> tuple[int, int, int]:
    """Look up RGB for an LDraw color code, with fallback."""
    return LDRAW_COLOR_RGB.get(color_id, (163, 162, 164))


# ---------------------------------------------------------------------------
# Blender detection
# ---------------------------------------------------------------------------

def find_blender() -> Optional[str]:
    """Return path to Blender executable, or None if not found."""
    # Check environment variable first
    env_path = os.environ.get("BLENDER_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path

    # Check common locations
    blender = shutil.which("blender")
    if blender:
        return blender

    # Platform-specific common paths
    common_paths = [
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        "/snap/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for p in common_paths:
        if os.path.isfile(p):
            return p

    return None


# ---------------------------------------------------------------------------
# Blender rendering
# ---------------------------------------------------------------------------

def _build_brick_data(
    placement: Placement,
    catalog: Catalog,
    highlight: bool = True,
) -> dict:
    """Convert a Placement into a brick dict for the Blender JSON config."""
    part = catalog.get_part(placement.part_id)
    ew, ed = _get_rotated_dims(part, placement.rotation)
    return {
        "x": int(placement.x),  # Convert numpy int64 to Python int
        "y": int(placement.y),
        "z": int(placement.z),
        "width": int(ew),
        "depth": int(ed),
        "height_plates": int(part.height_plates),
        "rotation_deg": int(placement.rotation),
        "color_rgb": [int(c) for c in _color_for_id(placement.color_id)],
        "highlight": bool(highlight),
    }


def _choose_camera_angle(
    step_placements: list[Placement],
    all_placements: list[Placement],
) -> tuple[float, float]:
    """Choose azimuth/elevation so all new pieces are visible.

    Uses a simple heuristic: compute the centroid of the new pieces
    relative to the full model and pick the angle that faces toward them.
    """
    if not step_placements:
        return (45.0, 30.0)

    # Centroid of new pieces
    cx = sum(p.x for p in step_placements) / len(step_placements)
    cy = sum(p.y for p in step_placements) / len(step_placements)

    # Centroid of all pieces
    if all_placements:
        ax = sum(p.x for p in all_placements) / len(all_placements)
        ay = sum(p.y for p in all_placements) / len(all_placements)
    else:
        ax, ay = cx, cy

    # Direction from model center to new pieces
    dx = cx - ax
    dy = cy - ay

    if abs(dx) < 0.01 and abs(dy) < 0.01:
        azimuth = 45.0
    else:
        azimuth = math.degrees(math.atan2(dy, dx)) + 180.0

    return (azimuth % 360.0, 30.0)


def render_step_image_blender(
    ordered_step: OrderedStep,
    all_steps: list[BuildStep],
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (800, 600),
    blender_path: str = "blender",
    zoom_factor: float = 1.0,
) -> Path:
    """Render a build step using Blender.

    Parameters
    ----------
    ordered_step : OrderedStep
        The step to render with its viz mode.
    all_steps : list[BuildStep]
        All build steps (for context rendering).
    placements : list[Placement]
        All placements in the model.
    catalog : Catalog
        Runtime catalog.
    output_path : Path
        Where to write the PNG.
    resolution : tuple[int, int]
        Image resolution (width, height).
    blender_path : str
        Path to Blender executable.
    zoom_factor : float
        Camera zoom multiplier. >1.0 zooms out, <1.0 zooms in.

    Returns
    -------
    Path
        Path to the rendered PNG file.
    """
    bricks_data: list[dict] = []

    # Current step's placements (always highlighted)
    step_placements = ordered_step.build_step.placements
    for p in step_placements:
        bricks_data.append(_build_brick_data(p, catalog, highlight=True))

    # Context placements (dimmed)
    MAX_CONTEXT_BRICKS = 150  # Cap context bricks for performance

    if ordered_step.viz_mode == VizMode.WITH_CONTEXT:
        for si in ordered_step.context_step_indices:
            for p in all_steps[si].placements:
                bricks_data.append(_build_brick_data(p, catalog, highlight=False))

    elif ordered_step.viz_mode == VizMode.FULL_HIGHLIGHT:
        # Collect all context placements
        context_placements: list[Placement] = []
        for si in ordered_step.context_step_indices:
            context_placements.extend(all_steps[si].placements)

        # If too many context bricks, filter to nearest ones spatially
        if len(context_placements) > MAX_CONTEXT_BRICKS:
            if step_placements:
                step_parts = [catalog.get_part(p.part_id) for p in step_placements]
                cx = sum(p.x + part.width / 2 for p, part in zip(step_placements, step_parts)) / len(step_placements)
                cy = sum(p.y + part.depth / 2 for p, part in zip(step_placements, step_parts)) / len(step_placements)
                cz = sum(p.z + part.height_plates / 6 for p, part in zip(step_placements, step_parts)) / len(step_placements)

                def distance_sq(p: Placement) -> float:
                    part = catalog.get_part(p.part_id)
                    px = p.x + part.width / 2
                    py = p.y + part.depth / 2
                    pz = p.z + part.height_plates / 6
                    return (px - cx)**2 + (py - cy)**2 + (pz - cz)**2

                context_placements.sort(key=distance_sq)
                context_placements = context_placements[:MAX_CONTEXT_BRICKS]
                logger.info("Capped context bricks to %d (nearest to step centroid)",
                            MAX_CONTEXT_BRICKS)

        for p in context_placements:
            bricks_data.append(_build_brick_data(p, catalog, highlight=False))

    # Use camera angle from OrderedStep (computed during ordering phase)
    azimuth = ordered_step.camera_azimuth
    elevation = 30.0

    config = {
        "bricks": bricks_data,
        "output_path": str(output_path),
        "resolution": list(resolution),
        "camera_azimuth": azimuth,
        "camera_elevation": elevation,
        "thumbnail": False,
        "enable_freestyle": True,
        "zoom_factor": zoom_factor,
    }

    # Write config to temp file and call Blender
    blender_script = Path(__file__).parent / "blender_script.py"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(config, tmp, indent=2)
        tmp_path = tmp.name

    try:
        # Dynamic timeout: 60s base + 0.3s per brick, capped at 600s
        brick_count = len(bricks_data)
        timeout = min(60 + int(brick_count * 0.3), 600)

        cmd = [
            blender_path,
            "--background",
            "--factory-startup",
            "--python", str(blender_script),
            "--",
            tmp_path,
        ]
        logger.info("Rendering step %d with Blender (%d bricks, zoom=%.1f, timeout=%ds): %s",
                     ordered_step.step_number, brick_count, zoom_factor, timeout, output_path)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if result.stdout:
            logger.debug("Blender stdout (step %d): %s", ordered_step.step_number, result.stdout[-1000:])
        if result.stderr:
            logger.debug("Blender stderr (step %d): %s", ordered_step.step_number, result.stderr[-1000:])

        if result.returncode != 0:
            logger.error("Blender render failed (step %d): %s",
                         ordered_step.step_number, result.stderr[-500:])
            raise RuntimeError(f"Blender render failed: {result.stderr[-200:]}")

        if not output_path.exists():
            logger.error("Blender completed but output file not created: %s", output_path)
            logger.error("Blender stdout: %s", result.stdout[-1000:] if result.stdout else "(empty)")
            logger.error("Blender stderr: %s", result.stderr[-1000:] if result.stderr else "(empty)")
            raise RuntimeError(f"Blender did not create output file: {output_path}")
    finally:
        os.unlink(tmp_path)

    return output_path


def render_part_thumbnail_blender(
    part: PartDef,
    color_id: int,
    output_path: Path,
    resolution: tuple[int, int] = (120, 90),
    blender_path: str = "blender",
) -> Path:
    """Render a single part as a small thumbnail image."""
    config = {
        "bricks": [{
            "x": 0, "y": 0, "z": 0,
            "width": part.width,
            "depth": part.depth,
            "height_plates": part.height_plates,
            "rotation_deg": 0,
            "color_rgb": list(_color_for_id(color_id)),
            "highlight": True,
        }],
        "output_path": str(output_path),
        "resolution": list(resolution),
        "camera_azimuth": 45,
        "camera_elevation": 30,
        "thumbnail": True,
        "enable_freestyle": False,
    }

    blender_script = Path(__file__).parent / "blender_script.py"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(config, tmp, indent=2)
        tmp_path = tmp.name

    try:
        cmd = [
            blender_path,
            "--background",
            "--python", str(blender_script),
            "--",
            tmp_path,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            logger.warning("Part thumbnail render failed: %s", result.stderr[-200:])
            _create_fallback_thumbnail(part, color_id, output_path, resolution)
    finally:
        os.unlink(tmp_path)

    return output_path


# ---------------------------------------------------------------------------
# Matplotlib fallback renderer
# ---------------------------------------------------------------------------

def _create_fallback_thumbnail(
    part: PartDef,
    color_id: int,
    output_path: Path,
    resolution: tuple[int, int] = (120, 90),
) -> Path:
    """Create a simple colored rectangle thumbnail as fallback."""
    rgb = _color_for_id(color_id)
    img = Image.new("RGBA", resolution, (255, 255, 255, 0))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)

    w, h_img = resolution
    margin = 8
    brick_w = part.width
    brick_d = part.depth
    brick_h = part.height_plates
    max_dim = max(brick_w, brick_d, brick_h / 3.0)
    scale = min((w - 2 * margin) / max_dim, (h_img - 2 * margin) / max_dim) * 0.7

    bw = brick_w * scale
    bd = brick_d * scale * 0.5
    bh = brick_h / 3.0 * scale * 0.8

    cx, cy = w / 2, h_img / 2

    r, g, b = rgb
    draw.rectangle(
        [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
        fill=(r, g, b, 255),
        outline=(max(0, r - 40), max(0, g - 40), max(0, b - 40), 255),
        width=2,
    )

    stud_r = scale * 0.15
    for sx in range(part.width):
        for sy in range(part.depth):
            stud_cx = cx - bw / 2 + (sx + 0.5) * (bw / part.width)
            stud_cy = cy - bh / 2 + stud_r * 1.5
            draw.ellipse(
                [stud_cx - stud_r, stud_cy - stud_r,
                 stud_cx + stud_r, stud_cy + stud_r],
                fill=(min(255, r + 20), min(255, g + 20), min(255, b + 20), 255),
                outline=(max(0, r - 20), max(0, g - 20), max(0, b - 20), 255),
            )

    img.save(str(output_path), "PNG")
    return output_path


def render_step_image_fallback(
    ordered_step: OrderedStep,
    all_steps: list[BuildStep],
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (800, 600),
) -> Path:
    """Render a build step using matplotlib as fallback (no Blender)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import art3d

    fig = plt.figure(figsize=(resolution[0] / 100, resolution[1] / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    def _draw_placement(p: Placement, alpha: float = 1.0) -> None:
        part = catalog.get_part(p.part_id)
        ew, ed = _get_rotated_dims(part, p.rotation)
        hp = part.height_plates
        rgb = _color_for_id(p.color_id)
        color = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, alpha)
        ax.bar3d(
            p.x, p.y, p.z,
            ew, ed, hp,
            color=color,
            edgecolor=(0.2, 0.2, 0.2, alpha * 0.5),
            linewidth=0.5,
        )

    if ordered_step.viz_mode in (VizMode.WITH_CONTEXT, VizMode.FULL_HIGHLIGHT):
        for si in ordered_step.context_step_indices:
            for p in all_steps[si].placements:
                _draw_placement(p, alpha=0.25)

    for p in ordered_step.build_step.placements:
        _draw_placement(p, alpha=1.0)

    ax.view_init(elev=30, azim=45)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Step {ordered_step.step_number}", fontsize=14, fontweight="bold")

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(False)

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=100, bbox_inches="tight",
                transparent=True, pad_inches=0.1)
    plt.close(fig)

    return output_path


# ---------------------------------------------------------------------------
# Locator graphic rendering
# ---------------------------------------------------------------------------

def compute_locator_azimuth(
    step: BuildStep,
    all_placements: list[Placement],
    catalog: Catalog,
) -> float:
    """Compute camera azimuth that faces the step region on the model exterior.

    Parameters
    ----------
    step : BuildStep
        The current build step.
    all_placements : list[Placement]
        All placements in the model.
    catalog : Catalog
        Runtime catalog.

    Returns
    -------
    float
        Camera azimuth in degrees (0-360).
    """
    if not step.placements or not all_placements:
        return 45.0

    step_cx = sum(p.x for p in step.placements) / len(step.placements)
    step_cy = sum(p.y for p in step.placements) / len(step.placements)

    model_cx = sum(p.x for p in all_placements) / len(all_placements)
    model_cy = sum(p.y for p in all_placements) / len(all_placements)

    dx = step_cx - model_cx
    dy = step_cy - model_cy

    if abs(dx) < 0.01 and abs(dy) < 0.01:
        return 45.0

    azimuth = math.degrees(math.atan2(dy, dx))
    return azimuth % 360.0


def render_locator_image(
    step: BuildStep,
    all_placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (400, 400),
    blender_path: Optional[str] = None,
    camera_azimuth: Optional[float] = None,
) -> Path:
    """Render a locator graphic showing where a step occurs on the full model.

    Parameters
    ----------
    step : BuildStep
        The current build step.
    all_placements : list[Placement]
        All placements in the model.
    catalog : Catalog
        Runtime catalog.
    output_path : Path
        Where to write the locator PNG.
    resolution : tuple[int, int]
        Image resolution.
    blender_path : str or None
        Path to Blender executable.
    camera_azimuth : float or None
        Camera azimuth. If None, auto-computed to face the step region.

    Returns
    -------
    Path
        Path to the rendered locator graphic.
    """
    if camera_azimuth is None:
        camera_azimuth = compute_locator_azimuth(step, all_placements, catalog)

    render_full_model(
        all_placements,
        catalog,
        output_path,
        resolution=resolution,
        blender_path=blender_path,
        camera_azimuth=camera_azimuth,
        camera_elevation=35.0,
    )

    if not step.placements or not output_path.exists():
        return output_path

    _overlay_locator_circle(step, all_placements, catalog, output_path,
                            camera_azimuth, resolution)

    return output_path


def _overlay_locator_circle(
    step: BuildStep,
    all_placements: list[Placement],
    catalog: Catalog,
    image_path: Path,
    azimuth: float,
    resolution: tuple[int, int],
) -> None:
    """Draw a highlight circle on the locator image at the step projected location.

    The projection math here replicates the Blender camera setup exactly:
    - Coordinates are converted to mm (STUD_PITCH=8.0, PLATE_HEIGHT=3.2)
    - The bounding box, center, and ortho_scale match blender_script.py
    - Camera right/up vectors are derived from the azimuth/elevation using
      Blender's ``to_track_quat("-Z", "Y")`` convention
    """
    try:
        from PIL import Image as PILImage, ImageDraw

        if not step.placements or not all_placements:
            return

        # ----- Compute full model bounding box in mm (matching Blender) -----
        all_min_x = all_min_y = all_min_z = 1e9
        all_max_x = all_max_y = all_max_z = -1e9
        for p in all_placements:
            part = catalog.get_part(p.part_id)
            ew, ed = _get_rotated_dims(part, p.rotation)
            h = part.height_plates
            bx = p.x * _STUD_PITCH
            by = p.y * _STUD_PITCH
            bz = p.z * _PLATE_HEIGHT
            all_min_x = min(all_min_x, bx)
            all_min_y = min(all_min_y, by)
            all_min_z = min(all_min_z, bz)
            all_max_x = max(all_max_x, bx + ew * _STUD_PITCH)
            all_max_y = max(all_max_y, by + ed * _STUD_PITCH)
            all_max_z = max(all_max_z, bz + h * _PLATE_HEIGHT + _STUD_HEIGHT)

        # Model center in mm (same as Blender computes for all-highlighted bricks)
        model_cx = (all_min_x + all_max_x) / 2.0
        model_cy = (all_min_y + all_max_y) / 2.0
        model_cz = (all_min_z + all_max_z) / 2.0

        # Camera distance and ortho_scale (matching blender_script.py)
        dx = all_max_x - all_min_x
        dy = all_max_y - all_min_y
        dz = all_max_z - all_min_z
        bbox_diagonal = math.sqrt(dx * dx + dy * dy + dz * dz)
        extent = bbox_diagonal * 1.5
        distance = max(extent * 1.0, 50.0)  # zoom_factor=1.0 for locator
        ortho_scale = distance

        # ----- Compute step centroid in mm -----
        step_cx = step_cy = step_cz = 0.0
        for p in step.placements:
            part = catalog.get_part(p.part_id)
            ew, ed = _get_rotated_dims(part, p.rotation)
            h = part.height_plates
            step_cx += p.x * _STUD_PITCH + ew * _STUD_PITCH / 2.0
            step_cy += p.y * _STUD_PITCH + ed * _STUD_PITCH / 2.0
            step_cz += p.z * _PLATE_HEIGHT + h * _PLATE_HEIGHT / 2.0
        n = len(step.placements)
        step_cx /= n
        step_cy /= n
        step_cz /= n

        # ----- Project step centroid to screen space -----
        # Camera right/up vectors derived from Blender's coordinate system.
        # Camera is at target + dist*(cos(el)*cos(az), cos(el)*sin(az), sin(el))
        # and looks toward the target with -Z forward, Y up.
        #
        # right = (-sin(az), cos(az), 0)
        # up    = (-cos(az)*sin(el), -sin(az)*sin(el), cos(el))
        az = math.radians(azimuth)
        el = math.radians(35.0)

        sin_az = math.sin(az)
        cos_az = math.cos(az)
        sin_el = math.sin(el)
        cos_el = math.cos(el)

        # Point relative to model center
        px = step_cx - model_cx
        py = step_cy - model_cy
        pz = step_cz - model_cz

        screen_x = -px * sin_az + py * cos_az
        screen_y = -px * cos_az * sin_el - py * sin_az * sin_el + pz * cos_el

        # ----- Map to pixel coordinates -----
        img_w, img_h = resolution
        pixels_per_unit = img_w / ortho_scale

        img_x = int(img_w / 2.0 + screen_x * pixels_per_unit)
        img_y = int(img_h / 2.0 - screen_y * pixels_per_unit)

        # Clamp to image bounds with margin
        margin = 25
        img_x = max(margin, min(img_w - margin, img_x))
        img_y = max(margin, min(img_h - margin, img_y))

        # ----- Compute circle radius from step bounding box -----
        s_min_x = s_min_y = s_min_z = 1e9
        s_max_x = s_max_y = s_max_z = -1e9
        for p in step.placements:
            part = catalog.get_part(p.part_id)
            ew, ed = _get_rotated_dims(part, p.rotation)
            h = part.height_plates
            bx = p.x * _STUD_PITCH
            by = p.y * _STUD_PITCH
            bz = p.z * _PLATE_HEIGHT
            s_min_x = min(s_min_x, bx)
            s_min_y = min(s_min_y, by)
            s_min_z = min(s_min_z, bz)
            s_max_x = max(s_max_x, bx + ew * _STUD_PITCH)
            s_max_y = max(s_max_y, by + ed * _STUD_PITCH)
            s_max_z = max(s_max_z, bz + h * _PLATE_HEIGHT + _STUD_HEIGHT)

        # Project all 8 corners of the step bounding box to find screen extent
        corners = [
            (s_min_x, s_min_y, s_min_z), (s_max_x, s_min_y, s_min_z),
            (s_min_x, s_max_y, s_min_z), (s_max_x, s_max_y, s_min_z),
            (s_min_x, s_min_y, s_max_z), (s_max_x, s_min_y, s_max_z),
            (s_min_x, s_max_y, s_max_z), (s_max_x, s_max_y, s_max_z),
        ]
        proj_xs: list[float] = []
        proj_ys: list[float] = []
        for cx, cy, cz in corners:
            cpx = cx - model_cx
            cpy = cy - model_cy
            cpz = cz - model_cz
            proj_xs.append(-cpx * sin_az + cpy * cos_az)
            proj_ys.append(-cpx * cos_az * sin_el - cpy * sin_az * sin_el + cpz * cos_el)

        proj_extent = max(max(proj_xs) - min(proj_xs),
                          max(proj_ys) - min(proj_ys))
        circle_radius = max(25, int(proj_extent * pixels_per_unit * 0.6))
        circle_radius = min(circle_radius, min(img_w, img_h) // 3)

        # ----- Draw the highlight circle and crosshair -----
        img = PILImage.open(image_path)
        draw = ImageDraw.Draw(img)

        # Red circle
        draw.ellipse(
            [img_x - circle_radius, img_y - circle_radius,
             img_x + circle_radius, img_y + circle_radius],
            outline=(255, 0, 0), width=4,
        )
        # Crosshair
        ch = 12
        draw.line([img_x - ch, img_y, img_x + ch, img_y],
                  fill=(255, 0, 0), width=2)
        draw.line([img_x, img_y - ch, img_x, img_y + ch],
                  fill=(255, 0, 0), width=2)

        img.save(image_path)
        logger.debug("Locator circle at pixel (%d, %d), radius %d, azimuth %.0f",
                      img_x, img_y, circle_radius, azimuth)
    except Exception as e:
        logger.debug("Failed to add locator circle: %s", e)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_step_image(
    ordered_step: OrderedStep,
    all_steps: list[BuildStep],
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (800, 600),
    blender_path: Optional[str] = None,
    zoom_factor: float = 1.0,
) -> Path:
    """Render a build step to PNG, using Blender if available.

    Parameters
    ----------
    ordered_step : OrderedStep
        Step to render.
    all_steps : list[BuildStep]
        All build steps for context.
    placements : list[Placement]
        All model placements.
    catalog : Catalog
        Runtime catalog.
    output_path : Path
        Output PNG path.
    resolution : tuple[int, int]
        Image resolution (width, height).
    blender_path : str or None
        Explicit path to Blender. If None, auto-detect.
    zoom_factor : float
        Camera zoom multiplier. >1.0 zooms out, <1.0 zooms in.

    Returns
    -------
    Path
        Path to rendered PNG.
    """
    if blender_path is None:
        blender_path = find_blender()

    if blender_path:
        try:
            return render_step_image_blender(
                ordered_step, all_steps, placements, catalog,
                output_path, resolution, blender_path,
                zoom_factor=zoom_factor,
            )
        except Exception as e:
            logger.warning("Blender render failed, falling back to matplotlib: %s", e)

    return render_step_image_fallback(
        ordered_step, all_steps, placements, catalog,
        output_path, resolution,
    )


def render_part_thumbnail(
    part: PartDef,
    color_id: int,
    output_path: Path,
    resolution: tuple[int, int] = (120, 90),
    blender_path: Optional[str] = None,
) -> Path:
    """Render a single part thumbnail, using Blender if available."""
    if blender_path is None:
        blender_path = find_blender()

    if blender_path:
        try:
            return render_part_thumbnail_blender(
                part, color_id, output_path, resolution, blender_path,
            )
        except Exception:
            pass

    return _create_fallback_thumbnail(part, color_id, output_path, resolution)


def render_full_model(
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (1200, 900),
    blender_path: Optional[str] = None,
    camera_azimuth: float = 45.0,
    camera_elevation: float = 30.0,
) -> Path:
    """Render the complete assembled model for the cover page.

    Parameters
    ----------
    placements : list[Placement]
        All placements in the model.
    catalog : Catalog
        Runtime catalog.
    output_path : Path
        Where to write the PNG.
    resolution : tuple[int, int]
        Image resolution (width, height).
    blender_path : str or None
        Path to Blender executable.
    camera_azimuth : float
        Camera azimuth angle in degrees (0-360).
    camera_elevation : float
        Camera elevation angle in degrees.

    Returns
    -------
    Path
        Path to the rendered PNG file.
    """
    if blender_path is None:
        blender_path = find_blender()

    bricks_data = []
    for p in placements:
        bricks_data.append(_build_brick_data(p, catalog, highlight=True))

    config = {
        "bricks": bricks_data,
        "output_path": str(output_path),
        "resolution": list(resolution),
        "camera_azimuth": camera_azimuth,
        "camera_elevation": camera_elevation,
        "thumbnail": False,
        "enable_freestyle": False,
    }

    if blender_path:
        blender_script = Path(__file__).parent / "blender_script.py"
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(config, tmp, indent=2)
            tmp_path = tmp.name

        try:
            cmd = [
                blender_path,
                "--background",
                "--python", str(blender_script),
                "--",
                tmp_path,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=180,
            )
            if result.returncode != 0:
                logger.warning("Full model render failed, using fallback: %s",
                               result.stderr[-200:])
                return _render_full_model_fallback(
                    placements, catalog, output_path, resolution)
        finally:
            os.unlink(tmp_path)
        return output_path
    else:
        return _render_full_model_fallback(
            placements, catalog, output_path, resolution)


def _render_full_model_fallback(
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    resolution: tuple[int, int] = (1200, 900),
) -> Path:
    """Render full model using matplotlib as fallback."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(resolution[0] / 100, resolution[1] / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    for p in placements:
        part = catalog.get_part(p.part_id)
        ew, ed = _get_rotated_dims(part, p.rotation)
        hp = part.height_plates
        rgb = _color_for_id(p.color_id)
        color = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
        ax.bar3d(p.x, p.y, p.z, ew, ed, hp,
                 color=color, edgecolor=(0.2, 0.2, 0.2, 0.3), linewidth=0.3)

    ax.view_init(elev=30, azim=45)
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.set_axis_off()

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=100, bbox_inches="tight",
                transparent=True, pad_inches=0.05)
    plt.close(fig)
    return output_path

