"""Orchestrator for build-instruction generation.

Ties together decomposition, ordering, rendering, and PDF layout
into a single ``generate_instructions()`` entry point.

Pipeline
--------
1. Decompose placements into connected sub-regions (8-25 parts).
2. Assign bottom-up build order and visualisation modes.
3. Pre-render locator base images (12 angles at 30-degree intervals).
4. Render each step as 3 images (locator, zoomed-out, zoomed-in).
5. Render part thumbnails for the parts-key strips.
6. Render full model for the cover page.
7. Assemble everything into a PDF booklet.
"""

from __future__ import annotations

import logging
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional

from rubric.catalog.catalog import Catalog, PartDef
from rubric.instructions.decompose import BuildStep, decompose, _get_rotated_dims
from rubric.instructions.layout import build_pdf, _part_display_name
from rubric.instructions.ordering import OrderedStep, assign_order_and_viz
from rubric.instructions.render import (
    _color_for_id,
    _overlay_locator_circle,
    compute_locator_azimuth,
    find_blender,
    render_full_model,
    render_locator_image,
    render_part_thumbnail,
    render_step_image,
)
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# Number of pre-rendered locator angles (every 30 degrees)
_LOCATOR_ANGLE_COUNT = 12
_LOCATOR_ANGLE_STEP = 360.0 / _LOCATOR_ANGLE_COUNT  # 30.0


def _crop_transparent_border(image_path: Path, padding_frac: float = 0.03) -> None:
    """Crop transparent/white borders from a rendered PNG in-place.

    Finds the bounding box of non-transparent pixels and crops to that
    region plus a small padding fraction.  This ensures rendered models
    fill their allocated space in the PDF instead of floating in whitespace.
    """
    from PIL import Image
    try:
        img = Image.open(image_path)
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        alpha = img.split()[3]
        bbox = alpha.getbbox()
        if bbox is None:
            return
        pad_x = int(img.width * padding_frac)
        pad_y = int(img.height * padding_frac)
        crop_box = (
            max(0, bbox[0] - pad_x),
            max(0, bbox[1] - pad_y),
            min(img.width, bbox[2] + pad_x),
            min(img.height, bbox[3] + pad_y),
        )
        cropped = img.crop(crop_box)
        cropped.save(str(image_path), "PNG")
    except Exception as e:
        logger.debug("Failed to crop whitespace from %s: %s", image_path, e)


def _closest_prerendered_angle(azimuth: float) -> float:
    """Snap an azimuth to the nearest pre-rendered angle (multiple of 30 deg)."""
    idx = round(azimuth / _LOCATOR_ANGLE_STEP) % _LOCATOR_ANGLE_COUNT
    return idx * _LOCATOR_ANGLE_STEP


def _prerender_locator_bases(
    placements: list[Placement],
    catalog: Catalog,
    locator_dir: Path,
    resolution: tuple[int, int] = (400, 400),
    blender_path: Optional[str] = None,
) -> dict[float, Path]:
    """Pre-render the full model at 12 angles for locator graphics.

    Returns a mapping from angle (degrees) to the rendered PNG path.
    """
    bases: dict[float, Path] = {}
    base_dir = locator_dir / "bases"
    base_dir.mkdir(exist_ok=True)

    for i in range(_LOCATOR_ANGLE_COUNT):
        angle = i * _LOCATOR_ANGLE_STEP
        out_path = base_dir / f"locator_base_{int(angle):03d}.png"
        render_full_model(
            placements, catalog, out_path,
            resolution=resolution,
            blender_path=blender_path,
            camera_azimuth=angle,
            camera_elevation=35.0,
        )
        bases[angle] = out_path
        logger.debug("Pre-rendered locator base at %d deg: %s", int(angle), out_path)

    return bases


def _build_parts_key(
    step: BuildStep,
    catalog: Catalog,
    thumbnail_dir: Path,
    blender_path: Optional[str],
) -> list[dict]:
    """Build the parts-key data for one step.

    Returns a list of dicts suitable for ``layout._draw_parts_key``.
    Each dict has: part_name, count, thumbnail_path, color_rgb.
    """
    counter: Counter[tuple[str, int]] = Counter()
    for p in step.placements:
        counter[(p.part_id, p.color_id)] += 1

    parts_key: list[dict] = []
    for (part_id, color_id), count in sorted(counter.items()):
        try:
            part = catalog.get_part(part_id)
        except KeyError:
            continue
        thumb_path = thumbnail_dir / f"part_{part_id}_{color_id}.png"
        if not thumb_path.exists():
            render_part_thumbnail(
                part, color_id, thumb_path,
                resolution=(120, 90),
                blender_path=blender_path,
            )
        rgb = _color_for_id(color_id)
        parts_key.append({
            "part_name": _part_display_name(part),
            "count": count,
            "thumbnail_path": str(thumb_path),
            "color_rgb": rgb,
        })
    return parts_key


def generate_instructions(
    placements: list[Placement],
    catalog: Catalog,
    output_path: str | Path,
    model_name: str = "LEGO Model",
    cover_image_path: Optional[str | Path] = None,
    blender_path: Optional[str] = None,
    step_render_resolution: tuple[int, int] = (800, 600),
    min_parts_per_step: int = 8,
    max_parts_per_step: int = 25,
    keep_temp: bool = False,
) -> Path:
    """Generate a complete build-instruction PDF booklet.

    Every step is rendered with 3 images (locator, zoomed-out, zoomed-in)
    and laid out in a uniform 3-panel format, 2 steps per page.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not placements:
        logger.warning("No placements to generate instructions for")
        raise ValueError("Cannot generate instructions for an empty model")

    # Auto-detect Blender
    if blender_path is None:
        blender_path = find_blender()
    if blender_path:
        logger.info("Using Blender at: %s", blender_path)
    else:
        logger.info("Blender not found -- using matplotlib fallback renderer")

    # Create temp directory for renders
    temp_dir = Path(tempfile.mkdtemp(prefix="rubric_instructions_"))
    step_dir = temp_dir / "steps"
    step_dir.mkdir()
    thumb_dir = temp_dir / "thumbnails"
    thumb_dir.mkdir()
    locator_dir = temp_dir / "locators"
    locator_dir.mkdir()

    try:
        # ------------------------------------------------------------------
        # 1. Decompose
        # ------------------------------------------------------------------
        logger.info("Step 1/7: Decomposing model into build steps...")
        build_steps = decompose(
            placements, catalog,
            min_parts=min_parts_per_step,
            max_parts=max_parts_per_step,
        )
        logger.info("  -> %d build steps", len(build_steps))

        # ------------------------------------------------------------------
        # 2. Order and assign visualisation modes
        # ------------------------------------------------------------------
        logger.info("Step 2/7: Assigning build order and viz modes...")
        ordered_steps = assign_order_and_viz(build_steps, placements, catalog)

        # ------------------------------------------------------------------
        # 3. Pre-render locator base images (12 angles at 30 deg intervals)
        # ------------------------------------------------------------------
        logger.info(
            "Step 3/7: Pre-rendering %d locator base images...",
            _LOCATOR_ANGLE_COUNT,
        )
        locator_bases = _prerender_locator_bases(
            placements, catalog, locator_dir,
            resolution=(400, 400),
            blender_path=blender_path,
        )
        logger.info("  -> %d locator bases rendered", len(locator_bases))

        # ------------------------------------------------------------------
        # 4. Render each step -- always 3 images per step
        #    (locator, zoomed-out, zoomed-in)
        # ------------------------------------------------------------------
        logger.info("Step 4/7: Rendering %d step images...", len(ordered_steps))

        all_step_data: list[dict] = []

        for os_ in ordered_steps:
            step_data: dict = {
                "step_number": os_.step_number,
                "is_dual_angle": True,
                "render_path": None,
                "locator_path": None,
                "render_path_zoomed_out": None,
                "parts_key": [],
            }

            # Ensure we have two camera angles (ordering always provides them)
            angles = os_.camera_angles
            if not angles or len(angles) < 2:
                angles = [os_.camera_azimuth, (os_.camera_azimuth + 120.0) % 360.0]

            # ---- 1) Locator graphic ----
            # Pick closest pre-rendered base and overlay highlight circle.
            loc_path = locator_dir / f"locator_{os_.step_number:04d}.png"
            try:
                ideal_az = compute_locator_azimuth(
                    os_.build_step, placements, catalog,
                )
                snapped_az = _closest_prerendered_angle(ideal_az)
                base_path = locator_bases.get(snapped_az)

                if base_path and base_path.exists():
                    shutil.copy2(str(base_path), str(loc_path))
                    _overlay_locator_circle(
                        os_.build_step, placements, catalog,
                        loc_path, snapped_az, (400, 400),
                    )
                    step_data["locator_path"] = loc_path
                else:
                    # Fallback: render locator from scratch
                    render_locator_image(
                        os_.build_step, placements, catalog,
                        loc_path,
                        resolution=(400, 400),
                        blender_path=blender_path,
                    )
                    step_data["locator_path"] = loc_path
            except Exception as e:
                logger.warning(
                    "Failed to create locator for step %d: %s",
                    os_.step_number, e,
                )

            # ---- 2) Zoomed-out render (second angle, wider view) ----
            zoomed_out_path = step_dir / f"step_{os_.step_number:04d}_zoomout.png"
            step_copy_out = OrderedStep(
                step_number=os_.step_number,
                build_step=os_.build_step,
                viz_mode=os_.viz_mode,
                context_step_indices=os_.context_step_indices,
                camera_azimuth=angles[1],
                camera_angles=[],
                use_dual_angles=False,
            )
            render_step_image(
                step_copy_out, build_steps, placements, catalog,
                zoomed_out_path,
                resolution=step_render_resolution,
                blender_path=blender_path,
                zoom_factor=1.6,
            )
            step_data["render_path_zoomed_out"] = zoomed_out_path

            # ---- 3) Zoomed-in render (first angle, close-up) ----
            zoomed_in_path = step_dir / f"step_{os_.step_number:04d}.png"
            step_copy_in = OrderedStep(
                step_number=os_.step_number,
                build_step=os_.build_step,
                viz_mode=os_.viz_mode,
                context_step_indices=os_.context_step_indices,
                camera_azimuth=angles[0],
                camera_angles=[],
                use_dual_angles=False,
            )
            render_step_image(
                step_copy_in, build_steps, placements, catalog,
                zoomed_in_path,
                resolution=step_render_resolution,
                blender_path=blender_path,
                zoom_factor=0.75,
            )
            step_data["render_path"] = zoomed_in_path

            all_step_data.append(step_data)

            if os_.step_number % 5 == 0 or os_.step_number == len(ordered_steps):
                logger.info(
                    "  -> Rendered %d / %d steps",
                    os_.step_number, len(ordered_steps),
                )

        # ------------------------------------------------------------------
        # 5. Render part thumbnails
        # ------------------------------------------------------------------
        logger.info("Step 5/7: Rendering part thumbnails...")
        for sd, os_ in zip(all_step_data, ordered_steps):
            sd["parts_key"] = _build_parts_key(
                os_.build_step, catalog, thumb_dir, blender_path,
            )

        # ------------------------------------------------------------------
        # 6. Render full model for cover (front and back views)
        # ------------------------------------------------------------------
        logger.info("Step 6/7: Rendering full model for cover page...")
        model_front = temp_dir / "cover_model_front.png"
        model_back = temp_dir / "cover_model_back.png"

        render_full_model(
            placements, catalog, model_front,
            resolution=(1200, 900),
            blender_path=blender_path,
            camera_azimuth=45.0,
            camera_elevation=30.0,
        )
        render_full_model(
            placements, catalog, model_back,
            resolution=(1200, 900),
            blender_path=blender_path,
            camera_azimuth=225.0,
            camera_elevation=30.0,
        )
        _crop_transparent_border(model_front)
        _crop_transparent_border(model_back)

        # ------------------------------------------------------------------
        # 7. Assemble PDF
        # ------------------------------------------------------------------
        logger.info("Step 7/7: Assembling PDF booklet...")

        cover_img = Path(cover_image_path) if cover_image_path else None

        # Convert logo.pdf to PNG if available (fpdf2 cannot embed PDF)
        project_root = Path(__file__).parent.parent.parent
        logo_path_pdf = project_root / "assets" / "logo.pdf"
        logo_path = None
        if logo_path_pdf.exists():
            logo_png = temp_dir / "logo.png"
            try:
                import subprocess as _sp
                _sp.run(
                    ["pdftoppm", "-png", "-r", "300", "-singlefile",
                     str(logo_path_pdf), str(logo_png.with_suffix(""))],
                    check=True, capture_output=True, timeout=15,
                )
                if logo_png.exists():
                    logo_path = logo_png
            except FileNotFoundError:
                logger.warning("pdftoppm not found; cannot convert logo.pdf")
            except Exception as e:
                logger.warning("Failed to convert logo.pdf: %s", e)

        pdf_path = build_pdf(
            step_data_list=all_step_data,
            model_render_path_front=model_front,
            model_render_path_back=model_back,
            placements=placements,
            catalog=catalog,
            output_path=output_path,
            model_name=model_name,
            cover_image_path=cover_img,
            thumbnail_dir=thumb_dir,
            logo_path=logo_path,
        )

        logger.info("Instructions generated: %s", pdf_path)
        return pdf_path

    finally:
        if not keep_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            logger.info("Temp renders kept at: %s", temp_dir)
