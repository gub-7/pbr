"""LDraw .ldr export with correct coordinate mapping.

LDraw coordinate system:
- LDraw X = x_studs * 20  (1 stud = 20 LDU)
- LDraw Y = -(z_plates + height_plates) * 8  (1 plate = 8 LDU, Y points down)
- LDraw Z = y_studs * 20

Parts are placed with their anchor at the *top* of the part in LDraw Y
(because LDraw Y is inverted / points downward).

LDraw line type 1 format:
  1 <color> <x> <y> <z> <a> <b> <c> <d> <e> <f> <g> <h> <i> <part>.dat

For rotation 0 (identity):
  a b c = 1 0 0
  d e f = 0 1 0
  g h i = 0 0 1
"""

from __future__ import annotations

import logging
from pathlib import Path

from rubric.catalog.catalog import Catalog
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# LDraw unit conversions
LDU_PER_STUD = 20
LDU_PER_PLATE = 8


def _get_rotation_matrix(rotation_deg: int) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Get LDraw rotation matrix for rotation around Y-axis (vertical).

    Parameters
    ----------
    rotation_deg : int
        Rotation in degrees (0, 90, 180, 270)

    Returns
    -------
    tuple[int, int, int, int, int, int, int, int, int]
        9-element rotation matrix (a, b, c, d, e, f, g, h, i)

    Notes
    -----
    LDraw Y-axis points DOWN (negative is up).
    Rotation is around Y-axis (vertical axis).

    Rotation matrices:
    - 0°:   [1, 0, 0; 0, 1, 0; 0, 0, 1]   (identity)
    - 90°:  [0, 0, 1; 0, 1, 0; -1, 0, 0]  (X→Z, Z→-X)
    - 180°: [-1, 0, 0; 0, 1, 0; 0, 0, -1] (X→-X, Z→-Z)
    - 270°: [0, 0, -1; 0, 1, 0; 1, 0, 0]  (X→-Z, Z→X)
    """
    if rotation_deg == 0:
        return (1, 0, 0, 0, 1, 0, 0, 0, 1)
    elif rotation_deg == 90:
        return (0, 0, 1, 0, 1, 0, -1, 0, 0)
    elif rotation_deg == 180:
        return (-1, 0, 0, 0, 1, 0, 0, 0, -1)
    elif rotation_deg == 270:
        return (0, 0, -1, 0, 1, 0, 1, 0, 0)
    else:
        logger.warning(f"Unsupported rotation {rotation_deg}°, using 0°")
        return (1, 0, 0, 0, 1, 0, 0, 0, 1)


def _placement_to_ldraw_line(
    p: Placement,
    catalog: Catalog,
) -> str:
    """Convert a single Placement to an LDraw type-1 line.

    Notes
    -----
    Key coordinate system differences:
    - Our grid: (x, y, z) = corner position (bottom-left-bottom)
    - LDraw: (X, Y, Z) = center position, Y points DOWN

    Coordinate mapping:
    - LDraw X = grid_x * 20 LDU
    - LDraw Y = -(grid_z + height) * 8 LDU  (Y points down, ref is top of part)
    - LDraw Z = grid_y * 20 LDU

    Rotation composition:
    - final_rotation = (placement_rotation + ldraw_rot0_rotation_deg) % 360
    - This accounts for LDraw parts whose natural orientation differs from catalog convention
    """
    part_def = catalog.get_part(p.part_id)
    ldraw_id = part_def.ldraw_id

    # Compose rotations: placement rotation + LDraw DAT orientation correction
    final_rotation = (p.rotation + part_def.ldraw_rot0_rotation_deg) % 360

    # Get original part dimensions (before rotation)
    w_orig, h_orig = part_def.size_studs

    # Calculate center offset based on PLACEMENT rotation (not final rotation)
    # The placement rotation determines the grid footprint
    # Rotation is around vertical axis (our Z / LDraw Y)
    if p.rotation == 0 or p.rotation == 180:
        # No dimension swap: center at (w/2, h/2)
        cx = w_orig / 2.0
        cz = h_orig / 2.0
    elif p.rotation == 90 or p.rotation == 270:
        # Dimension swap: center at (h/2, w/2)
        cx = h_orig / 2.0
        cz = w_orig / 2.0
    else:
        # Fallback
        cx = w_orig / 2.0
        cz = h_orig / 2.0

    # Convert to LDraw coordinates
    # LDraw X = (grid_x + center_x_offset) * 20
    lx = (p.x + cx) * LDU_PER_STUD

    # LDraw Y = -(z_plate + height_plates) * 8
    # Reference point is the TOP of the part (Y points down)
    ly = -(p.z + part_def.height_plates) * LDU_PER_PLATE

    # LDraw Z = (grid_y + center_z_offset) * 20
    lz = (p.y + cz) * LDU_PER_STUD

    # Get rotation matrix using FINAL rotation (placement + correction)
    a, b, c, d, e, f, g, h, i = _get_rotation_matrix(final_rotation)

    return f"1 {p.color_id} {lx} {ly} {lz} {a} {b} {c} {d} {e} {f} {g} {h} {i} {ldraw_id}.dat"


def export_ldr(
    placements: list[Placement],
    catalog: Catalog,
    output_path: str | Path,
    model_name: str = "Rubric Model",
    step_every_z: int | None = None,
) -> Path:
    """Export placements as an LDraw .ldr file.

    Parameters
    ----------
    placements : list[Placement]
        All placed parts with assigned colors.
    catalog : Catalog
        The runtime catalog for part metadata.
    output_path : str or Path
        Path to write the .ldr file.
    model_name : str
        Model title in the LDraw header.
    step_every_z : int, optional
        If set, insert a STEP command every N plate layers.

    Returns
    -------
    Path
        The path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort placements bottom-up (by z, then x, then y) for buildability
    sorted_placements = sorted(placements, key=lambda p: (p.z, p.x, p.y))

    lines: list[str] = []

    # LDraw header
    lines.append(f"0 {model_name}")
    lines.append("0 Name: model.ldr")
    lines.append("0 Author: Rubric v1")
    lines.append("0 !LDRAW_ORG Unofficial_Model")
    lines.append("")

    current_step_z = -1

    for p in sorted_placements:
        # Insert STEP markers at layer boundaries
        if step_every_z is not None and p.z != current_step_z:
            if current_step_z >= 0:
                lines.append("0 STEP")
            current_step_z = p.z

        lines.append(_placement_to_ldraw_line(p, catalog))

    # Final STEP
    if step_every_z is not None:
        lines.append("0 STEP")

    # Footer
    lines.append("0 NOFILE")
    lines.append("")

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")

    logger.info("LDraw exported: %s (%d lines, %d parts)", output_path, len(lines), len(placements))
    return output_path

