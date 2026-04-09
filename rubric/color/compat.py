"""Compatibility wrapper for color sampling with legacy API support.

Provides backward-compatible interface for existing code while using
the new TDD-compliant implementation internally.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement
from rubric.color.sample import sample_colors_from_texture as _sample_new

logger = logging.getLogger(__name__)


def sample_colors_from_texture_legacy(
    placements: list[Placement],
    mesh: MeshData,
    catalog_parts: dict[str, int],
    stud_pitch: float,
    plate_height: float,
) -> list[tuple[int, int, int]]:
    """Legacy API wrapper for sample_colors_from_texture.
    
    This function provides backward compatibility for existing code
    that uses the old API signature. It creates the required GridTransform
    and occupancy grid internally.
    
    Parameters
    ----------
    placements : list[Placement]
        The placed parts.
    mesh : MeshData
        The loaded mesh with UV and texture data.
    catalog_parts : dict[str, int]
        Mapping of part_id -> height_plates.
    stud_pitch : float
        Stud pitch in mm.
    plate_height : float
        Plate height in mm.
    
    Returns
    -------
    list of (R, G, B) tuples
        One color per placement.
    """
    # Create GridTransform (assuming origin at 0,0,0 as per legacy behavior)
    grid_transform = GridTransform(
        origin_mm=np.array([0.0, 0.0, 0.0]),
        step_mm=np.array([stud_pitch, stud_pitch, plate_height])
    )
    
    # Build occupancy grid from placements
    if not placements:
        return []
    
    # Determine grid dimensions from placements
    max_x = max(p.x for p in placements) + 1
    max_y = max(p.y for p in placements) + 1
    max_z = max(p.z + catalog_parts.get(p.part_id, 1) for p in placements) + 1
    
    occ_grid = np.zeros((max_x, max_y, max_z), dtype=bool)
    
    # Fill occupancy grid
    for p in placements:
        height = catalog_parts.get(p.part_id, 1)
        for z_offset in range(height):
            occ_grid[p.x, p.y, p.z + z_offset] = True
    
    # Call new API with top_only mode for backward compatibility
    colors, stats = _sample_new(
        placements=placements,
        mesh=mesh,
        occ_grid=occ_grid,
        grid_transform=grid_transform,
        catalog_parts=catalog_parts,
        sample_mode="top_only",  # Legacy behavior
        debug=False,
    )
    
    return colors
