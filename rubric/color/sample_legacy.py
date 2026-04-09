"""Legacy wrapper for backward compatibility with old color sampling API."""

from __future__ import annotations

import logging
import numpy as np

from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement
from rubric.color.sample import sample_colors_from_texture as _sample_new

logger = logging.getLogger(__name__)


def sample_colors_from_texture(
    placements: list[Placement],
    mesh: MeshData,
    catalog_parts: dict[str, int],
    stud_pitch: float,
    plate_height: float,
) -> list[tuple[int, int, int]]:
    """Legacy API wrapper - maintains old signature for backward compatibility.
    
    Internally uses the new TDD-compliant implementation with GridTransform
    and occupancy grid.
    """
    if not placements:
        return []
    
    # Create GridTransform
    grid_transform = GridTransform(
        origin_mm=np.array([0.0, 0.0, 0.0]),
        step_mm=np.array([stud_pitch, stud_pitch, plate_height])
    )
    
    # Build occupancy grid from placements
    max_x = max(p.x for p in placements) + 1
    max_y = max(p.y for p in placements) + 1
    max_z = max(p.z + catalog_parts.get(p.part_id, 1) for p in placements) + 1
    
    occ_grid = np.zeros((max_x, max_y, max_z), dtype=bool)
    for p in placements:
        height = catalog_parts.get(p.part_id, 1)
        for z_offset in range(height):
            occ_grid[p.x, p.y, p.z + z_offset] = True
    
    # Call new API with top_only mode for backward compatibility
    colors, _ = _sample_new(
        placements=placements,
        mesh=mesh,
        occ_grid=occ_grid,
        grid_transform=grid_transform,
        catalog_parts=catalog_parts,
        sample_mode="top_only",
        debug=False,
    )
    
    return colors
