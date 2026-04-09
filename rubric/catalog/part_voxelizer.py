"""Part voxelizer - converts LDraw geometry to voxel occupancy masks.

**Phase 2 (TDD Task 2.3)**: Voxelizes LDraw parts at solver resolution
with support for all 4 rotations (0°, 90°, 180°, 270°).

Algorithm:
1. Parse LDraw .dat file
2. Extract all triangles and quads
3. For each rotation (0°, 90°, 180°, 270°):
   a. Apply rotation matrix
   b. Rasterize geometry to voxel grid
   c. Store occupancy mask
4. Return dict: rotation_deg → bool[W, D, H]
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import trimesh

from rubric.catalog.ldraw_parser import (
    parse_ldraw_file,
    LDrawPart,
    ldraw_to_rubric_coords,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Voxelization
# ---------------------------------------------------------------------------

def ldraw_part_to_mesh(ldraw_part: LDrawPart) -> trimesh.Trimesh:
    """Convert LDraw part geometry to a trimesh.Trimesh.

    Parameters
    ----------
    ldraw_part : LDrawPart
        Parsed LDraw part

    Returns
    -------
    trimesh.Trimesh
        Mesh representation of the part
    """
    vertices = []
    faces = []
    vertex_offset = 0
    
    # Add triangles
    for tri in ldraw_part.triangles:
        vertices.extend(tri.vertices)
        faces.append([vertex_offset, vertex_offset + 1, vertex_offset + 2])
        vertex_offset += 3
    
    # Add quads (split into two triangles)
    for quad in ldraw_part.quads:
        vertices.extend(quad.vertices)
        # Split quad into two triangles
        faces.append([vertex_offset, vertex_offset + 1, vertex_offset + 2])
        faces.append([vertex_offset, vertex_offset + 2, vertex_offset + 3])
        vertex_offset += 4
    
    if not vertices:
        # Empty mesh - create a tiny cube as placeholder
        logger.warning(f"Part {ldraw_part.filename} has no geometry, using placeholder")
        vertices = [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ]
        faces = [
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # front
            [2, 3, 7], [2, 7, 6],  # back
            [0, 3, 7], [0, 7, 4],  # left
            [1, 2, 6], [1, 6, 5],  # right
        ]
    
    vertices = np.array(vertices)
    faces = np.array(faces)
    
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh


def voxelize_mesh_to_grid(
    mesh: trimesh.Trimesh,
    grid_size: tuple[int, int, int],
    resolution: float = 1.0,
) -> np.ndarray:
    """Voxelize a mesh to a boolean occupancy grid.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh to voxelize
    grid_size : tuple[int, int, int]
        Target grid size (W, D, H) in voxels
    resolution : float
        Voxel resolution (voxels per stud)

    Returns
    -------
    np.ndarray
        Boolean occupancy grid [W, D, H]
    """
    # Get mesh bounds
    bounds_min = mesh.bounds[0]
    bounds_max = mesh.bounds[1]
    
    # Compute voxel pitch (in LDraw units)
    # 1 stud = 20 LDU, so 1 voxel = 20/resolution LDU
    voxel_pitch = 20.0 / resolution
    
    # Create voxel grid
    occupancy = np.zeros(grid_size, dtype=bool)
    
    # Sample each voxel center
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            for k in range(grid_size[2]):
                # Voxel center in LDraw coordinates
                x = bounds_min[0] + (i + 0.5) * voxel_pitch
                y = bounds_min[1] + (j + 0.5) * voxel_pitch
                z = bounds_min[2] + (k + 0.5) * voxel_pitch
                
                point = np.array([x, y, z])
                
                # Check if point is inside mesh
                # Use ray casting or contains check
                if mesh.contains([point])[0]:
                    occupancy[i, j, k] = True
    
    return occupancy


def voxelize_ldraw_part(
    ldraw_part: LDrawPart,
    size_studs: tuple[int, int],
    height_plates: int,
    resolution: float = 1.0,
    rotations: tuple[int, ...] = (0, 90, 180, 270),
) -> dict[int, np.ndarray]:
    """Voxelize an LDraw part at all requested rotations.

    Parameters
    ----------
    ldraw_part : LDrawPart
        Parsed LDraw part
    size_studs : tuple[int, int]
        Part footprint (width, depth) in studs
    height_plates : int
        Part height in plates
    resolution : float
        Voxels per stud (1.0 = 1 voxel per stud)
    rotations : tuple[int, ...]
        Rotation angles in degrees (0, 90, 180, 270)

    Returns
    -------
    dict[int, np.ndarray]
        Mapping from rotation angle to occupancy mask [W, D, H]
    """
    logger.debug(f"Voxelizing part {ldraw_part.filename} at resolution {resolution}")
    
    # Convert LDraw part to mesh
    mesh = ldraw_part_to_mesh(ldraw_part)
    
    # Compute grid size in voxels
    w_voxels = int(size_studs[0] * resolution)
    d_voxels = int(size_studs[1] * resolution)
    h_voxels = int(height_plates * resolution)
    
    occupancy_masks = {}
    
    for rotation_deg in rotations:
        # Apply rotation around Z-axis (in Rubric coordinates)
        # In LDraw coordinates, this is rotation around -Y axis
        rotation_rad = np.radians(rotation_deg)
        
        # Rotation matrix around Y-axis (LDraw coordinates)
        # Y is down in LDraw, so we rotate around -Y
        cos_r = np.cos(rotation_rad)
        sin_r = np.sin(rotation_rad)
        rotation_matrix = np.array([
            [cos_r, 0, sin_r],
            [0, 1, 0],
            [-sin_r, 0, cos_r]
        ])
        
        # Apply rotation to mesh
        rotated_mesh = mesh.copy()
        rotated_mesh.apply_transform(np.eye(4))  # Identity transform first
        rotated_mesh.vertices = rotated_mesh.vertices @ rotation_matrix.T
        
        # Adjust grid size for 90° and 270° rotations (swap W and D)
        if rotation_deg in (90, 270):
            grid_size = (d_voxels, w_voxels, h_voxels)
        else:
            grid_size = (w_voxels, d_voxels, h_voxels)
        
        # Voxelize
        occupancy = voxelize_mesh_to_grid(rotated_mesh, grid_size, resolution)
        occupancy_masks[rotation_deg] = occupancy
        
        logger.debug(f"  Rotation {rotation_deg}°: {occupancy.sum()} occupied voxels")
    
    return occupancy_masks


def voxelize_ldraw_file(
    filepath: Path,
    size_studs: tuple[int, int],
    height_plates: int,
    resolution: float = 1.0,
    rotations: tuple[int, ...] = (0, 90, 180, 270),
) -> dict[int, np.ndarray]:
    """Voxelize an LDraw .dat file at all requested rotations.

    Convenience function that combines parsing and voxelization.

    Parameters
    ----------
    filepath : Path
        Path to LDraw .dat file
    size_studs : tuple[int, int]
        Part footprint (width, depth) in studs
    height_plates : int
        Part height in plates
    resolution : float
        Voxels per stud
    rotations : tuple[int, ...]
        Rotation angles in degrees

    Returns
    -------
    dict[int, np.ndarray]
        Mapping from rotation angle to occupancy mask
    """
    ldraw_part = parse_ldraw_file(filepath)
    return voxelize_ldraw_part(ldraw_part, size_studs, height_plates, resolution, rotations)


# ---------------------------------------------------------------------------
# Simplified Voxelization (for parts without LDraw files)
# ---------------------------------------------------------------------------

def create_simple_brick_occupancy(
    size_studs: tuple[int, int],
    height_plates: int,
    resolution: float = 1.0,
) -> np.ndarray:
    """Create a simple solid brick occupancy mask.

    Used as fallback when LDraw file is not available.

    Parameters
    ----------
    size_studs : tuple[int, int]
        Part footprint (width, depth) in studs
    height_plates : int
        Part height in plates
    resolution : float
        Voxels per stud

    Returns
    -------
    np.ndarray
        Boolean occupancy grid [W, D, H]
    """
    w = int(size_studs[0] * resolution)
    d = int(size_studs[1] * resolution)
    h = int(height_plates * resolution)
    
    # Solid brick
    occupancy = np.ones((w, d, h), dtype=bool)
    
    return occupancy


def create_simple_plate_occupancy(
    size_studs: tuple[int, int],
    height_plates: int = 1,
    resolution: float = 1.0,
) -> np.ndarray:
    """Create a simple solid plate occupancy mask.

    Parameters
    ----------
    size_studs : tuple[int, int]
        Part footprint (width, depth) in studs
    height_plates : int
        Part height in plates (usually 1)
    resolution : float
        Voxels per stud

    Returns
    -------
    np.ndarray
        Boolean occupancy grid [W, D, H]
    """
    return create_simple_brick_occupancy(size_studs, height_plates, resolution)


def create_simple_slope_occupancy(
    size_studs: tuple[int, int],
    height_plates: int,
    slope_direction: str = "front",
    resolution: float = 1.0,
) -> np.ndarray:
    """Create a simple slope occupancy mask.

    Parameters
    ----------
    size_studs : tuple[int, int]
        Part footprint (width, depth) in studs
    height_plates : int
        Part height in plates
    slope_direction : str
        Which edge is the low end: "front", "back", "left", "right"
    resolution : float
        Voxels per stud

    Returns
    -------
    np.ndarray
        Boolean occupancy grid [W, D, H]
    """
    w = int(size_studs[0] * resolution)
    d = int(size_studs[1] * resolution)
    h = int(height_plates * resolution)
    
    occupancy = np.zeros((w, d, h), dtype=bool)
    
    # Fill with a simple slope
    if slope_direction == "front":
        # Slope from front (y=0) to back (y=d-1)
        for y in range(d):
            z_max = int(h * (y + 1) / d)
            occupancy[:, y, :z_max] = True
    elif slope_direction == "back":
        # Slope from back to front
        for y in range(d):
            z_max = int(h * (d - y) / d)
            occupancy[:, y, :z_max] = True
    elif slope_direction == "left":
        # Slope from left (x=0) to right (x=w-1)
        for x in range(w):
            z_max = int(h * (x + 1) / w)
            occupancy[x, :, :z_max] = True
    elif slope_direction == "right":
        # Slope from right to left
        for x in range(w):
            z_max = int(h * (w - x) / w)
            occupancy[x, :, :z_max] = True
    
    return occupancy

