"""Robust flood-fill based voxelizer for non-watertight meshes.

This voxelizer does NOT rely on trimesh.contains() which fails for
non-watertight, multi-shell, self-intersecting, or thin-sheet meshes.

Instead, it:
1. Voxelizes the mesh surface (triangle-AABB overlap)
2. Optionally seals cracks with morphological closing
3. Flood fills empty space from grid boundaries
4. Defines solid as everything NOT reachable from outside
5. Keeps largest connected component

This produces deterministic, coherent solid occupancy even when the mesh
has gaps, seams, or multiple shells.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    ndimage = None
    HAS_SCIPY = False

from rubric.io.mesh_load import MeshData

logger = logging.getLogger(__name__)


@dataclass
class FloodfillVoxelResult:
    """Output of the floodfill voxelizer."""

    occupancy: np.ndarray  # bool (nx, ny, nz) - final solid occupancy
    surface: np.ndarray | None  # bool (nx, ny, nz) - surface voxels (debug)
    outside: np.ndarray | None  # bool (nx, ny, nz) - outside air (debug)
    grid_dims: tuple[int, int, int]  # (nx, ny, nz)
    stud_pitch_mm: float
    plate_height_mm: float
    n_occupied: int
    occupancy_pct: float
    stats: dict  # Additional debug statistics


# ============================================================================
# Triangle-AABB Overlap Test (Separating Axis Theorem)
# ============================================================================

def _tri_box_overlap(box_center: np.ndarray, box_half: np.ndarray, tri_verts: np.ndarray) -> bool:
    """Test if a triangle overlaps an axis-aligned bounding box.

    Uses the Separating Axis Theorem (SAT) with 13 axes:
    - 3 box face normals (X, Y, Z axes)
    - 1 triangle normal
    - 9 cross products (3 box axes × 3 triangle edges)

    Based on Tomas Akenine-Möller's algorithm.

    Parameters
    ----------
    box_center : np.ndarray
        (3,) center of the AABB in world space
    box_half : np.ndarray
        (3,) half-extents of the AABB
    tri_verts : np.ndarray
        (3, 3) triangle vertices in world space

    Returns
    -------
    bool
        True if triangle intersects AABB
    """
    # Translate triangle so box is centered at origin
    v0 = tri_verts[0] - box_center
    v1 = tri_verts[1] - box_center
    v2 = tri_verts[2] - box_center

    # Triangle edges
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2

    # ---- Test 1: AABB face normals (X, Y, Z) ----
    # Project triangle onto each axis and check overlap with box extent
    for i in range(3):
        p0, p1, p2 = v0[i], v1[i], v2[i]
        tri_min = min(p0, p1, p2)
        tri_max = max(p0, p1, p2)
        if tri_min > box_half[i] or tri_max < -box_half[i]:
            return False

    # ---- Test 2: Triangle normal ----
    tri_normal = np.cross(e0, e1)
    d = np.dot(tri_normal, v0)
    # Project box onto triangle normal
    r = (box_half[0] * abs(tri_normal[0]) +
         box_half[1] * abs(tri_normal[1]) +
         box_half[2] * abs(tri_normal[2]))
    if abs(d) > r:
        return False

    # ---- Test 3: Cross products (9 axes) ----
    # Cross product of each box axis with each triangle edge
    edges = [e0, e1, e2]
    vertices = [v0, v1, v2]

    # Helper to test one axis
    def test_axis(axis: np.ndarray) -> bool:
        # Project triangle vertices onto axis
        p0 = np.dot(vertices[0], axis)
        p1 = np.dot(vertices[1], axis)
        p2 = np.dot(vertices[2], axis)
        tri_min = min(p0, p1, p2)
        tri_max = max(p0, p1, p2)

        # Project box onto axis
        r = (box_half[0] * abs(axis[0]) +
             box_half[1] * abs(axis[1]) +
             box_half[2] * abs(axis[2]))

        return not (tri_min > r or tri_max < -r)

    # Test all 9 cross product axes
    for edge in edges:
        # X axis × edge
        axis = np.array([0.0, -edge[2], edge[1]])
        if np.dot(axis, axis) > 1e-10:  # Skip if axis is degenerate
            if not test_axis(axis):
                return False

        # Y axis × edge
        axis = np.array([edge[2], 0.0, -edge[0]])
        if np.dot(axis, axis) > 1e-10:
            if not test_axis(axis):
                return False

        # Z axis × edge
        axis = np.array([-edge[1], edge[0], 0.0])
        if np.dot(axis, axis) > 1e-10:
            if not test_axis(axis):
                return False

    # All tests passed - triangle overlaps box
    return True


# ============================================================================
# Surface Voxelization
# ============================================================================

def _voxelize_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    nx: int, ny: int, nz: int,
    origin: np.ndarray,
    voxel_size: np.ndarray,
) -> np.ndarray:
    """Voxelize mesh surface via triangle-AABB overlap tests.

    Parameters
    ----------
    vertices : np.ndarray
        (Nv, 3) mesh vertices in world space (mm)
    faces : np.ndarray
        (Nf, 3) triangle face indices
    nx, ny, nz : int
        Grid dimensions
    origin : np.ndarray
        (3,) world-space origin of grid (min corner of voxel [0,0,0])
    voxel_size : np.ndarray
        (3,) voxel dimensions (vx, vy, vz) in mm

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool - True where surface intersects voxel
    """
    surface = np.zeros((nx, ny, nz), dtype=bool)
    half_voxel = 0.5 * voxel_size

    n_faces = len(faces)
    if n_faces == 0:
        logger.warning("No faces to voxelize")
        return surface

    logger.info("Voxelizing %d triangles into %dx%dx%d grid...", n_faces, nx, ny, nz)

    # Process each triangle
    for face_idx, (a, b, c) in enumerate(faces):
        tri = np.vstack([vertices[a], vertices[b], vertices[c]])  # (3, 3)

        # Triangle AABB in world space
        tri_min = tri.min(axis=0)
        tri_max = tri.max(axis=0)

        # Convert to voxel index range
        i0 = int(np.floor((tri_min[0] - origin[0]) / voxel_size[0]))
        j0 = int(np.floor((tri_min[1] - origin[1]) / voxel_size[1]))
        k0 = int(np.floor((tri_min[2] - origin[2]) / voxel_size[2]))
        i1 = int(np.floor((tri_max[0] - origin[0]) / voxel_size[0]))
        j1 = int(np.floor((tri_max[1] - origin[1]) / voxel_size[1]))
        k1 = int(np.floor((tri_max[2] - origin[2]) / voxel_size[2]))

        # Clamp to grid bounds
        i0 = max(0, min(i0, nx - 1))
        j0 = max(0, min(j0, ny - 1))
        k0 = max(0, min(k0, nz - 1))
        i1 = max(0, min(i1, nx - 1))
        j1 = max(0, min(j1, ny - 1))
        k1 = max(0, min(k1, nz - 1))

        # Test each candidate voxel
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                for k in range(k0, k1 + 1):
                    # Voxel center in world space
                    center = origin + voxel_size * (np.array([i, j, k], dtype=np.float64) + 0.5)

                    if _tri_box_overlap(center, half_voxel, tri):
                        surface[i, j, k] = True

        # Progress logging
        if (face_idx + 1) % 5000 == 0 or face_idx == n_faces - 1:
            pct = 100.0 * (face_idx + 1) / n_faces
            logger.debug("  Surface voxelization: %.1f%% (%d / %d)", pct, face_idx + 1, n_faces)

    n_surface = int(surface.sum())
    logger.info("Surface voxelization complete: %d voxels marked", n_surface)

    return surface


# ============================================================================
# Crack Sealing (Morphological Closing)
# ============================================================================

def _seal_surface(
    surface: np.ndarray,
    connectivity: int = 6,
    iterations: int = 1,
) -> np.ndarray:
    """Seal small cracks in surface via morphological closing.

    Closing = dilation followed by erosion. This bridges gaps smaller
    than the structuring element size.

    CRITICAL: This function NEVER removes existing surface voxels. It only
    adds barrier voxels to seal cracks. The original surface is preserved
    via union with the closing result.

    Parameters
    ----------
    surface : np.ndarray
        (nx, ny, nz) bool - surface voxels
    connectivity : int
        6 (face neighbors only) or 26 (face + edge + corner)
    iterations : int
        Number of closing iterations (default 1)

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool - sealed surface
    """
    if iterations <= 0:
        return surface

    if not HAS_SCIPY:
        logger.warning("scipy not available; skipping crack sealing")
        return surface

    # Build structuring element
    if connectivity == 6:
        # 3x3x3 with only axis neighbors + center
        se = np.zeros((3, 3, 3), dtype=bool)
        se[1, 1, 1] = True
        se[0, 1, 1] = se[2, 1, 1] = True
        se[1, 0, 1] = se[1, 2, 1] = True
        se[1, 1, 0] = se[1, 1, 2] = True
    else:
        # 26-connect: full 3x3x3
        se = np.ones((3, 3, 3), dtype=bool)

    logger.info("Sealing surface: %d iterations, %d-connectivity", iterations, connectivity)

    # Preserve original surface (critical for Fix B)
    surface_original = surface.copy()

    # Add padding to avoid boundary erosion issues
    pad = max(1, iterations)
    surface_padded = np.pad(surface_original, pad_width=pad, mode='constant', constant_values=False)

    # Binary closing = dilate then erode
    closed = ndimage.binary_dilation(surface_padded, structure=se, iterations=iterations)
    closed = ndimage.binary_erosion(closed, structure=se, iterations=iterations)

    # Crop back to original size
    closed = closed[pad:-pad, pad:-pad, pad:-pad]

    # CRITICAL FIX B: Union closed surface with original surface
    # This prevents boundary/top-face culling while still sealing cracks
    sealed = np.logical_or(closed, surface_original)

    n_before = int(surface_original.sum())
    n_after = int(sealed.sum())
    n_added = n_after - n_before

    # Debug validation for top surface preservation
    if surface_original.shape[2] > 0:
        top_before = int(surface_original[:, :, -1].sum())
        top_after = int(sealed[:, :, -1].sum())
        logger.debug("Top surface voxels: %d -> %d", top_before, top_after)

    logger.info("Sealing complete: %d -> %d surface voxels (+%d added)", n_before, n_after, n_added)

    return sealed


# ============================================================================
# Outside Flood Fill
# ============================================================================

def _flood_fill_outside(surface: np.ndarray, connectivity: int = 6) -> np.ndarray:
    """Flood fill empty space from grid boundaries to mark outside air.

    Parameters
    ----------
    surface : np.ndarray
        (nx, ny, nz) bool - surface voxels act as barriers
    connectivity : int
        6 (face neighbors) or 26 (all neighbors)

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool - True where voxel is reachable from outside
    """
    nx, ny, nz = surface.shape
    outside = np.zeros_like(surface, dtype=bool)

    # Neighbor offsets
    if connectivity == 6:
        nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    else:
        nbrs = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]

    logger.info("Flood filling outside air (%d-connectivity)...", connectivity)

    q = deque()

    def try_push(i: int, j: int, k: int) -> None:
        """Add voxel to queue if it's empty and not yet visited."""
        if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz:
            if not surface[i, j, k] and not outside[i, j, k]:
                outside[i, j, k] = True
                q.append((i, j, k))

    # Initialize queue with all boundary voxels that are empty
    # X boundaries
    for j in range(ny):
        for k in range(nz):
            try_push(0, j, k)
            try_push(nx - 1, j, k)

    # Y boundaries
    for i in range(nx):
        for k in range(nz):
            try_push(i, 0, k)
            try_push(i, ny - 1, k)

    # Z boundaries
    for i in range(nx):
        for j in range(ny):
            try_push(i, j, 0)
            try_push(i, j, nz - 1)

    # BFS flood fill
    n_visited = 0
    while q:
        i, j, k = q.popleft()
        n_visited += 1

        for di, dj, dk in nbrs:
            ni, nj, nk = i + di, j + dj, k + dk
            if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                if not surface[ni, nj, nk] and not outside[ni, nj, nk]:
                    outside[ni, nj, nk] = True
                    q.append((ni, nj, nk))

        # Progress logging
        if n_visited % 50000 == 0:
            logger.debug("  Flood fill: %d voxels visited", n_visited)

    n_outside = int(outside.sum())
    logger.info("Flood fill complete: %d outside voxels", n_outside)

    return outside


# ============================================================================
# Solid Extraction
# ============================================================================

def _solid_from_outside(surface: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Compute solid occupancy as everything NOT outside.

    Parameters
    ----------
    surface : np.ndarray
        (nx, ny, nz) bool - surface voxels
    outside : np.ndarray
        (nx, ny, nz) bool - outside air voxels

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool - solid occupancy
    """
    solid = ~outside
    # Ensure surface is included in solid
    solid |= surface
    return solid


# ============================================================================
# Largest Component Filtering
# ============================================================================

def _keep_largest_component(solid: np.ndarray, connectivity: int = 6) -> tuple[np.ndarray, dict]:
    """Keep only the largest connected component.

    Parameters
    ----------
    solid : np.ndarray
        (nx, ny, nz) bool - solid occupancy
    connectivity : int
        6 or 26

    Returns
    -------
    (filtered, stats)
        filtered : (nx, ny, nz) bool - largest component only
        stats : dict with component info
    """
    nx, ny, nz = solid.shape

    if connectivity == 6:
        nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    else:
        nbrs = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]

    logger.info("Finding connected components (%d-connectivity)...", connectivity)

    visited = np.zeros_like(solid, dtype=bool)
    components = []

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] and not visited[i, j, k]:
                    # BFS to find component
                    q = deque([(i, j, k)])
                    visited[i, j, k] = True
                    cells = [(i, j, k)]

                    while q:
                        ci, cj, ck = q.popleft()
                        for di, dj, dk in nbrs:
                            ni, nj, nk = ci + di, cj + dj, ck + dk
                            if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                                if solid[ni, nj, nk] and not visited[ni, nj, nk]:
                                    visited[ni, nj, nk] = True
                                    q.append((ni, nj, nk))
                                    cells.append((ni, nj, nk))

                    components.append(cells)

    if not components:
        logger.warning("No components found in solid grid")
        return np.zeros_like(solid), {
            "n_components": 0,
            "largest_size": 0,
            "largest_ratio": 0.0,
        }

    # Find largest
    largest = max(components, key=len)
    n_components = len(components)
    largest_size = len(largest)
    total_solid = sum(len(c) for c in components)
    largest_ratio = largest_size / total_solid if total_solid > 0 else 0.0

    logger.info(
        "Found %d components; largest has %d voxels (%.1f%% of solid)",
        n_components, largest_size, 100.0 * largest_ratio,
    )

    # Build output grid with only largest component
    out = np.zeros_like(solid, dtype=bool)
    for i, j, k in largest:
        out[i, j, k] = True

    stats = {
        "n_components": n_components,
        "largest_size": largest_size,
        "largest_ratio": largest_ratio,
    }

    return out, stats


# ============================================================================
# Main Voxelization Pipeline
# ============================================================================

def voxelize_floodfill(
    mesh: MeshData,
    stud_pitch_mm: float,
    plate_height_mm: float,
    grid_dims: tuple[int, int, int] | None = None,
    seal_iters: int = 1,
    seal_connectivity: int = 6,
    flood_connectivity: int = 6,
    keep_largest: bool = True,
    keep_debug: bool = False,
) -> FloodfillVoxelResult:
    """Voxelize a mesh using robust flood-fill method.

    Does NOT use trimesh.contains() - works on non-watertight meshes.

    Parameters
    ----------
    mesh : MeshData
        Loaded and scaled mesh (vertices in mm, origin at min corner)
    stud_pitch_mm : float
        XY grid spacing in mm (typically 8.0)
    plate_height_mm : float
        Z grid spacing in mm (typically 3.2)
    grid_dims : (nx, ny, nz), optional
        Explicit grid dimensions. If None, derived from mesh bounds.
    seal_iters : int
        Number of morphological closing iterations to seal cracks (default 1)
    seal_connectivity : int
        Connectivity for sealing: 6 or 26 (default 6)
    flood_connectivity : int
        Connectivity for flood fill: 6 or 26 (default 6)
    keep_largest : bool
        If True, keep only largest connected component (default True)
    keep_debug : bool
        If True, keep surface and outside grids for debugging (default False)

    Returns
    -------
    FloodfillVoxelResult
        Boolean occupancy grid and metadata
    """
    # Determine grid dimensions
    if grid_dims is None:
        nx = max(1, int(np.ceil(mesh.bounds_max[0] / stud_pitch_mm)))
        ny = max(1, int(np.ceil(mesh.bounds_max[1] / stud_pitch_mm)))
        nz = max(1, int(np.ceil(mesh.bounds_max[2] / plate_height_mm)))
    else:
        nx, ny, nz = grid_dims

    total_voxels = nx * ny * nz
    logger.info(
        "Floodfill voxelization: grid %d x %d x %d = %d voxels",
        nx, ny, nz, total_voxels,
    )

    # Grid origin (min corner of voxel [0,0,0])
    origin = mesh.bounds_min
    voxel_size = np.array([stud_pitch_mm, stud_pitch_mm, plate_height_mm], dtype=np.float64)

    # Step 1: Surface voxelization
    surface = _voxelize_surface(
        mesh.vertices, mesh.faces,
        nx, ny, nz,
        origin, voxel_size,
    )

    # Step 2: Seal cracks
    surface_sealed = _seal_surface(surface, connectivity=seal_connectivity, iterations=seal_iters)

    # Step 3: Flood fill outside
    outside = _flood_fill_outside(surface_sealed, connectivity=flood_connectivity)

    # Step 4: Solid = ~outside
    solid = _solid_from_outside(surface_sealed, outside)

    # Step 5: Keep largest component (optional)
    component_stats = {}
    if keep_largest:
        solid, component_stats = _keep_largest_component(solid, connectivity=6)

    # Compute final stats
    n_occupied = int(solid.sum())
    occ_pct = 100.0 * n_occupied / total_voxels if total_voxels > 0 else 0.0

    stats = {
        "surface_voxels": int(surface_sealed.sum()),
        "outside_voxels": int(outside.sum()),
        "solid_voxels": n_occupied,
        "solid_fill_ratio": n_occupied / total_voxels if total_voxels > 0 else 0.0,
        **component_stats,
    }

    logger.info(
        "Floodfill voxelization complete: %d / %d occupied (%.1f%%)",
        n_occupied, total_voxels, occ_pct,
    )

    return FloodfillVoxelResult(
        occupancy=solid,
        surface=surface_sealed if keep_debug else None,
        outside=outside if keep_debug else None,
        grid_dims=(nx, ny, nz),
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        n_occupied=n_occupied,
        occupancy_pct=occ_pct,
        stats=stats,
    )

