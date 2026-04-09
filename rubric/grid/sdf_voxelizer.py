"""SDF-based voxelizer: robust, deterministic, chunked.

Converts a triangle mesh into a boolean occupancy grid by evaluating
a signed distance field at voxel centers. Voxel centers are placed at:

    cx = (x + 0.5) * stud_pitch_mm
    cy = (y + 0.5) * stud_pitch_mm
    cz = (z + 0.5) * plate_height_mm

A voxel is "inside" when sdf(center) < 0.

Note: trimesh's ``contains()`` with the embree backend is unreliable for
large point batches. We work around this by processing containment queries
in small chunks (<=64 points) which gives deterministic, correct results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import trimesh

from rubric.io.mesh_load import MeshData

logger = logging.getLogger(__name__)

# Maximum number of query points per SDF distance batch (memory control)
_DIST_CHUNK_SIZE = 500_000

# Maximum batch size for trimesh.contains() — small to work around embree bug
_CONTAINS_BATCH_SIZE = 64


@dataclass
class VoxelResult:
    """Output of the voxelizer."""

    occupancy: np.ndarray  # bool (nx, ny, nz)
    sdf: np.ndarray | None  # float32 (nx, ny, nz), optional
    grid_dims: tuple[int, int, int]  # (nx, ny, nz)
    stud_pitch_mm: float
    plate_height_mm: float
    n_occupied: int
    occupancy_pct: float


def _build_query_points(
    nx: int,
    ny: int,
    nz: int,
    stud_pitch: float,
    plate_height: float,
) -> np.ndarray:
    """Build an (N, 3) array of voxel-center coordinates in mesh space."""
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * stud_pitch
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * stud_pitch
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * plate_height

    # meshgrid with indexing='ij' so shape is (nx, ny, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    return points


def _batched_contains(
    mesh_tri: trimesh.Trimesh,
    points: np.ndarray,
) -> np.ndarray:
    """Robust containment check that works around embree batch-size bugs.

    Processes points in small batches to ensure deterministic, correct results.

    Returns an (N,) boolean array (True = inside).
    """
    n = len(points)
    inside = np.zeros(n, dtype=bool)

    for start in range(0, n, _CONTAINS_BATCH_SIZE):
        end = min(start + _CONTAINS_BATCH_SIZE, n)
        inside[start:end] = mesh_tri.contains(points[start:end])

    return inside


def _chunked_sdf(
    mesh_tri: trimesh.Trimesh,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate signed distance in chunks to control memory.

    Uses trimesh's proximity for unsigned distance and batched containment
    for inside/outside sign determination.

    Returns an (N,) float64 array of signed distances (negative = inside).
    """
    n = len(points)
    sdf_vals = np.empty(n, dtype=np.float64)

    for start in range(0, n, _DIST_CHUNK_SIZE):
        end = min(start + _DIST_CHUNK_SIZE, n)
        chunk = points[start:end]

        # Compute closest point distances (unsigned)
        _closest_points, distances, _face_ids = mesh_tri.nearest.on_surface(chunk)

        # Determine sign via robust batched containment check
        inside = _batched_contains(mesh_tri, chunk)

        signed = distances.copy()
        signed[inside] *= -1.0
        sdf_vals[start:end] = signed

        if n > _DIST_CHUNK_SIZE:
            pct = min(100.0, 100.0 * end / n)
            logger.debug("SDF evaluation: %.0f%% (%d / %d)", pct, end, n)

    return sdf_vals


def voxelize(
    mesh: MeshData,
    stud_pitch_mm: float,
    plate_height_mm: float,
    grid_dims: tuple[int, int, int] | None = None,
    keep_sdf: bool = False,
) -> VoxelResult:
    """Voxelize a mesh using SDF evaluation at voxel centers.

    Parameters
    ----------
    mesh : MeshData
        The loaded and scaled mesh (vertices in mm, origin at min corner,
        Z=0 is ground plane).
    stud_pitch_mm : float
        XY grid spacing in mm (typically 8.0).
    plate_height_mm : float
        Z grid spacing in mm (typically 3.2).
    grid_dims : (nx, ny, nz), optional
        Explicit grid dimensions. If None, derived from mesh bounds.
    keep_sdf : bool
        If True, store the raw SDF values in the result.

    Returns
    -------
    VoxelResult
        Boolean occupancy grid and metadata.
    """
    # Determine grid dimensions from mesh bounds if not given
    if grid_dims is None:
        nx = max(1, int(np.ceil(mesh.bounds_max[0] / stud_pitch_mm)))
        ny = max(1, int(np.ceil(mesh.bounds_max[1] / stud_pitch_mm)))
        nz = max(1, int(np.ceil(mesh.bounds_max[2] / plate_height_mm)))
    else:
        nx, ny, nz = grid_dims

    total_voxels = nx * ny * nz
    logger.info(
        "Voxelizing: grid %d x %d x %d = %d voxels (pitch=%.1f mm, plate=%.1f mm)",
        nx, ny, nz, total_voxels, stud_pitch_mm, plate_height_mm,
    )

    # Build trimesh object for SDF queries.
    # process=True ensures normals are consistent and the mesh is ready
    # for containment queries (ray casting needs consistent winding).
    mesh_tri = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=True,
    )

    # Fix inverted normals if detected
    # This is critical for correct SDF signs (inside = negative, outside = positive)
    try:
        mesh_tri.fix_normals()
        logger.debug("Applied fix_normals() to ensure consistent winding")
    except Exception as e:
        logger.debug("fix_normals() failed (non-critical): %s", e)

    # Build query points
    points = _build_query_points(nx, ny, nz, stud_pitch_mm, plate_height_mm)
    logger.info("Query points: %d", len(points))

    # Evaluate SDF in chunks
    sdf_vals = _chunked_sdf(mesh_tri, points)

    # Reshape to grid
    sdf_grid = sdf_vals.reshape((nx, ny, nz))

    # Threshold: inside = sdf < 0
    occupancy = sdf_grid < 0.0

    n_occupied = int(occupancy.sum())
    occ_pct = 100.0 * n_occupied / total_voxels if total_voxels > 0 else 0.0

    # Detect inverted occupancy (likely caused by inverted mesh normals)
    # Lowered threshold from 50% to 30% to catch smaller models with inverted normals
    if occ_pct > 30.0:
        # Additional check: are boundary voxels mostly occupied?
        # If yes, this is likely inverted (solid block with hollow center)
        boundary_occupied = (
            occupancy[0, :, :].sum() + occupancy[-1, :, :].sum() +
            occupancy[:, 0, :].sum() + occupancy[:, -1, :].sum() +
            occupancy[:, :, 0].sum() + occupancy[:, :, -1].sum()
        )
        boundary_total = (
            2 * ny * nz + 2 * nx * nz + 2 * nx * ny
        )
        boundary_pct = 100.0 * boundary_occupied / boundary_total if boundary_total > 0 else 0.0

        # Invert if occupancy is high OR boundaries are mostly solid
        if occ_pct > 50.0 or boundary_pct > 70.0:
            logger.warning(
                "Occupancy is %.1f%% (threshold 30%%), boundary %.1f%% - mesh likely has inverted normals!",
                occ_pct, boundary_pct,
            )
            logger.warning(
                "This causes the entire space to be filled except for the model shape."
            )
            logger.warning("Automatically inverting occupancy to fix this issue...")

            # Invert occupancy
            occupancy = ~occupancy

            # Recalculate stats
            n_occupied = int(occupancy.sum())
            occ_pct = 100.0 * n_occupied / total_voxels if total_voxels > 0 else 0.0

            logger.info(
                "After inversion: %d / %d occupied (%.1f%%)",
                n_occupied, total_voxels, occ_pct,
            )

    logger.info(
        "Voxelization complete: %d / %d occupied (%.1f%%)",
        n_occupied, total_voxels, occ_pct,
    )

    return VoxelResult(
        occupancy=occupancy,
        sdf=sdf_grid.astype(np.float32) if keep_sdf else None,
        grid_dims=(nx, ny, nz),
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        n_occupied=n_occupied,
        occupancy_pct=occ_pct,
    )

