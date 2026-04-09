"""Unified voxelizer interface and automatic backend selection.

Provides a single entry point for voxelization that automatically chooses
between SDF-based (for watertight meshes) and floodfill-based (for
non-watertight meshes) backends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import trimesh

from rubric.io.mesh_load import MeshData
from rubric.grid.sdf_voxelizer import voxelize as voxelize_sdf, VoxelResult as SdfVoxelResult
from rubric.grid.floodfill_voxelizer import voxelize_floodfill, FloodfillVoxelResult

logger = logging.getLogger(__name__)


class VoxelizerBackend(Enum):
    """Available voxelization backends."""
    AUTO = "auto"  # Automatic selection based on mesh properties
    SDF = "sdf"  # SDF-based using trimesh.contains() - fast but requires watertight
    FLOODFILL = "floodfill"  # Flood-fill based - robust for non-watertight meshes


@dataclass
class UnifiedVoxelResult:
    """Unified result from any voxelizer backend."""

    occupancy: np.ndarray  # bool (nx, ny, nz)
    grid_dims: tuple[int, int, int]  # (nx, ny, nz)
    stud_pitch_mm: float
    plate_height_mm: float
    n_occupied: int
    occupancy_pct: float
    backend_used: str  # Which backend was used
    stats: dict  # Backend-specific statistics

    # Optional debug data
    sdf: np.ndarray | None = None  # SDF backend only
    surface: np.ndarray | None = None  # Floodfill backend only
    outside: np.ndarray | None = None  # Floodfill backend only


def _check_mesh_watertight(mesh: MeshData) -> tuple[bool, dict]:
    """Check if a mesh is watertight and suitable for SDF voxelization.

    Returns
    -------
    (is_watertight, diagnostics)
    """
    # Build trimesh for analysis
    mesh_tri = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=False,  # Don't modify mesh
    )

    is_watertight = mesh_tri.is_watertight
    is_winding_consistent = mesh_tri.is_winding_consistent

    diagnostics = {
        "is_watertight": is_watertight,
        "is_winding_consistent": is_winding_consistent,
        "n_vertices": len(mesh.vertices),
        "n_faces": len(mesh.faces),
    }

    # Check for multiple bodies (disconnected components)
    try:
        split = mesh_tri.split(only_watertight=False)
        n_bodies = len(split)
        diagnostics["n_bodies"] = n_bodies

        if n_bodies > 1:
            logger.info("Mesh has %d disconnected bodies", n_bodies)
    except Exception as e:
        logger.debug("Could not analyze mesh bodies: %s", e)
        diagnostics["n_bodies"] = -1

    return is_watertight, diagnostics


def select_backend(
    mesh: MeshData,
    backend: VoxelizerBackend | str,
) -> VoxelizerBackend:
    """Select the appropriate voxelizer backend.

    Parameters
    ----------
    mesh : MeshData
        The mesh to voxelize
    backend : VoxelizerBackend or str
        Requested backend (AUTO, SDF, FLOODFILL)

    Returns
    -------
    VoxelizerBackend
        The backend to use
    """
    if isinstance(backend, str):
        backend = VoxelizerBackend(backend.lower())

    if backend == VoxelizerBackend.AUTO:
        # Check mesh properties
        is_watertight, diagnostics = _check_mesh_watertight(mesh)

        if is_watertight:
            logger.info("Mesh is watertight - using SDF backend (fast)")
            return VoxelizerBackend.SDF
        else:
            logger.info(
                "Mesh is not watertight (watertight=%s, winding=%s) - using floodfill backend (robust)",
                diagnostics.get("is_watertight", "?"),
                diagnostics.get("is_winding_consistent", "?"),
            )
            return VoxelizerBackend.FLOODFILL
    else:
        return backend


def voxelize(
    mesh: MeshData,
    stud_pitch_mm: float,
    plate_height_mm: float,
    grid_dims: tuple[int, int, int] | None = None,
    backend: VoxelizerBackend | str = VoxelizerBackend.AUTO,
    # SDF backend options
    keep_sdf: bool = False,
    # Floodfill backend options
    seal_iters: int = 1,
    seal_connectivity: int = 6,
    flood_connectivity: int = 6,
    keep_largest: bool = True,
    keep_debug: bool = False,
) -> UnifiedVoxelResult:
    """Voxelize a mesh using the appropriate backend.

    Automatically selects between SDF (fast, watertight only) and
    floodfill (robust, works on any mesh) backends.

    Parameters
    ----------
    mesh : MeshData
        Loaded and scaled mesh
    stud_pitch_mm : float
        XY grid spacing in mm (typically 8.0)
    plate_height_mm : float
        Z grid spacing in mm (typically 3.2)
    grid_dims : (nx, ny, nz), optional
        Explicit grid dimensions. If None, derived from mesh bounds.
    backend : VoxelizerBackend or str
        Backend to use: 'auto' (default), 'sdf', or 'floodfill'
    keep_sdf : bool
        (SDF backend) Keep raw SDF values for debugging
    seal_iters : int
        (Floodfill backend) Number of morphological closing iterations
    seal_connectivity : int
        (Floodfill backend) Connectivity for sealing: 6 or 26
    flood_connectivity : int
        (Floodfill backend) Connectivity for flood fill: 6 or 26
    keep_largest : bool
        (Floodfill backend) Keep only largest connected component
    keep_debug : bool
        (Floodfill backend) Keep surface and outside grids for debugging

    Returns
    -------
    UnifiedVoxelResult
        Unified voxelization result with occupancy grid and metadata
    """
    # Select backend
    backend_enum = select_backend(mesh, backend)

    if backend_enum == VoxelizerBackend.SDF:
        # Use SDF backend
        logger.info("Using SDF voxelizer (trimesh.contains)")
        result = voxelize_sdf(
            mesh=mesh,
            stud_pitch_mm=stud_pitch_mm,
            plate_height_mm=plate_height_mm,
            grid_dims=grid_dims,
            keep_sdf=keep_sdf,
        )

        return UnifiedVoxelResult(
            occupancy=result.occupancy,
            grid_dims=result.grid_dims,
            stud_pitch_mm=result.stud_pitch_mm,
            plate_height_mm=result.plate_height_mm,
            n_occupied=result.n_occupied,
            occupancy_pct=result.occupancy_pct,
            backend_used="sdf",
            stats={
                "backend": "sdf",
            },
            sdf=result.sdf,
        )

    elif backend_enum == VoxelizerBackend.FLOODFILL:
        # Use floodfill backend
        logger.info("Using floodfill voxelizer (robust for non-watertight)")
        result = voxelize_floodfill(
            mesh=mesh,
            stud_pitch_mm=stud_pitch_mm,
            plate_height_mm=plate_height_mm,
            grid_dims=grid_dims,
            seal_iters=seal_iters,
            seal_connectivity=seal_connectivity,
            flood_connectivity=flood_connectivity,
            keep_largest=keep_largest,
            keep_debug=keep_debug,
        )

        return UnifiedVoxelResult(
            occupancy=result.occupancy,
            grid_dims=result.grid_dims,
            stud_pitch_mm=result.stud_pitch_mm,
            plate_height_mm=result.plate_height_mm,
            n_occupied=result.n_occupied,
            occupancy_pct=result.occupancy_pct,
            backend_used="floodfill",
            stats={
                "backend": "floodfill",
                **result.stats,
            },
            surface=result.surface,
            outside=result.outside,
        )

    else:
        raise ValueError(f"Unknown backend: {backend_enum}")

