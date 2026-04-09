"""Geometric relief carving: boundary grooves on visible surfaces.

Converts strong palette boundaries into physical depth relief on the
LEGO model surface. This makes color transitions (like black separator
lines on a Rubik's cube) physically tangible rather than merely printed.

The algorithm:
1. For each visible surface face of the occupancy grid, determine its
   palette-space boundary status from the view rendering.
2. Mark boundary-band voxels on the surface.
3. Carve those voxels by reducing occupancy at the surface by
   ``depth_plates`` plates.
4. Optionally widen the carved band by ``width_studs`` (dilation).

Relief is applied only to the outermost surface layer to preserve
structural integrity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

try:
    from scipy import ndimage
except ImportError:
    ndimage = None  # type: ignore[assignment]

from rubric.analysis.features import (
    build_palette_index_image,
    compute_boundary_map,
)
from rubric.render.views import (
    ViewDirection,
    ViewImage,
    render_grid_view,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ReliefResult:
    """Result of applying relief carving to a grid."""

    carved_grid: np.ndarray      # (nx, ny, nz) bool — modified occupancy
    n_carved: int                # number of voxels removed
    relief_mask: np.ndarray      # (nx, ny, nz) bool — which voxels were carved
    boundary_bands: dict[ViewDirection, np.ndarray]  # per-view 2D boundary bands


# ---------------------------------------------------------------------------
# Surface detection
# ---------------------------------------------------------------------------

def find_surface_voxels(
    occupancy: np.ndarray,
    direction: ViewDirection,
) -> np.ndarray:
    """Find the outermost occupied voxels visible from a given direction.

    Returns a boolean grid of the same shape as occupancy, where True marks
    voxels that are the first occupied cell along each ray from the given
    view direction.

    Parameters
    ----------
    occupancy : np.ndarray
        (nx, ny, nz) bool.
    direction : ViewDirection
        View direction.

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool surface mask.
    """
    from rubric.render.views import _view_axes

    nx, ny, nz = occupancy.shape
    u_axis, v_axis, ray_axis, ray_positive = _view_axes(direction)

    dims = [nx, ny, nz]
    d = dims[ray_axis]

    surface = np.zeros_like(occupancy)

    # Iterate from front to back along ray axis
    if ray_positive:
        ray_range = range(d - 1, -1, -1)
    else:
        ray_range = range(0, d)

    # Track which (u, v) positions have been hit
    hit = np.zeros((dims[u_axis], dims[v_axis]), dtype=bool)

    for ri in ray_range:
        idx = [None, None, None]
        idx[ray_axis] = ri
        idx[u_axis] = slice(None)
        idx[v_axis] = slice(None)

        occ_slice = occupancy[tuple(idx)]

        # occ_slice shape depends on axis ordering
        if u_axis < v_axis:
            occ_2d = occ_slice  # (dim_u, dim_v)
        else:
            occ_2d = occ_slice.T  # transpose to (dim_u, dim_v)

        new_hits = occ_2d & ~hit

        if np.any(new_hits):
            # Mark these voxels as surface in the 3D grid
            if u_axis < v_axis:
                surface_slice = new_hits
            else:
                surface_slice = new_hits.T

            surface_idx = [None, None, None]
            surface_idx[ray_axis] = ri
            surface_idx[u_axis] = slice(None)
            surface_idx[v_axis] = slice(None)
            surface[tuple(surface_idx)] = surface_slice

            hit |= occ_2d

        if np.all(hit):
            break

    return surface


# ---------------------------------------------------------------------------
# Boundary band computation
# ---------------------------------------------------------------------------

def compute_boundary_band_2d(
    view_image: ViewImage,
    palette_rgb: np.ndarray,
    width_studs: int = 1,
) -> np.ndarray:
    """Compute the 2D boundary band for a view image.

    Parameters
    ----------
    view_image : ViewImage
        Rendered view with color and mask.
    palette_rgb : np.ndarray
        (N, 3) palette RGB values.
    width_studs : int
        Dilation radius for the boundary band.

    Returns
    -------
    np.ndarray
        (H, W) bool boundary band.
    """
    p_idx = build_palette_index_image(view_image.color, palette_rgb)
    boundary = compute_boundary_map(p_idx, view_image.mask)

    # Dilate boundary to form a band of the desired width
    if width_studs > 1 and ndimage is not None:
        struct = ndimage.generate_binary_structure(2, 1)
        boundary = ndimage.binary_dilation(
            boundary, structure=struct, iterations=width_studs - 1,
        )
        # Clip to mask
        boundary &= view_image.mask

    return boundary


# ---------------------------------------------------------------------------
# Relief application
# ---------------------------------------------------------------------------

def apply_relief(
    occupancy: np.ndarray,
    color_grid: np.ndarray | None,
    palette_rgb: np.ndarray,
    depth_plates: int = 1,
    width_studs: int = 1,
    views: list[ViewDirection] | None = None,
    default_color: tuple[int, int, int] = (163, 162, 164),
) -> ReliefResult:
    """Apply relief carving to an occupancy grid.

    For each specified view direction:
    1. Render the grid to get the view image.
    2. Compute palette-space boundary bands.
    3. Map boundary band pixels back to surface voxels.
    4. Carve those voxels by removing ``depth_plates`` layers from the surface.

    Parameters
    ----------
    occupancy : np.ndarray
        (nx, ny, nz) bool occupancy grid.
    color_grid : np.ndarray or None
        (nx, ny, nz, 3) uint8 per-voxel colors. Used for boundary detection.
    palette_rgb : np.ndarray
        (N, 3) palette RGB values.
    depth_plates : int
        Number of plate layers to carve at boundaries (default 1).
    width_studs : int
        Width of the carved band in studs (default 1).
    views : list[ViewDirection] or None
        Which views to process. Defaults to all 6.
    default_color : tuple
        Fallback color for rendering.

    Returns
    -------
    ReliefResult
    """
    from rubric.render.views import ALL_VIEWS

    if views is None:
        views = ALL_VIEWS

    carved = occupancy.copy()
    relief_mask = np.zeros_like(occupancy)
    boundary_bands: dict[ViewDirection, np.ndarray] = {}
    n_carved = 0

    for direction in views:
        # Render view
        view = render_grid_view(
            occupancy, color_grid, direction, default_color,
        )

        # Compute boundary band
        band = compute_boundary_band_2d(view, palette_rgb, width_studs)
        boundary_bands[direction] = band

        if not np.any(band):
            continue

        # Find surface voxels for this view
        surface = find_surface_voxels(occupancy, direction)

        # Map 2D boundary band back to 3D surface voxels
        carve_mask = _map_band_to_surface(
            band, surface, direction, occupancy.shape, depth_plates,
        )

        # Apply carving
        new_carves = carve_mask & carved & ~relief_mask
        n_new = int(new_carves.sum())
        n_carved += n_new
        carved[new_carves] = False
        relief_mask |= new_carves

    logger.info("Relief carving: removed %d voxels across %d views", n_carved, len(views))

    return ReliefResult(
        carved_grid=carved,
        n_carved=n_carved,
        relief_mask=relief_mask,
        boundary_bands=boundary_bands,
    )


def _map_band_to_surface(
    band_2d: np.ndarray,
    surface_3d: np.ndarray,
    direction: ViewDirection,
    grid_shape: tuple[int, int, int],
    depth_plates: int,
) -> np.ndarray:
    """Map a 2D boundary band to 3D voxels on and behind the surface.

    For each surface voxel that projects to a band pixel, mark it and
    up to ``depth_plates - 1`` voxels behind it (deeper into the model).

    Parameters
    ----------
    band_2d : np.ndarray
        (H, W) bool boundary band in view space.
    surface_3d : np.ndarray
        (nx, ny, nz) bool surface voxel mask.
    direction : ViewDirection
        View direction.
    grid_shape : tuple
        (nx, ny, nz).
    depth_plates : int
        Carving depth.

    Returns
    -------
    np.ndarray
        (nx, ny, nz) bool carve mask.
    """
    from rubric.render.views import _view_axes

    nx, ny, nz = grid_shape
    u_axis, v_axis, ray_axis, ray_positive = _view_axes(direction)
    dims = [nx, ny, nz]

    carve = np.zeros(grid_shape, dtype=bool)

    # Find all surface voxel positions
    surface_coords = np.argwhere(surface_3d)  # (M, 3)

    for coord in surface_coords:
        # Map 3D coord to 2D view pixel
        u = coord[u_axis]
        v = coord[v_axis]

        # Check bounds and band
        if u_axis < v_axis:
            # band shape is (dim_v, dim_u) in image convention
            # but our band is (H, W) where H=dim_v, W=dim_u
            if 0 <= v < band_2d.shape[0] and 0 <= u < band_2d.shape[1]:
                if not band_2d[v, u]:
                    continue
            else:
                continue
        else:
            if 0 <= v < band_2d.shape[0] and 0 <= u < band_2d.shape[1]:
                if not band_2d[v, u]:
                    continue
            else:
                continue

        # Carve this voxel and depth_plates-1 behind it
        for d in range(depth_plates):
            carve_coord = list(coord)
            if ray_positive:
                carve_coord[ray_axis] -= d
            else:
                carve_coord[ray_axis] += d

            if 0 <= carve_coord[ray_axis] < dims[ray_axis]:
                carve[tuple(carve_coord)] = True

    return carve

