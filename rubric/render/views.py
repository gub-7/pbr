"""Orthographic view rendering for mesh targets and LEGO grid output.

Produces 6 canonical orthographic views (±X, ±Y, ±Z) as palette-quantized
color images, depth maps, and silhouette masks. Used by the resolution
selection and metrics pipeline.

View conventions:
    +X  →  camera at +X looking toward -X   (image u=Y, v=Z)
    -X  →  camera at -X looking toward +X   (image u=Y, v=Z)
    +Y  →  camera at +Y looking toward -Y   (image u=X, v=Z)
    -Y  →  camera at -Y looking toward +Y   (image u=X, v=Z)
    +Z  →  camera at +Z looking toward -Z   (image u=X, v=Y)  [top-down]
    -Z  →  camera at -Z looking toward +Z   (image u=X, v=Y)  [bottom-up]
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class ViewDirection(enum.Enum):
    """Canonical orthographic view directions."""
    POS_X = "pos_x"
    NEG_X = "neg_x"
    POS_Y = "pos_y"
    NEG_Y = "neg_y"
    POS_Z = "pos_z"
    NEG_Z = "neg_z"


ALL_VIEWS = list(ViewDirection)


@dataclass
class ViewImage:
    """Result of rendering one orthographic view.

    Attributes
    ----------
    color : np.ndarray
        (H, W, 3) uint8 RGB image.
    mask : np.ndarray
        (H, W) bool – True where geometry is visible.
    depth : np.ndarray
        (H, W) float64 – distance from camera plane (inf where no hit).
    direction : ViewDirection
        Which view this represents.
    """
    color: np.ndarray
    mask: np.ndarray
    depth: np.ndarray
    direction: ViewDirection

    @property
    def height(self) -> int:
        return self.color.shape[0]

    @property
    def width(self) -> int:
        return self.color.shape[1]


# ---------------------------------------------------------------------------
# View-direction helpers
# ---------------------------------------------------------------------------

def _view_axes(direction: ViewDirection) -> tuple[int, int, int, bool]:
    """Return (u_axis, v_axis, ray_axis, ray_positive) for a view direction.

    u_axis, v_axis  – which world axes map to image columns / rows
    ray_axis        – which world axis the camera looks along
    ray_positive    – True if camera is at +axis looking toward -axis
    """
    mapping = {
        ViewDirection.POS_X: (1, 2, 0, True),
        ViewDirection.NEG_X: (1, 2, 0, False),
        ViewDirection.POS_Y: (0, 2, 1, True),
        ViewDirection.NEG_Y: (0, 2, 1, False),
        ViewDirection.POS_Z: (0, 1, 2, True),
        ViewDirection.NEG_Z: (0, 1, 2, False),
    }
    return mapping[direction]


# ---------------------------------------------------------------------------
# Grid view rendering (LEGO output)
# ---------------------------------------------------------------------------

def render_grid_view(
    occupancy: np.ndarray,
    color_grid: Optional[np.ndarray],
    direction: ViewDirection,
    default_color: tuple[int, int, int] = (163, 162, 164),
) -> ViewImage:
    """Render one orthographic view of the LEGO occupancy grid.

    Parameters
    ----------
    occupancy : np.ndarray
        (nx, ny, nz) bool occupancy grid.
    color_grid : np.ndarray or None
        (nx, ny, nz, 3) uint8 per-voxel color. If None, uses default_color.
    direction : ViewDirection
        View direction.
    default_color : tuple
        Fallback color for occupied voxels without explicit color.

    Returns
    -------
    ViewImage
    """
    nx, ny, nz = occupancy.shape
    u_axis, v_axis, ray_axis, ray_positive = _view_axes(direction)

    dims = [nx, ny, nz]
    w = dims[u_axis]  # image width
    h = dims[v_axis]  # image height
    d = dims[ray_axis]  # depth extent

    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    mask_img = np.zeros((h, w), dtype=bool)
    depth_img = np.full((h, w), np.inf, dtype=np.float64)

    # Iterate through the ray axis from front to back
    if ray_positive:
        # Camera at +axis, looking toward -axis → front = max index
        ray_range = range(d - 1, -1, -1)
    else:
        # Camera at -axis, looking toward +axis → front = min index
        ray_range = range(0, d)

    for depth_idx, ri in enumerate(ray_range):
        # Build index tuple for this slice
        idx = [None, None, None]
        idx[ray_axis] = ri
        idx[u_axis] = slice(None)
        idx[v_axis] = slice(None)

        occ_slice = occupancy[tuple(idx)]  # shape depends on axis order

        # occ_slice axes: [u_axis_pos, v_axis_pos] but we need (v, u) for image
        # The slice has shape (dim_u, dim_v) if u_axis < v_axis, else (dim_v, dim_u)
        if u_axis < v_axis:
            occ_2d = occ_slice.T  # (dim_v, dim_u) → (h, w)
        else:
            occ_2d = occ_slice  # already (dim_v, dim_u) → (h, w)

        # Only update pixels that haven't been hit yet
        new_hits = occ_2d & ~mask_img

        if not np.any(new_hits):
            continue

        if color_grid is not None:
            color_slice_idx = [None, None, None]
            color_slice_idx[ray_axis] = ri
            color_slice_idx[u_axis] = slice(None)
            color_slice_idx[v_axis] = slice(None)
            color_slice = color_grid[tuple(color_slice_idx)]  # (?, ?, 3)

            if u_axis < v_axis:
                color_2d = np.transpose(color_slice, (1, 0, 2))  # (h, w, 3)
            else:
                color_2d = color_slice  # (h, w, 3)

            color_img[new_hits] = color_2d[new_hits]
        else:
            color_img[new_hits] = default_color

        depth_img[new_hits] = float(depth_idx)
        mask_img |= occ_2d

    return ViewImage(
        color=color_img,
        mask=mask_img,
        depth=depth_img,
        direction=direction,
    )


def render_grid_views(
    occupancy: np.ndarray,
    color_grid: Optional[np.ndarray] = None,
    views: list[ViewDirection] | None = None,
    default_color: tuple[int, int, int] = (163, 162, 164),
) -> dict[ViewDirection, ViewImage]:
    """Render all requested orthographic views of the LEGO grid.

    Parameters
    ----------
    occupancy : np.ndarray
        (nx, ny, nz) bool occupancy grid.
    color_grid : np.ndarray or None
        (nx, ny, nz, 3) uint8 per-voxel color.
    views : list[ViewDirection] or None
        Views to render. Defaults to all 6.
    default_color : tuple
        Fallback color.

    Returns
    -------
    dict[ViewDirection, ViewImage]
    """
    if views is None:
        views = ALL_VIEWS

    result: dict[ViewDirection, ViewImage] = {}
    for v in views:
        result[v] = render_grid_view(occupancy, color_grid, v, default_color)

    return result


# ---------------------------------------------------------------------------
# Mesh view rendering (target appearance)
# ---------------------------------------------------------------------------

def render_mesh_view(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    direction: ViewDirection,
    resolution: tuple[int, int],
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    mesh_uv: Optional[np.ndarray] = None,
    texture_image: Optional[np.ndarray] = None,
    default_color: tuple[int, int, int] = (163, 162, 164),
) -> ViewImage:
    """Render one orthographic view of a mesh via ray casting.

    Uses trimesh for robust ray-mesh intersection.

    Parameters
    ----------
    mesh_vertices : np.ndarray
        (N, 3) float64 vertex positions.
    mesh_faces : np.ndarray
        (F, 3) int face indices.
    direction : ViewDirection
        View direction.
    resolution : (height, width)
        Pixel resolution of the output image.
    bounds_min, bounds_max : np.ndarray
        (3,) world-space bounding box.
    mesh_uv : np.ndarray or None
        (N, 2) per-vertex UV coordinates.
    texture_image : np.ndarray or None
        (H, W, 3|4) texture image.
    default_color : tuple
        Fallback color when no texture.

    Returns
    -------
    ViewImage
    """
    import trimesh

    h, w = resolution
    u_axis, v_axis, ray_axis, ray_positive = _view_axes(direction)

    # Build ray origins on a grid
    u_coords = np.linspace(
        bounds_min[u_axis], bounds_max[u_axis], w, endpoint=True
    )
    v_coords = np.linspace(
        bounds_min[v_axis], bounds_max[v_axis], h, endpoint=True
    )

    uu, vv = np.meshgrid(u_coords, v_coords, indexing="xy")
    n_rays = h * w

    # Ray origins: place camera outside bounds along ray_axis
    margin = max(1.0, (bounds_max[ray_axis] - bounds_min[ray_axis]) * 0.1)
    if ray_positive:
        ray_origin_val = bounds_max[ray_axis] + margin
    else:
        ray_origin_val = bounds_min[ray_axis] - margin

    origins = np.zeros((n_rays, 3), dtype=np.float64)
    origins[:, u_axis] = uu.ravel()
    origins[:, v_axis] = vv.ravel()
    origins[:, ray_axis] = ray_origin_val

    # Ray directions
    directions = np.zeros((n_rays, 3), dtype=np.float64)
    if ray_positive:
        directions[:, ray_axis] = -1.0
    else:
        directions[:, ray_axis] = 1.0

    # Build trimesh and cast rays
    mesh_tri = trimesh.Trimesh(
        vertices=mesh_vertices,
        faces=mesh_faces,
        process=False,
    )

    locations, ray_indices, face_indices = mesh_tri.ray.intersects_location(
        ray_origins=origins,
        ray_directions=directions,
        multiple_hits=False,
    )

    # Initialize output
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    mask_img = np.zeros((h, w), dtype=bool)
    depth_img = np.full((h, w), np.inf, dtype=np.float64)

    if len(ray_indices) == 0:
        return ViewImage(
            color=color_img, mask=mask_img,
            depth=depth_img, direction=direction,
        )

    # Compute pixel coordinates from ray indices
    pixel_rows = ray_indices // w
    pixel_cols = ray_indices % w

    # Compute depth (distance along ray axis)
    if ray_positive:
        depths = ray_origin_val - locations[:, ray_axis]
    else:
        depths = locations[:, ray_axis] - ray_origin_val

    # For each hit, determine color
    has_texture = (
        mesh_uv is not None
        and texture_image is not None
        and len(mesh_uv) == len(mesh_vertices)
    )

    if has_texture:
        # Compute barycentric coordinates for UV interpolation
        hit_colors = _sample_texture_at_hits(
            locations, face_indices, mesh_vertices, mesh_faces,
            mesh_uv, texture_image,
        )
    else:
        hit_colors = np.full((len(ray_indices), 3), default_color, dtype=np.uint8)

    # Handle multiple hits per pixel (keep closest)
    for i in range(len(ray_indices)):
        r, c = pixel_rows[i], pixel_cols[i]
        if depths[i] < depth_img[r, c]:
            depth_img[r, c] = depths[i]
            color_img[r, c] = hit_colors[i]
            mask_img[r, c] = True

    return ViewImage(
        color=color_img, mask=mask_img,
        depth=depth_img, direction=direction,
    )


def _sample_texture_at_hits(
    locations: np.ndarray,
    face_indices: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    texture: np.ndarray,
) -> np.ndarray:
    """Sample texture colors at ray hit locations via barycentric interpolation.

    Returns (N, 3) uint8 RGB.
    """
    n_hits = len(locations)
    colors = np.zeros((n_hits, 3), dtype=np.uint8)
    tex_h, tex_w = texture.shape[:2]

    for i in range(n_hits):
        fid = face_indices[i]
        tri_verts = faces[fid]
        v0 = vertices[tri_verts[0]]
        v1 = vertices[tri_verts[1]]
        v2 = vertices[tri_verts[2]]
        p = locations[i]

        # Barycentric coordinates
        e0 = v1 - v0
        e1 = v2 - v0
        ep = p - v0

        d00 = np.dot(e0, e0)
        d01 = np.dot(e0, e1)
        d11 = np.dot(e1, e1)
        dp0 = np.dot(ep, e0)
        dp1 = np.dot(ep, e1)

        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-12:
            interp_uv = uv[tri_verts[0]]
        else:
            bv = (d11 * dp0 - d01 * dp1) / denom
            bw = (d00 * dp1 - d01 * dp0) / denom
            bu = 1.0 - bv - bw
            bu = max(0.0, min(1.0, bu))
            bv = max(0.0, min(1.0, bv))
            bw = max(0.0, min(1.0, bw))
            s = bu + bv + bw
            if s > 0:
                bu /= s
                bv /= s
                bw /= s
            interp_uv = bu * uv[tri_verts[0]] + bv * uv[tri_verts[1]] + bw * uv[tri_verts[2]]

        u_coord = float(np.mod(interp_uv[0], 1.0))
        v_coord = float(np.mod(interp_uv[1], 1.0))
        px = min(int(u_coord * (tex_w - 1)), tex_w - 1)
        py = min(int((1.0 - v_coord) * (tex_h - 1)), tex_h - 1)

        colors[i] = texture[py, px, :3]

    return colors


def render_mesh_views(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    resolution: tuple[int, int] | int = 64,
    views: list[ViewDirection] | None = None,
    mesh_uv: Optional[np.ndarray] = None,
    texture_image: Optional[np.ndarray] = None,
    default_color: tuple[int, int, int] = (163, 162, 164),
) -> dict[ViewDirection, ViewImage]:
    """Render all requested orthographic views of a mesh.

    Parameters
    ----------
    mesh_vertices, mesh_faces : np.ndarray
        Mesh geometry.
    bounds_min, bounds_max : np.ndarray
        World-space bounding box.
    resolution : int or (height, width)
        Pixel resolution. If int, used for both dimensions.
    views : list[ViewDirection] or None
        Views to render. Defaults to all 6.
    mesh_uv, texture_image : optional
        Texture data.
    default_color : tuple
        Fallback color.

    Returns
    -------
    dict[ViewDirection, ViewImage]
    """
    if views is None:
        views = ALL_VIEWS

    if isinstance(resolution, int):
        res = (resolution, resolution)
    else:
        res = resolution

    result: dict[ViewDirection, ViewImage] = {}
    for v in views:
        result[v] = render_mesh_view(
            mesh_vertices, mesh_faces, v, res,
            bounds_min, bounds_max,
            mesh_uv=mesh_uv, texture_image=texture_image,
            default_color=default_color,
        )

    return result


def build_color_grid(
    occupancy: np.ndarray,
    placements: list,
    catalog_parts: dict[str, int],
    color_rgb_map: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    """Build a (nx, ny, nz, 3) color grid from placements.

    Parameters
    ----------
    occupancy : np.ndarray
        (nx, ny, nz) bool.
    placements : list
        List of Placement objects.
    catalog_parts : dict
        part_id -> height_plates.
    color_rgb_map : dict
        LDraw color code -> (R, G, B).

    Returns
    -------
    np.ndarray
        (nx, ny, nz, 3) uint8 color grid.
    """
    nx, ny, nz = occupancy.shape
    color_grid = np.zeros((nx, ny, nz, 3), dtype=np.uint8)

    for p in placements:
        hp = catalog_parts.get(p.part_id, 1)
        rgb = color_rgb_map.get(p.color_id, (163, 162, 164))
        for dz in range(hp):
            z = p.z + dz
            if 0 <= p.x < nx and 0 <= p.y < ny and 0 <= z < nz:
                color_grid[p.x, p.y, z] = rgb

    return color_grid

