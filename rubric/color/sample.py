"""Color sampling: map voxel positions to colors via UV/texture or material.

For each placed 1×1 part, determines the representative color by:
1. Finding exposed faces (top and sides) from occupancy grid
2. Mapping voxel face-center to mesh surface point using GridTransform
3. Sampling UV texture at that point using face-corner UVs
4. Returning an RGB triple for palette quantization

Implements TDD fixes for:
- Correct grid-to-world coordinate mapping via GridTransform
- Exposed face detection (not just top face)
- Face-corner UV interpolation (handles UV seams correctly)
- UV clamping instead of wrapping
- Debug tooling and metrics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import trimesh

from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)


@dataclass
class ColorSamplingStats:
    """Statistics tracked during color sampling."""

    n_samples: int = 0
    n_uv_oob: int = 0  # UV coordinates out of [0,1] range
    n_degenerate_triangles: int = 0
    avg_nearest_distance_mm: float = 0.0
    face_samples: dict[str, int] = field(default_factory=dict)  # +Z, +X, -X, +Y, -Y counts

    def uv_oob_pct(self) -> float:
        """Percentage of samples with out-of-bounds UVs."""
        return 100.0 * self.n_uv_oob / self.n_samples if self.n_samples > 0 else 0.0

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Color sampling: {self.n_samples} samples",
            f"  UV out-of-bounds: {self.n_uv_oob} ({self.uv_oob_pct():.1f}%)",
            f"  Degenerate triangles: {self.n_degenerate_triangles}",
            f"  Avg nearest distance: {self.avg_nearest_distance_mm:.3f} mm",
            f"  Face samples: {dict(self.face_samples)}",
        ]
        return "\n".join(lines)


def _detect_exposed_faces(
    x: int,
    y: int,
    z: int,
    occ_grid: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Detect which faces of a voxel are exposed (not blocked by neighbors).

    Parameters
    ----------
    x, y, z : int
        Grid cell indices
    occ_grid : np.ndarray
        Boolean occupancy grid (nx, ny, nz)

    Returns
    -------
    list of (dx, dy, dz) tuples
        Face normals for exposed faces, e.g., [(0, 0, 1), (1, 0, 0), ...]
        Priority order: +Z (top), then +X, -X, +Y, -Y
    """
    nx, ny, nz = occ_grid.shape
    exposed = []

    # Check +Z (top) - highest priority for visibility
    if z + 1 >= nz or not occ_grid[x, y, z + 1]:
        exposed.append((0, 0, 1))

    # Check +X
    if x + 1 >= nx or not occ_grid[x + 1, y, z]:
        exposed.append((1, 0, 0))

    # Check -X
    if x - 1 < 0 or not occ_grid[x - 1, y, z]:
        exposed.append((-1, 0, 0))

    # Check +Y
    if y + 1 >= ny or not occ_grid[x, y + 1, z]:
        exposed.append((0, 1, 0))

    # Check -Y
    if y - 1 < 0 or not occ_grid[x, y - 1, z]:
        exposed.append((0, -1, 0))

    # If no exposed faces (shouldn't happen for valid placements), default to +Z
    if not exposed:
        exposed.append((0, 0, 1))

    return exposed


def _interpolate_uv_barycentric(
    closest_pt: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    uv0: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Interpolate UV coordinates using barycentric coordinates.

    Returns (interp_uv, is_degenerate)
    """
    # Barycentric via areas
    e0 = v1 - v0
    e1 = v2 - v0
    ep = closest_pt - v0

    d00 = np.dot(e0, e0)
    d01 = np.dot(e0, e1)
    d11 = np.dot(e1, e1)
    dp0 = np.dot(ep, e0)
    dp1 = np.dot(ep, e1)

    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        # Degenerate triangle – use uv0
        return uv0, True

    bary_v = (d11 * dp0 - d01 * dp1) / denom
    bary_w = (d00 * dp1 - d01 * dp0) / denom
    bary_u = 1.0 - bary_v - bary_w

    # Minor clamping for numeric stability (but don't force to corners)
    bary_u = max(0.0, min(1.0, bary_u))
    bary_v = max(0.0, min(1.0, bary_v))
    bary_w = max(0.0, min(1.0, bary_w))
    s = bary_u + bary_v + bary_w
    if s > 0:
        bary_u /= s
        bary_v /= s
        bary_w /= s

    interp_uv = bary_u * uv0 + bary_v * uv1 + bary_w * uv2
    return interp_uv, False


def _sample_texture_at_uv(
    interp_uv: np.ndarray,
    texture: np.ndarray,
) -> tuple[tuple[int, int, int], bool]:
    """Sample texture at interpolated UV coordinates.

    Returns (rgb, is_oob) where is_oob indicates if UV was out of [0,1] range.
    """
    tex_h, tex_w = texture.shape[:2]

    u = float(interp_uv[0])
    v = float(interp_uv[1])

    # Check if out of bounds
    is_oob = (u < 0 or u > 1 or v < 0 or v > 1)

    # Clamp to [0, 1] instead of wrapping
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))

    # Convert to pixel coordinates
    px = min(int(u * (tex_w - 1)), tex_w - 1)
    py = min(int((1.0 - v) * (tex_h - 1)), tex_h - 1)

    rgb = texture[py, px, :3]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2])), is_oob


def _get_part_dimensions(part_id: str) -> tuple[int, int]:
    """Extract width and depth from part_id.

    Assumes part_id format like: brick_1x4x1, plate_2x2x1, etc.
    Returns (width, depth) in studs.
    Falls back to (1, 1) if parsing fails.
    """
    try:
        # Extract dimensions from part_id (e.g., "brick_1x4x1" -> width=1, depth=4)
        parts = part_id.split('_')
        if len(parts) >= 2:
            dims = parts[1].split('x')
            if len(dims) >= 2:
                width = int(dims[0])
                depth = int(dims[1])
                return (width, depth)
    except (ValueError, IndexError):
        pass
    return (1, 1)


def sample_colors_from_texture(
    placements: list[Placement],
    mesh: MeshData,
    occ_grid: np.ndarray,
    grid_transform: GridTransform,
    catalog_parts: dict[str, int],
    sample_mode: Literal["visible_face", "top_only"] = "visible_face",
    debug: bool = False,
) -> tuple[list[tuple[int, int, int]], ColorSamplingStats]:
    """Sample RGB colors for each placement from the mesh texture.

    Implements TDD fixes:
    - Uses GridTransform for correct world-space coordinates
    - Samples exposed faces (not just top)
    - Uses face-corner UVs (handles UV seams correctly)
    - Clamps UVs instead of wrapping
    - Tracks debug statistics

    Parameters
    ----------
    placements : list[Placement]
        The placed parts.
    mesh : MeshData
        The loaded mesh with UV and texture data.
    occ_grid : np.ndarray
        Boolean occupancy grid (nx, ny, nz) for exposed face detection.
    grid_transform : GridTransform
        Grid-to-world coordinate transform.
    catalog_parts : dict[str, int]
        Mapping of part_id -> height_plates.
    sample_mode : {"visible_face", "top_only"}
        Sampling strategy:
        - "visible_face": Sample the most visible exposed face (default)
        - "top_only": Legacy mode - always sample top face center
    debug : bool
        If True, log detailed per-sample information for first N samples.

    Returns
    -------
    (colors, stats)
        colors: list of (R, G, B) tuples, one per placement
        stats: ColorSamplingStats with debug metrics
    """
    if not mesh.has_texture:
        # Fall back to material base color if available
        if mesh.material_color is not None:
            logger.info("No texture available; using material base color RGB%s", mesh.material_color)
            stats = ColorSamplingStats(n_samples=len(placements))
            return [mesh.material_color] * len(placements), stats
        else:
            logger.info("No texture or material color available; returning default gray")
            stats = ColorSamplingStats(n_samples=len(placements))
            return [(163, 162, 164)] * len(placements), stats

    # Build trimesh for nearest-surface queries
    mesh_tri = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=False,
    )

    uv_faces = mesh.uv_faces  # (F, 3, 2) - per-face-corner UVs
    texture = mesh.texture_image  # (H, W, 3|4)

    if uv_faces is None:
        logger.warning("No face-corner UVs available; falling back to default color")
        stats = ColorSamplingStats(n_samples=len(placements))
        return [(163, 162, 164)] * len(placements), stats

    colors: list[tuple[int, int, int]] = []
    stats = ColorSamplingStats(n_samples=len(placements))
    distances_sum = 0.0

    debug_limit = 10 if debug else 0

    for i, p in enumerate(placements):
        hp = catalog_parts.get(p.part_id, 1)

        # Get brick dimensions (width, depth in studs)
        width, depth = _get_part_dimensions(p.part_id)

        # Determine which face to sample
        if sample_mode == "visible_face":
            # Get exposed faces for this placement's top cell
            z_top = p.z + hp - 1
            exposed_faces = _detect_exposed_faces(p.x, p.y, z_top, occ_grid)
            face_normal = exposed_faces[0]  # Use highest-priority exposed face
        else:
            # Legacy: always sample top face
            face_normal = (0, 0, 1)

        # Track face sampling statistics
        face_key = f"{face_normal[0]:+d}{face_normal[1]:+d}{face_normal[2]:+d}"
        stats.face_samples[face_key] = stats.face_samples.get(face_key, 0) + 1

        # Sample multiple points within the brick's footprint and average them
        # For larger bricks (after consolidation), this gives better color representation
        sample_colors_list: list[tuple[int, int, int]] = []

        # Generate sampling offsets within the brick's footprint
        # Sample at corners and center for good coverage
        x_offsets = [0.25, 0.75] if width > 1 else [0.5]
        y_offsets = [0.25, 0.75] if depth > 1 else [0.5]

        for x_off in x_offsets:
            for y_off in y_offsets:
                # Compute grid position with offset
                x_sample = p.x + (width - 1) * x_off
                y_sample = p.y + (depth - 1) * y_off
                z_sample = p.z + hp - 1

                # Compute world-space query point on the exposed face
                query_pt = grid_transform.grid_face_center_mm(
                    int(x_sample), int(y_sample), z_sample, face_normal
                )

                # Apply fractional offset within the cell
                x_frac = x_sample - int(x_sample)
                y_frac = y_sample - int(y_sample)
                stud_pitch = grid_transform.step_mm[0]
                query_pt[0] += x_frac * stud_pitch
                query_pt[1] += y_frac * stud_pitch

                # Push slightly outward to avoid snapping to interior surfaces
                epsilon = 0.5  # mm
                query_pt = query_pt + np.array(face_normal, dtype=np.float64) * epsilon

                # Find closest surface point
                closest_pt, distance, face_id = mesh_tri.nearest.on_surface([query_pt])
                closest_pt = closest_pt[0]
                distance = float(distance[0])
                face_id = int(face_id[0])

                distances_sum += distance

                # Get face-corner UVs for this triangle
                uv0, uv1, uv2 = uv_faces[face_id, 0], uv_faces[face_id, 1], uv_faces[face_id, 2]

                # Get triangle vertices
                tri_verts = mesh.faces[face_id]
                v0 = mesh.vertices[tri_verts[0]]
                v1 = mesh.vertices[tri_verts[1]]
                v2 = mesh.vertices[tri_verts[2]]

                # Interpolate UV using barycentric coordinates
                interp_uv, is_degenerate = _interpolate_uv_barycentric(
                    closest_pt, v0, v1, v2, uv0, uv1, uv2
                )

                if is_degenerate:
                    stats.n_degenerate_triangles += 1

                # Sample texture at interpolated UV
                rgb, is_oob = _sample_texture_at_uv(interp_uv, texture)

                if is_oob:
                    stats.n_uv_oob += 1

                sample_colors_list.append(rgb)

        # Average all sampled colors for this brick
        if sample_colors_list:
            avg_r = int(sum(c[0] for c in sample_colors_list) / len(sample_colors_list))
            avg_g = int(sum(c[1] for c in sample_colors_list) / len(sample_colors_list))
            avg_b = int(sum(c[2] for c in sample_colors_list) / len(sample_colors_list))
            avg_rgb = (avg_r, avg_g, avg_b)
        else:
            avg_rgb = (163, 162, 164)  # Fallback gray

        colors.append(avg_rgb)

        # Debug logging for first N samples
        if i < debug_limit:
            logger.debug(
                "Sample %d: placement=(%d,%d,%d) face=%s query=(%.1f,%.1f,%.1f) "
                "dist=%.3f fid=%d uv=(%.3f,%.3f) oob=%s rgb=%s",
                i, p.x, p.y, p.z, face_normal, query_pt[0], query_pt[1], query_pt[2],
                distance, face_id, interp_uv[0], interp_uv[1], is_oob, rgb,
            )

    stats.avg_nearest_distance_mm = distances_sum / len(placements) if placements else 0.0

    logger.info("Sampled colors for %d placements from texture", len(colors))
    if debug or stats.n_uv_oob > 0 or stats.n_degenerate_triangles > 0:
        logger.info(stats.summary())

    return colors, stats


def sample_colors_uniform(
    placements: list[Placement],
    color_rgb: tuple[int, int, int] = (163, 162, 164),
) -> list[tuple[int, int, int]]:
    """Assign a uniform color to all placements (no-texture fallback)."""
    return [color_rgb] * len(placements)
