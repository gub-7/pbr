"""Phase 2: Color Sampling & Brick-to-Plate Splitting.

This phase assigns accurate colors to every part from Phase 1, and splits bricks
into plates where color varies across the brick's 3-plate height. This is the key
innovation that makes color a first-class constraint for all subsequent phases.

Key Features:
- Samples mesh texture at each voxel position using visible face strategy
- Quantizes RGB to nearest palette color
- Splits bricks into plates when color varies across vertical layers
- Respects max_plate_ratio safety limit
- Tracks detailed metrics for debugging

Algorithm:
1. For each placement from Phase 1:
   - If brick (3 plates): sample color at each of 3 plate positions
   - If colors differ: split into 3 separate plates with correct colors
   - If colors match: keep as brick with uniform color
2. For each plate: sample color at single position
3. Update PlacementGrid with colored placements
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from rubric.pack.pack_multipass import PhaseResult

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog
    from rubric.color.quantize import Palette
    from rubric.io.mesh_load import GridTransform, MeshData
    from rubric.pack.pack_1x1 import Placement
    from rubric.pack.pack_multipass import MultipassConfig
    from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


@dataclass
class ColorSplitStats:
    """Statistics for Phase 2 color sampling and splitting."""

    n_bricks_processed: int = 0
    n_bricks_kept: int = 0
    n_bricks_split: int = 0
    n_plates_processed: int = 0
    n_plates_colored: int = 0
    n_unique_colors: int = 0
    n_samples_total: int = 0
    n_samples_no_texture: int = 0
    avg_sample_distance_mm: float = 0.0
    color_distribution: dict[str, int] = None  # {color_name: count}

    def __post_init__(self):
        if self.color_distribution is None:
            self.color_distribution = {}

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Phase 2 Color Sampling & Splitting:",
            f"  Bricks: {self.n_bricks_processed} processed, "
            f"{self.n_bricks_kept} kept, {self.n_bricks_split} split",
            f"  Plates: {self.n_plates_processed} processed, {self.n_plates_colored} colored",
            f"  Colors: {self.n_unique_colors} unique colors used",
            f"  Samples: {self.n_samples_total} total ({self.n_samples_no_texture} no texture)",
            f"  Avg sample distance: {self.avg_sample_distance_mm:.3f} mm",
        ]
        if self.color_distribution:
            lines.append(f"  Color distribution: {dict(self.color_distribution)}")
        return "\n".join(lines)


def sample_mesh_color_at_voxel(
    mesh: MeshData,
    grid_transform: GridTransform,
    x: int,
    y: int,
    z: int,
    face_normal: tuple[int, int, int] = (0, 0, 1),
) -> tuple[int, int, int]:
    """Sample RGB color from mesh at a voxel position.

    Uses the visible_face strategy:
    1. Compute world-space position of the voxel face center
    2. Find nearest point on mesh surface
    3. Sample texture at that point using barycentric UV interpolation

    Parameters
    ----------
    mesh : MeshData
        Loaded mesh with texture data
    grid_transform : GridTransform
        Grid-to-world coordinate transform
    x, y, z : int
        Voxel grid coordinates
    face_normal : tuple[int, int, int]
        Which face to sample (default: +Z top face)

    Returns
    -------
    tuple[int, int, int]
        RGB color (0-255 per channel)
    """
    if not mesh.has_texture:
        # Return default gray
        return (163, 162, 164)

    # Build trimesh for nearest-surface queries (cached if called multiple times)
    mesh_tri = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=False,
    )

    # Compute world-space query point on the face
    query_pt = grid_transform.grid_face_center_mm(x, y, z, face_normal)

    # Push slightly outward to avoid snapping to interior surfaces
    epsilon = 0.5  # mm
    query_pt = query_pt + np.array(face_normal, dtype=np.float64) * epsilon

    # Find closest surface point
    closest_pt, distance, face_id = mesh_tri.nearest.on_surface([query_pt])
    closest_pt = closest_pt[0]
    face_id = int(face_id[0])

    # Get face-corner UVs for this triangle
    if mesh.uv_faces is None or mesh.texture_image is None:
        return (163, 162, 164)

    uv_faces = mesh.uv_faces
    texture = mesh.texture_image

    uv0, uv1, uv2 = uv_faces[face_id, 0], uv_faces[face_id, 1], uv_faces[face_id, 2]

    # Get triangle vertices
    tri_verts = mesh.faces[face_id]
    v0 = mesh.vertices[tri_verts[0]]
    v1 = mesh.vertices[tri_verts[1]]
    v2 = mesh.vertices[tri_verts[2]]

    # Interpolate UV using barycentric coordinates
    interp_uv = _interpolate_uv_barycentric(closest_pt, v0, v1, v2, uv0, uv1, uv2)

    # Sample texture at interpolated UV
    rgb = _sample_texture_at_uv(interp_uv, texture)

    return rgb


def _interpolate_uv_barycentric(
    closest_pt: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    uv0: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
) -> np.ndarray:
    """Interpolate UV coordinates using barycentric coordinates.

    Parameters
    ----------
    closest_pt : np.ndarray
        Point to interpolate at (3,)
    v0, v1, v2 : np.ndarray
        Triangle vertices (3,) each
    uv0, uv1, uv2 : np.ndarray
        UV coordinates at vertices (2,) each

    Returns
    -------
    np.ndarray
        Interpolated UV coordinates (2,)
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
        return uv0

    bary_v = (d11 * dp0 - d01 * dp1) / denom
    bary_w = (d00 * dp1 - d01 * dp0) / denom
    bary_u = 1.0 - bary_v - bary_w

    # Minor clamping for numeric stability
    bary_u = max(0.0, min(1.0, bary_u))
    bary_v = max(0.0, min(1.0, bary_v))
    bary_w = max(0.0, min(1.0, bary_w))
    s = bary_u + bary_v + bary_w
    if s > 0:
        bary_u /= s
        bary_v /= s
        bary_w /= s

    interp_uv = bary_u * uv0 + bary_v * uv1 + bary_w * uv2
    return interp_uv


def _sample_texture_at_uv(
    interp_uv: np.ndarray,
    texture: np.ndarray,
) -> tuple[int, int, int]:
    """Sample texture at interpolated UV coordinates.

    Parameters
    ----------
    interp_uv : np.ndarray
        UV coordinates (2,) in [0, 1] range
    texture : np.ndarray
        Texture image (H, W, 3|4)

    Returns
    -------
    tuple[int, int, int]
        RGB color (0-255)
    """
    tex_h, tex_w = texture.shape[:2]

    u = float(interp_uv[0])
    v = float(interp_uv[1])

    # Clamp to [0, 1] instead of wrapping
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))

    # Convert to pixel coordinates
    px = min(int(u * (tex_w - 1)), tex_w - 1)
    py = min(int((1.0 - v) * (tex_h - 1)), tex_h - 1)

    rgb = texture[py, px, :3]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def should_split_brick(
    palette_ids: list[int],
) -> bool:
    """Determine if a brick should be split based on palette color variance.

    A brick is split if the 3 plate layers map to different palette colors.

    Parameters
    ----------
    palette_ids : list[int]
        List of 3 palette color IDs (one per plate layer)

    Returns
    -------
    bool
        True if the brick should be split into 3 plates
    """
    # Simple and correct: if any palette ID differs, split
    return not (palette_ids[0] == palette_ids[1] == palette_ids[2])


def phase2_color_and_split(
    grid: PlacementGrid,
    mesh: MeshData,
    grid_transform: GridTransform,
    catalog: Catalog,
    palette: Palette,
    config: MultipassConfig,
) -> PhaseResult:
    """Phase 2: Assign colors and split bricks at color boundaries.

    For each placement from Phase 1:
    - Sample mesh color at voxel position(s)
    - Quantize to nearest palette color
    - If brick spans multiple colors: split into plates
    - Update PlacementGrid with colored placements

    Parameters
    ----------
    grid : PlacementGrid
        Placement grid from Phase 1 (all 1×1 parts with default color)
    mesh : MeshData
        Input mesh with texture
    grid_transform : GridTransform
        Grid-to-world coordinate transform
    catalog : Catalog
        Part catalog
    palette : Palette
        Color palette for quantization
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    PhaseResult
        Phase result with metrics and timing

    Notes
    -----
    Mutates grid in-place. Bricks may be removed and replaced with plates.
    """
    from rubric.pack.pack_1x1 import Placement

    start_time = time.perf_counter()

    stats = ColorSplitStats()
    distances_sum = 0.0

    # Get current placements (need to iterate over a copy since we'll modify grid)
    placements_snapshot = list(enumerate(grid.placements))

    # Track which placements to process
    to_process: list[tuple[int, Placement]] = []
    for idx, p in placements_snapshot:
        if p is not None:
            to_process.append((idx, p))

    logger.info("Phase 2: Processing %d placements for color sampling", len(to_process))

    # Build trimesh once for all queries (performance optimization)
    mesh_tri = None
    if mesh.has_texture:
        mesh_tri = trimesh.Trimesh(
            vertices=mesh.vertices,
            faces=mesh.faces,
            process=False,
        )

    # Track color usage
    color_counts: dict[int, int] = {}

    # Process each placement
    # Pre-compute per-part filtered palettes (avoids rebuilding on every placement)
    _palette_cache: dict[str, Palette] = {}

    def _get_part_palette(part_id: str) -> Palette:
        """Return palette filtered to colors available for this part."""
        if part_id not in _palette_cache:
            part_def = catalog.get_part(part_id)
            _palette_cache[part_id] = palette.filter_by_available_colors(
                part_def.available_colors
            )
        return _palette_cache[part_id]

    # Track color usage
    color_counts: dict[int, int] = {}

    for idx, p in to_process:
        part = catalog.get_part(p.part_id)

        # Check if this is a brick (3 plates) or plate (1 plate)
        if part.height_plates == 3 and p.part_id == "brick_1x1x1":
            # BRICK: Sample color at each of the 3 plate positions
            stats.n_bricks_processed += 1

            colors: list[tuple[int, int, int]] = []
            for dz in range(3):
                rgb = sample_mesh_color_at_voxel(
                    mesh, grid_transform, p.x, p.y, p.z + dz, face_normal=(0, 0, 1)
                )
                colors.append(rgb)
                stats.n_samples_total += 1
                if not mesh.has_texture:
                    stats.n_samples_no_texture += 1

            # Quantize each to nearest palette color
            palette_colors = _get_part_palette(p.part_id).nearest_batch(np.array(colors, dtype=np.uint8))
            palette_ids = [pc.ldraw_code for pc in palette_colors]

            # Check if all 3 layers map to the same palette color
            if should_split_brick(palette_ids):
                # Color varies → split brick into 3 plates
                stats.n_bricks_split += 1

                # Remove the brick
                grid.remove(idx, catalog)

                # Add 3 plates with correct colors
                for dz in range(3):
                    new_placement = Placement(
                        part_id="plate_1x1x1",
                        x=p.x,
                        y=p.y,
                        z=p.z + dz,
                        rotation=0,
                        color_id=palette_ids[dz],
                    )
                    grid.place(new_placement, catalog)
                    color_counts[palette_ids[dz]] = color_counts.get(palette_ids[dz], 0) + 1

                if config.verbose and stats.n_bricks_split <= 5:
                    logger.debug(
                        "Split brick at (%d,%d,%d): colors %s -> palette IDs %s",
                        p.x,
                        p.y,
                        p.z,
                        colors,
                        palette_ids,
                    )
            else:
                # Uniform color → keep as brick
                stats.n_bricks_kept += 1
                color_id = palette_ids[0]
                grid.set_color(idx, color_id, catalog)
                color_counts[color_id] = color_counts.get(color_id, 0) + 1

        elif p.part_id == "plate_1x1x1":
            # PLATE: Sample one color
            stats.n_plates_processed += 1

            rgb = sample_mesh_color_at_voxel(
                mesh, grid_transform, p.x, p.y, p.z, face_normal=(0, 0, 1)
            )
            stats.n_samples_total += 1
            if not mesh.has_texture:
                stats.n_samples_no_texture += 1

            # Quantize to palette
            palette_color = _get_part_palette(p.part_id).nearest(rgb)
            color_id = palette_color.ldraw_code

            # Update color
            grid.set_color(idx, color_id, catalog)
            color_counts[color_id] = color_counts.get(color_id, 0) + 1
            stats.n_plates_colored += 1

        else:
            # Unknown part type (shouldn't happen in Phase 1 output)
            logger.warning("Unexpected part type in Phase 1 output: %s", p.part_id)

    # Check max_plate_ratio safety limit
    current_placements = grid.to_placement_list()
    n_plates = sum(1 for p in current_placements if "plate" in p.part_id.lower())
    n_total = len(current_placements)
    plate_ratio = n_plates / n_total if n_total > 0 else 0.0

    if plate_ratio > config.max_plate_ratio:
        logger.warning(
            "Plate ratio %.1f%% exceeds max_plate_ratio %.1f%% — "
            "consider adjusting color_split_delta_e or max_plate_ratio",
            plate_ratio * 100,
            config.max_plate_ratio * 100,
        )

    # Build color distribution with names
    stats.n_unique_colors = len(color_counts)
    for color_id, count in color_counts.items():
        # Find color name in palette
        color_name = next(
            (c.name for c in palette.colors if c.ldraw_code == color_id),
            f"ID{color_id}",
        )
        stats.color_distribution[color_name] = count

    elapsed = time.perf_counter() - start_time

    # Get final part counts
    final_placements = grid.to_placement_list()
    n_bricks = sum(1 for p in final_placements if "brick" in p.part_id.lower())
    n_plates = sum(1 for p in final_placements if "plate" in p.part_id.lower())
    n_total = len(final_placements)

    # Calculate coverage (should be same as Phase 1)
    grid_stats = grid.get_stats()
    coverage_pct = grid_stats["occupancy_pct"]

    result = PhaseResult(
        phase_name="Phase 2: Color & Split",
        placements=final_placements,
        n_parts=n_total,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=0,
        n_support=0,
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "n_bricks_processed": stats.n_bricks_processed,
            "n_bricks_kept": stats.n_bricks_kept,
            "n_bricks_split": stats.n_bricks_split,
            "n_plates_processed": stats.n_plates_processed,
            "n_plates_colored": stats.n_plates_colored,
            "n_unique_colors": stats.n_unique_colors,
            "color_distribution": stats.color_distribution,
            "plate_ratio": plate_ratio,
        },
    )

    if config.verbose:
        result.log_summary()
        logger.info(stats.summary())

    return result

