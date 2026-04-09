"""Phase 4: Slope Placement — Math-Driven Surface Normal Matching.

This module implements slope placement for the multi-pass V2 pipeline using
mathematical surface normal computation and angle matching.

Key Features:
- Computes mesh surface normals at voxel positions
- Matches surface angles to available slope parts
- Supports two placement modes: replace and extend
- Handles slope rotation to align with surface direction
- Preserves colors from previous phases

Algorithm Overview:
1. Find all exposed surface voxels (from PlacementGrid)
2. For each surface voxel:
   a. Compute mesh surface normal at voxel position
   b. Calculate angle from vertical (θ) and direction (φ)
   c. Match to available slope parts by angle
   d. Compute rotation to align slope with surface
   e. Try placement (replace mode or extend mode)
   f. Place slope if successful
3. Return updated grid with slopes placed
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog, PartDef
    from rubric.io.mesh_load import GridTransform, MeshData
    from rubric.pack.pack_1x1 import Placement
    from rubric.pack.pack_multipass import MultipassConfig, PhaseResult
    from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Surface Normal Computation
# ---------------------------------------------------------------------------


def compute_surface_normal_at_voxel(
    mesh: MeshData,
    grid_transform: GridTransform,
    x: int,
    y: int,
    z: int,
    face_normal: tuple[int, int, int] = (0, 0, 1),
) -> np.ndarray | None:
    """Compute the mesh surface normal at a voxel position.

    Uses the exposed face center to query the nearest triangle on the mesh
    surface and returns that triangle's normal vector.

    Parameters
    ----------
    mesh : MeshData
        Input mesh with vertices, faces, and normals
    grid_transform : GridTransform
        Transform from grid coordinates to world coordinates
    x, y, z : int
        Voxel grid coordinates
    face_normal : tuple[int, int, int]
        Which face is exposed (±1 in x, y, or z direction)

    Returns
    -------
    np.ndarray | None
        Surface normal as (nx, ny, nz) unit vector, or None if query fails
    """
    try:
        import trimesh
    except ImportError:
        logger.warning("trimesh not available — cannot compute surface normals")
        return None

    # Compute world-space position of the exposed face center
    face_center_mm = grid_transform.grid_face_center_mm(x, y, z, face_normal)

    # Build trimesh object for nearest-point query
    if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        logger.warning("Mesh missing vertices or faces")
        return None

    try:
        tri = trimesh.Trimesh(
            vertices=mesh.vertices, faces=mesh.faces, process=False, validate=False
        )

        # Find nearest point on mesh surface
        closest_points, distances, face_indices = tri.nearest.on_surface([face_center_mm])

        if len(face_indices) == 0:
            return None

        face_idx = face_indices[0]

        # Return the face normal of the nearest triangle
        if hasattr(tri, "face_normals") and face_idx < len(tri.face_normals):
            normal = tri.face_normals[face_idx]
            # Ensure it's a unit vector
            norm = np.linalg.norm(normal)
            if norm > 0:
                return normal / norm
            return normal
        else:
            return None

    except Exception as e:
        logger.debug("Failed to compute surface normal: %s", e)
        return None


# ---------------------------------------------------------------------------
# Angle Computation
# ---------------------------------------------------------------------------


def compute_surface_angles(normal: np.ndarray) -> tuple[float, float]:
    """Compute angle from vertical and direction from surface normal.

    Parameters
    ----------
    normal : np.ndarray
        Surface normal as (nx, ny, nz) unit vector

    Returns
    -------
    tuple[float, float]
        (theta, phi) where:
        - theta: angle from vertical in degrees (0° = flat top, 90° = vertical wall)
        - phi: direction in XY plane in degrees (0° = +X, 90° = +Y, etc.)
    """
    nx, ny, nz = normal

    # Angle from vertical: θ = arccos(|nz|)
    # |nz| = 1 → θ = 0° (horizontal surface)
    # |nz| = 0 → θ = 90° (vertical surface)
    theta_rad = np.arccos(np.clip(abs(nz), 0.0, 1.0))
    theta_deg = np.degrees(theta_rad)

    # Direction in XY plane: φ = atan2(ny, nx)
    phi_rad = np.arctan2(ny, nx)
    phi_deg = np.degrees(phi_rad)

    return theta_deg, phi_deg


def compute_angle_from_vertical(normal: np.ndarray) -> float:
    """Compute angle from vertical for a surface normal.

    Convenience wrapper around :func:`compute_surface_angles` that returns
    only the theta component.

    Parameters
    ----------
    normal : np.ndarray
        Surface normal as (nx, ny, nz) unit vector.

    Returns
    -------
    float
        Angle from vertical in degrees (0° = flat top, 90° = vertical wall).
    """
    theta, _phi = compute_surface_angles(normal)
    return theta


def compute_direction_angle(normal: np.ndarray) -> float:
    """Compute direction angle in the XY plane for a surface normal.

    Convenience wrapper around :func:`compute_surface_angles` that returns
    only the phi component.

    Parameters
    ----------
    normal : np.ndarray
        Surface normal as (nx, ny, nz) unit vector.

    Returns
    -------
    float
        Direction in XY plane in degrees (0° = +X, 90° = +Y, etc.).
    """
    _theta, phi = compute_surface_angles(normal)
    return phi


# ---------------------------------------------------------------------------
# Slope Matching
# ---------------------------------------------------------------------------


@dataclass
class SlopeCandidate:
    """A candidate slope part that might match a surface.

    Parameters
    ----------
    part_def : PartDef
        Part definition from catalog
    angle_error : float
        Absolute difference between surface angle and slope angle (degrees)
    rotation : int
        Rotation in degrees (0, 90, 180, 270) to align with surface
    """

    part_def: PartDef
    angle_error: float
    rotation: int


def find_matching_slopes(
    surface_theta: float,
    surface_phi: float,
    catalog: Catalog,
    config: MultipassConfig,
) -> list[SlopeCandidate]:
    """Find slope parts that match the surface angle.

    Parameters
    ----------
    surface_theta : float
        Surface angle from vertical (degrees)
    surface_phi : float
        Surface direction in XY plane (degrees)
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    list[SlopeCandidate]
        List of matching slopes, sorted by angle error (best first)
    """
    # Filter surfaces by angle range
    if surface_theta < config.slope_min_surface_angle_deg:
        return []  # Too flat
    if surface_theta > config.slope_max_surface_angle_deg:
        return []  # Too steep

    candidates: list[SlopeCandidate] = []

    # Iterate through catalog parts
    for part_id in catalog.part_ids:
        part = catalog.get_part(part_id)

        # Skip non-slope parts
        if not hasattr(part, "slope_angle") or part.slope_angle is None:
            continue

        # Slope angle is measured from horizontal
        # Convert to angle from vertical for comparison
        slope_angle_from_horizontal = part.slope_angle
        slope_theta_from_vertical = 90.0 - slope_angle_from_horizontal

        # Check if slope angle matches surface angle within tolerance
        angle_error = abs(surface_theta - slope_theta_from_vertical)

        if angle_error <= config.slope_angle_tolerance_deg:
            # Compute rotation to align slope with surface direction
            rotation = compute_slope_rotation(part, surface_phi)

            candidates.append(
                SlopeCandidate(
                    part_def=part,
                    angle_error=angle_error,
                    rotation=rotation,
                )
            )

    # Sort by angle error (best match first), then by volume (prefer larger slopes)
    candidates.sort(key=lambda c: (c.angle_error, -c.part_def.volume))

    return candidates


def compute_slope_rotation(part: PartDef, surface_phi: float) -> int:
    """Compute the rotation needed to align slope with surface direction.

    The slope's low end should face the direction the surface descends,
    which is the direction of the surface normal projected onto XY plane.

    Parameters
    ----------
    part : PartDef
        Slope part definition
    surface_phi : float
        Surface direction in degrees (0° = +X, 90° = +Y, etc.)

    Returns
    -------
    int
        Rotation in degrees (0, 90, 180, 270)
    """
    if not hasattr(part, "slope_direction") or part.slope_direction is None:
        return 0

    # Map slope_direction to its natural bearing at rotation=0
    # Convention: slope_direction indicates which edge is LOW
    direction_bearings = {
        "front": 270,  # Low end at -Y → faces -Y → bearing 270°
        "back": 90,  # Low end at +Y → faces +Y → bearing 90°
        "left": 180,  # Low end at -X → faces -X → bearing 180°
        "right": 0,  # Low end at +X → faces +X → bearing 0°
        "south": 270,  # Alias for front
        "north": 90,  # Alias for back
        "west": 180,  # Alias for left
        "east": 0,  # Alias for right
    }

    base_bearing = direction_bearings.get(part.slope_direction.lower(), 0)

    # Required rotation: surface_phi is the outward normal direction, but the
    # slope's low end should face downhill (opposite to normal), so add 180°.
    # Normalize to [0, 360)
    delta = (surface_phi + 180 - base_bearing) % 360

    # Snap to nearest 90°
    rotation = int(round(delta / 90.0)) * 90 % 360

    # Verify this rotation is allowed by the catalog
    if rotation not in part.rotations:
        # Find nearest allowed rotation
        allowed = sorted(
            part.rotations, key=lambda r: min(abs(r - rotation), 360 - abs(r - rotation))
        )
        rotation = allowed[0] if allowed else 0

    return rotation


# ---------------------------------------------------------------------------
# Slope Placement Modes
# ---------------------------------------------------------------------------


def try_replace_mode(
    grid: PlacementGrid,
    catalog: Catalog,
    x: int,
    y: int,
    z: int,
    slope: SlopeCandidate,
) -> Placement | None:
    """Try to place a slope by replacing the existing 1×1 part.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    catalog : Catalog
        Part catalog
    x, y, z : int
        Position of the 1×1 part to replace
    slope : SlopeCandidate
        Slope candidate to place

    Returns
    -------
    Placement | None
        The slope placement if successful, None otherwise
    """
    # Find the existing part at this position
    existing_idx = grid.part_idx[x, y, z]
    if existing_idx < 0:
        return None

    existing = grid.placements[existing_idx]
    if existing is None:
        return None

    # Get slope dimensions
    w, d = slope.part_def.width, slope.part_def.depth
    if slope.rotation in (90, 270):
        w, d = d, w
    h = slope.part_def.height_plates

    # Check bounds
    if x + w > grid.shape[0] or y + d > grid.shape[1] or z + h > grid.shape[2]:
        return None

    # Remove existing part
    try:
        removed = grid.remove(existing_idx, catalog)
    except (ValueError, IndexError):
        return None

    # Try to place slope
    from rubric.pack.pack_1x1 import Placement

    slope_placement = Placement(
        part_id=slope.part_def.id,
        x=x,
        y=y,
        z=z,
        rotation=slope.rotation,
        color_id=removed.color_id,  # Inherit color
    )

    # Check if we can place it
    if grid.can_place(slope.part_def.id, x, y, z, slope.rotation, catalog):
        # Check support
        if grid.has_support(x, y, z, w, d):
            try:
                grid.place(slope_placement, catalog)
                return slope_placement
            except ValueError:
                pass

    # Failed to place slope — restore original part
    try:
        grid.place(removed, catalog)
    except ValueError:
        logger.warning("Failed to restore part at (%d, %d, %d) after failed slope placement", x, y, z)

    return None


def try_extend_mode(
    grid: PlacementGrid,
    catalog: Catalog,
    x: int,
    y: int,
    z: int,
    slope: SlopeCandidate,
    config: MultipassConfig,
) -> Placement | None:
    """Try to place a slope on top of the existing 1×1 part (extend mode).

    This mode adds geometry beyond the voxel grid boundary by placing
    the slope on top of an existing part.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    catalog : Catalog
        Part catalog
    x, y, z : int
        Position of the base 1×1 part
    slope : SlopeCandidate
        Slope candidate to place
    config : MultipassConfig
        Configuration (checks slope_extend_beyond_grid)

    Returns
    -------
    Placement | None
        The slope placement if successful, None otherwise
    """
    if not config.slope_extend_beyond_grid:
        return None

    # Find the existing part at this position
    existing_idx = grid.part_idx[x, y, z]
    if existing_idx < 0:
        return None

    existing = grid.placements[existing_idx]
    if existing is None:
        return None

    # Get existing part height
    existing_part = catalog.get_part(existing.part_id)
    existing_height = existing_part.height_plates

    # Place slope on top of existing part
    slope_z = z + existing_height

    # Get slope dimensions
    w, d = slope.part_def.width, slope.part_def.depth
    if slope.rotation in (90, 270):
        w, d = d, w
    h = slope.part_def.height_plates

    # Check bounds (allow extending beyond grid in Z if configured)
    if x + w > grid.shape[0] or y + d > grid.shape[1]:
        return None

    if slope_z + h > grid.shape[2]:
        # Extending beyond grid in Z — only allow if no collision
        # Check up to grid boundary
        max_z = min(slope_z + h, grid.shape[2])
        if grid.occupied[x : x + w, y : y + d, slope_z : max_z].any():
            return None
    else:
        # Within grid — normal collision check
        if not grid.can_place(slope.part_def.id, x, y, slope_z, slope.rotation, catalog):
            return None

    # Check if this voxel is at the top of a column (no occupied voxel above)
    if z + existing_height < grid.shape[2]:
        if grid.occupied[x, y, z + existing_height]:
            return None  # Something already on top

    # Create slope placement
    from rubric.pack.pack_1x1 import Placement

    slope_placement = Placement(
        part_id=slope.part_def.id,
        x=x,
        y=y,
        z=slope_z,
        rotation=slope.rotation,
        color_id=existing.color_id,  # Inherit color from base
    )

    # Place the slope
    try:
        grid.place(slope_placement, catalog)
        return slope_placement
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Main Phase 4 Function
# ---------------------------------------------------------------------------


def phase4_slope_placement(
    grid: PlacementGrid,
    mesh: MeshData,
    grid_transform: GridTransform,
    catalog: Catalog,
    config: MultipassConfig,
) -> PhaseResult:
    """Phase 4: Place slopes on angled surfaces using surface normal matching.

    Algorithm:
    1. Find all exposed surface voxels
    2. For each surface voxel:
       a. Compute mesh surface normal
       b. Calculate angle from vertical and direction
       c. Find matching slope parts
       d. Try placement (replace mode, then extend mode)
       e. Place slope if successful
    3. Return updated grid with slopes placed

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid (modified in-place)
    mesh : MeshData
        Input mesh with geometry
    grid_transform : GridTransform
        Grid-to-world transform
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    PhaseResult
        Phase result with metrics and timing
    """
    from rubric.pack.pack_multipass import PhaseResult

    start_time = time.perf_counter()

    if config.verbose:
        logger.info("Phase 4: Slope placement (surface normal matching)")

    # Step 1: Find all exposed surface voxels
    surface_mask = grid.find_exposed_surface()
    surface_voxels = np.argwhere(surface_mask)

    if config.verbose:
        logger.info("  Found %d exposed surface voxels", len(surface_voxels))

    # Track placements
    n_slopes_placed = 0
    n_replace_mode = 0
    n_extend_mode = 0
    slope_type_counts: dict[str, int] = {}
    angle_histogram: dict[str, int] = {}

    # Step 2: Process each surface voxel
    for voxel_idx, (x, y, z) in enumerate(surface_voxels):
        if config.verbose and voxel_idx % 1000 == 0 and voxel_idx > 0:
            logger.info("  Processed %d/%d surface voxels", voxel_idx, len(surface_voxels))

        # Check if this voxel still exists (might have been replaced)
        if not grid.occupied[x, y, z]:
            continue

        # Get the part at this position
        part_idx = grid.part_idx[x, y, z]
        if part_idx < 0:
            continue

        placement = grid.placements[part_idx]
        if placement is None:
            continue

        # Only process 1×1 parts (not already-placed slopes or support)
        part = catalog.get_part(placement.part_id)
        if part.width != 1 or part.depth != 1:
            continue
        if hasattr(part, "slope_angle") and part.slope_angle is not None:
            continue  # Already a slope

        # Determine which face is exposed (primary exposed face)
        # For simplicity, assume +Z (top) is primary
        # TODO: Detect actual exposed face direction
        face_normal = (0, 0, 1)

        # Compute surface normal at this voxel
        normal = compute_surface_normal_at_voxel(
            mesh, grid_transform, x, y, z, face_normal
        )

        if normal is None:
            continue

        # Compute angles
        theta, phi = compute_surface_angles(normal)

        # Track angle distribution
        angle_bucket = f"{int(theta // 15) * 15}-{int(theta // 15) * 15 + 15}°"
        angle_histogram[angle_bucket] = angle_histogram.get(angle_bucket, 0) + 1

        # Find matching slopes
        candidates = find_matching_slopes(theta, phi, catalog, config)

        if not candidates:
            continue

        # Try to place the best matching slope
        placed = False

        for candidate in candidates:
            # Try replace mode first
            slope_placement = try_replace_mode(grid, catalog, x, y, z, candidate)
            if slope_placement:
                n_slopes_placed += 1
                n_replace_mode += 1
                slope_type_counts[slope_placement.part_id] = (
                    slope_type_counts.get(slope_placement.part_id, 0) + 1
                )
                placed = True
                break

            # Try extend mode
            slope_placement = try_extend_mode(grid, catalog, x, y, z, candidate, config)
            if slope_placement:
                n_slopes_placed += 1
                n_extend_mode += 1
                slope_type_counts[slope_placement.part_id] = (
                    slope_type_counts.get(slope_placement.part_id, 0) + 1
                )
                placed = True
                break

        if placed and config.verbose and n_slopes_placed % 100 == 0:
            logger.info("  Placed %d slopes so far", n_slopes_placed)

    # Calculate final metrics
    final_placements = grid.to_placement_list()
    n_total = len(final_placements)

    # Count part types
    n_bricks = sum(1 for p in final_placements if "brick" in p.part_id.lower())
    n_plates = sum(1 for p in final_placements if "plate" in p.part_id.lower())
    n_slopes = sum(1 for p in final_placements if "slope" in p.part_id.lower())
    n_support = sum(
        1 for p in final_placements if p.color_id == config.support_color_id
    )

    # Coverage (unchanged from input)
    coverage_pct = 100.0  # Slopes replace parts, don't change coverage

    elapsed = time.perf_counter() - start_time

    result = PhaseResult(
        phase_name="Phase 4: Slope Placement",
        placements=final_placements,
        n_parts=n_total,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=n_slopes,
        n_support=n_support,
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "n_slopes_placed": n_slopes_placed,
            "n_replace_mode": n_replace_mode,
            "n_extend_mode": n_extend_mode,
            "slope_type_counts": slope_type_counts,
            "angle_histogram": angle_histogram,
            "n_surface_voxels": len(surface_voxels),
        },
    )

    if config.verbose:
        result.log_summary()
        logger.info("  Slope placement details:")
        logger.info("    Replace mode: %d", n_replace_mode)
        logger.info("    Extend mode: %d", n_extend_mode)
        for slope_id, count in sorted(slope_type_counts.items()):
            logger.info("    %s: %d", slope_id, count)

    return result

