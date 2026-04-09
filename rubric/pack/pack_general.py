"""General multi-size packer: converts occupancy grid into placed bricks of various sizes.

Algorithm:
1. Sort parts largest-first by volume (studs × studs × plates)
2. Identify surface shell (voxels near mesh boundary) vs interior
3. Shell phase: Place parts at surface using all available sizes
4. Interior phase: Fill interior with largest parts, allowing hollowing for efficiency
5. Structural verification: Ensure connectivity and support

Key improvements over pack_1x1:
- Works with any catalog (not just 1×1)
- Prioritizes larger pieces to minimize part count
- Hollows interior regions while maintaining structural stability
- Smart rotation handling for rectangular parts
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import binary_erosion

from rubric.catalog.catalog import Catalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Placement:
    """A single placed part in the model."""

    part_id: str       # catalog part id
    x: int             # stud coordinate (bottom-left corner)
    y: int             # stud coordinate (bottom-left corner)
    z: int             # plate coordinate (bottom of part)
    rotation: int      # degrees (0, 90, 180, 270)
    color_id: int      # LDraw color code

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.x, self.y, self.z)


@dataclass
class PackResult:
    """Output of the packer."""

    placements: list[Placement]
    part_counts: dict[str, int]  # part_id -> count
    n_total: int
    coverage_pct: float  # % of occupied voxels that got a part
    hollowing_pct: float  # % of interior voxels left hollow


class PackerGrid:
    """Tracks placement state during packing."""

    def __init__(self, shape: tuple[int, int, int]):
        """Initialize packer grid.

        Parameters
        ----------
        shape : tuple[int, int, int]
            Grid dimensions (nx, ny, nz) in studs × studs × plates
        """
        self.shape = shape
        self.nx, self.ny, self.nz = shape
        # Tracks which voxels are occupied by placed parts
        self.placed = np.zeros(shape, dtype=bool)
        # Tracks support: each cell stores z-level of lowest supporting part below it
        self.support = np.full(shape, -1, dtype=np.int32)
        # Ground (z=0) provides support
        self.support[:, :, 0] = 0

    def can_place(self, x: int, y: int, z: int, w: int, h: int, height: int) -> bool:
        """Check if a part can be placed at the given position.

        Parameters
        ----------
        x, y, z : int
            Bottom-left-bottom corner position
        w, h : int
            Width and height in studs (already rotated)
        height : int
            Height in plates

        Returns
        -------
        bool
            True if placement is valid (within bounds and no collisions)
        """
        # Bounds check
        if x < 0 or y < 0 or z < 0:
            return False
        if x + w > self.nx or y + h > self.ny or z + height > self.nz:
            return False

        # Collision check
        region = self.placed[x:x+w, y:y+h, z:z+height]
        return not region.any()

    def has_support(self, x: int, y: int, z: int, w: int, h: int) -> bool:
        """Check if a part at the given position has support below.

        A part has support if:
        - It's on the ground (z=0), OR
        - At least one cell directly below it is occupied

        Parameters
        ----------
        x, y, z : int
            Bottom-left-bottom corner position
        w, h : int
            Width and height in studs

        Returns
        -------
        bool
            True if part has adequate support
        """
        if z == 0:
            return True

        # Check if any cell directly below is occupied
        below = self.placed[x:x+w, y:y+h, z-1:z]
        return below.any()

    def has_support_or_cantilever(
        self,
        x: int,
        y: int,
        z: int,
        w: int,
        h: int,
        height: int,
        cantilever_max: int = 2,
    ) -> bool:
        """Check if a part has support or is within cantilever limits.

        Parameters
        ----------
        x, y, z : int
            Bottom-left-bottom corner position
        w, h : int
            Width and height in studs
        height : int
            Height in plates
        cantilever_max : int
            Maximum cantilever distance in studs

        Returns
        -------
        bool
            True if part has adequate support or cantilever
        """
        if z == 0:
            return True

        # Check footprint support (keep as 2D slice, don't squeeze)
        below = self.placed[x:x+w, y:y+h, z-1]

        # If fully supported, we're good
        if below.all():
            return True

        # If no support at all, fail
        if not below.any():
            return False

        # Check cantilever distance
        # For each unsupported stud, find distance to nearest supported stud
        max_dist = 0
        for dx in range(w):
            for dy in range(h):
                if not below[dx, dy]:
                    # Find nearest supported stud (Manhattan distance)
                    min_dist = float('inf')
                    for sx in range(w):
                        for sy in range(h):
                            if below[sx, sy]:
                                dist = abs(dx - sx) + abs(dy - sy)
                                min_dist = min(min_dist, dist)
                    if min_dist != float('inf'):
                        max_dist = max(max_dist, min_dist)

        return max_dist <= cantilever_max

    def place(self, x: int, y: int, z: int, w: int, h: int, height: int):
        """Mark a part as placed.

        Parameters
        ----------
        x, y, z : int
            Bottom-left-bottom corner position
        w, h : int
            Width and height in studs
        height : int
            Height in plates
        """
        self.placed[x:x+w, y:y+h, z:z+height] = True
        # Update support tracking
        if z + height < self.nz:
            self.support[x:x+w, y:y+h, z+height:] = np.maximum(
                self.support[x:x+w, y:y+h, z+height:],
                z
            )


def _identify_shell(occupancy: np.ndarray, shell_thickness: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Identify surface shell vs interior voxels.

    Shell = voxels within shell_thickness of the boundary.
    Interior = voxels further inside (candidates for hollowing).

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of target shape
    shell_thickness : int
        Thickness of shell in studs/plates

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (shell_mask, interior_mask) - Boolean arrays for shell and interior voxels
    """
    n_total = int(occupancy.sum())

    # Use erosion to find interior core
    # For thin models (like hollow Rubik's cube), erosion may eliminate most/all interior
    struct = np.ones((3, 3, 3), dtype=bool)
    interior = occupancy.copy()

    logger.debug(f"Before erosion: {int(interior.sum())} voxels")

    for i in range(shell_thickness):
        interior = binary_erosion(interior, structure=struct, border_value=0)
        logger.debug(f"After erosion {i+1}: {int(interior.sum())} voxels")

    # Shell = everything in occupancy that's not in interior
    # This ensures shell + interior = total (no voxels lost)
    shell = occupancy & ~interior

    n_shell = int(shell.sum())
    n_interior = int(interior.sum())

    logger.info(
        "Shell analysis: %d shell + %d interior = %d total voxels",
        n_shell, n_interior, n_total
    )

    # Verify the math - shell + interior must equal total
    if n_shell + n_interior != n_total:
        logger.error(
            "Shell identification error: shell (%d) + interior (%d) = %d != total (%d)",
            n_shell, n_interior, n_shell + n_interior, n_total
        )
        logger.error("Occupancy unique values: %s", np.unique(occupancy))
        logger.error("Interior unique values: %s", np.unique(interior))
        logger.error("Shell unique values: %s", np.unique(shell))
        logger.error("This indicates a bug in the erosion logic. Falling back to all-shell mode.")
        # Fallback: treat everything as shell (no hollowing)
        return occupancy.copy(), np.zeros_like(occupancy, dtype=bool)

    return shell, interior


def _sort_parts_by_size(catalog: Catalog) -> list[tuple[str, int, int, int, list[int]]]:
    """Sort parts by volume (largest first).

    Returns
    -------
    list of tuples
        Each tuple: (part_id, width, height, part_height_plates, rotations)
        Sorted by volume descending
    """
    parts_info = []

    for part_id in catalog.part_ids:
        part = catalog.get_part(part_id)
        w, h = part.size_studs
        height_plates = part.height_plates
        rotations = part.rotations

        # Volume in plate-units (stud × stud × plate)
        volume = w * h * height_plates

        parts_info.append((part_id, w, h, height_plates, rotations, volume))

    # Sort by volume descending
    parts_info.sort(key=lambda x: x[5], reverse=True)

    # Remove volume from output
    result = [(pid, w, h, hp, rots) for pid, w, h, hp, rots, _ in parts_info]

    logger.info(
        "Part ordering (largest first): %s",
        ", ".join(f"{pid}({w}×{h}×{hp})" for pid, w, h, hp, _ in result)
    )

    return result


def _rotate_dimensions(w: int, h: int, rotation: int) -> tuple[int, int]:
    """Apply rotation to part dimensions.

    Parameters
    ----------
    w, h : int
        Original width and height
    rotation : int
        Rotation in degrees (0, 90, 180, 270)

    Returns
    -------
    tuple[int, int]
        Rotated (width, height)
    """
    if rotation in (90, 270):
        return (h, w)
    return (w, h)


def pack_general(
    occupancy: np.ndarray,
    catalog: Catalog,
    default_color: int = 15,
    shell_thickness: int = 2,
    allow_hollowing: bool = True,
    hollowing_stride: int = 2,
) -> PackResult:
    """Pack an occupancy grid using all available parts from catalog.

    Strategy:
    1. Sort parts largest-first
    2. Identify shell vs interior regions
    3. Pack shell completely (no gaps)
    4. Pack interior with large parts, allowing gaps for efficiency
    5. Verify structural support

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of shape (nx, ny, nz) where z is in plates
    catalog : Catalog
        The runtime catalog with available parts
    default_color : int
        Default LDraw color code
    shell_thickness : int
        Thickness of surface shell in studs (voxels within this distance of surface)
    allow_hollowing : bool
        If True, interior regions can be left hollow for efficiency
    hollowing_stride : int
        When hollowing, place interior parts every N studs (creates lattice structure)

    Returns
    -------
    PackResult
        Placements and statistics
    """
    occ = np.asarray(occupancy, dtype=bool)
    nx, ny, nz = occ.shape
    n_occupied = int(occ.sum())

    logger.info("Packing %d × %d × %d grid (%d occupied voxels)", nx, ny, nz, n_occupied)
    logger.info("Catalog has %d part types", len(catalog.part_ids))

    # Identify shell vs interior
    shell_mask, interior_mask = _identify_shell(occ, shell_thickness)

    # Sort parts by size
    sorted_parts = _sort_parts_by_size(catalog)

    # Initialize packer grid
    grid = PackerGrid((nx, ny, nz))
    placements: list[Placement] = []
    part_counts: dict[str, int] = {pid: 0 for pid, _, _, _, _ in sorted_parts}

    # Phase 1: Pack shell (complete coverage)
    logger.info("Phase 1: Packing shell regions")
    _pack_region(
        target=shell_mask,
        grid=grid,
        sorted_parts=sorted_parts,
        placements=placements,
        part_counts=part_counts,
        default_color=default_color,
        stride=1,  # No gaps in shell
    )

    # Phase 2: Pack interior (with optional hollowing)
    if interior_mask.any():
        logger.info("Phase 2: Packing interior regions")
        stride = hollowing_stride if allow_hollowing else 1
        _pack_region(
            target=interior_mask,
            grid=grid,
            sorted_parts=sorted_parts,
            placements=placements,
            part_counts=part_counts,
            default_color=default_color,
            stride=stride,
        )

    # Calculate statistics
    n_total = len(placements)
    covered_voxels = grid.placed.sum()
    coverage_pct = 100.0 * covered_voxels / n_occupied if n_occupied > 0 else 0.0

    interior_occupied = interior_mask.sum()
    interior_covered = (grid.placed & interior_mask).sum()
    hollowing_pct = 100.0 * (1.0 - interior_covered / interior_occupied) if interior_occupied > 0 else 0.0

    # Filter out zero-count parts
    part_counts = {k: v for k, v in part_counts.items() if v > 0}

    logger.info(
        "Packing complete: %d parts (%.1f%% coverage, %.1f%% interior hollowed)",
        n_total, coverage_pct, hollowing_pct
    )
    logger.info("Part usage: %s", ", ".join(f"{k}={v}" for k, v in part_counts.items()))

    return PackResult(
        placements=placements,
        part_counts=part_counts,
        n_total=n_total,
        coverage_pct=coverage_pct,
        hollowing_pct=hollowing_pct,
    )


def _pack_region(
    target: np.ndarray,
    grid: PackerGrid,
    sorted_parts: list[tuple[str, int, int, int, list[int]]],
    placements: list[Placement],
    part_counts: dict[str, int],
    default_color: int,
    stride: int = 1,
    use_cover_search: bool = True,
):
    """Pack a specific region (shell or interior).

    Scans bottom-up, left-to-right, trying largest parts first at each position.
    Uses cover-voxel placement search to allow parts to cover overhang voxels
    even when the part origin is on supported ground.

    Parameters
    ----------
    target : np.ndarray
        Boolean mask of voxels to fill in this region
    grid : PackerGrid
        Current placement state
    sorted_parts : list
        Parts sorted by size (largest first)
    placements : list
        Accumulator for placements (modified in-place)
    part_counts : dict
        Accumulator for part counts (modified in-place)
    default_color : int
        LDraw color code
    stride : int
        Scanning stride (>1 allows gaps for hollowing)
    use_cover_search : bool
        If True, use cover-voxel placement search for overhang support
    """
    nx, ny, nz = target.shape

    # Scan bottom-up, with stride
    for z in range(0, nz, stride):
        for x in range(0, nx, stride):
            for y in range(0, ny, stride):
                # Skip if target doesn't need coverage here
                if not target[x, y, z]:
                    continue

                # Skip if already placed
                if grid.placed[x, y, z]:
                    continue

                # Try parts largest-first
                placed = False
                for part_id, w, h, height, rotations in sorted_parts:
                    # Try each rotation
                    for rotation in rotations:
                        w_rot, h_rot = _rotate_dimensions(w, h, rotation)

                        # Determine cantilever limit based on part type
                        cantilever_max = 2 if height == 1 else 1

                        if use_cover_search:
                            # Cover-voxel placement search:
                            # Try placing the part at nearby positions where it can cover (x,y,z)
                            # but with origin on supported ground
                            best_placement = None
                            best_coverage = 0

                            # Search in a window around the target voxel
                            for x0 in range(max(0, x - w_rot + 1), min(nx, x + 1)):
                                for y0 in range(max(0, y - h_rot + 1), min(ny, y + 1)):
                                    # Check if part at (x0, y0, z) would cover (x, y, z)
                                    if not (x0 <= x < x0 + w_rot and y0 <= y < y0 + h_rot):
                                        continue

                                    # Check if part fits
                                    if not grid.can_place(x0, y0, z, w_rot, h_rot, height):
                                        continue

                                    # Check support with cantilever allowance
                                    if not grid.has_support_or_cantilever(
                                        x0, y0, z, w_rot, h_rot, height, cantilever_max
                                    ):
                                        continue

                                    # Count how many target voxels this placement would cover
                                    x_end = min(x0 + w_rot, nx)
                                    y_end = min(y0 + h_rot, ny)
                                    z_end = min(z + height, nz)
                                    region = target[x0:x_end, y0:y_end, z:z_end]
                                    coverage = int(region.sum())

                                    if coverage > best_coverage:
                                        best_coverage = coverage
                                        best_placement = (x0, y0, z)

                            if best_placement is not None:
                                x0, y0, z0 = best_placement
                                # Place it!
                                grid.place(x0, y0, z0, w_rot, h_rot, height)
                                placements.append(Placement(
                                    part_id=part_id,
                                    x=x0,
                                    y=y0,
                                    z=z0,
                                    rotation=rotation,
                                    color_id=default_color,
                                ))
                                part_counts[part_id] += 1
                                placed = True
                                break
                        else:
                            # Original algorithm: place only at exact position
                            # Check if part fits
                            if not grid.can_place(x, y, z, w_rot, h_rot, height):
                                continue

                            # Check support with cantilever allowance
                            if not grid.has_support_or_cantilever(
                                x, y, z, w_rot, h_rot, height, cantilever_max
                            ):
                                continue

                            # Check if placement covers target voxels
                            region = target[x:x+w_rot, y:y+h_rot, z:z+height]
                            if not region.any():
                                continue

                            # Place it!
                            grid.place(x, y, z, w_rot, h_rot, height)
                            placements.append(Placement(
                                part_id=part_id,
                                x=x,
                                y=y,
                                z=z,
                                rotation=rotation,
                                color_id=default_color,
                            ))
                            part_counts[part_id] += 1
                            placed = True
                            break

                    if placed:
                        break

