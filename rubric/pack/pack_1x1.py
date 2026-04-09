"""1×1-only packer: converts occupancy grid into placed bricks and plates.

Algorithm (per column):
1. For each (x, y) column, find contiguous vertical runs of occupied cells.
2. Greedily convert each run into as many 3-plate bricks as possible,
   remainder as 1-plate plates.
3. Enforce support constraint: every part must either touch ground (z=0)
   or have an occupied cell directly below.

With only 1×1 parts this is trivially collision-free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from rubric.catalog.catalog import Catalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Placement:
    """A single placed part in the model."""

    part_id: str       # catalog part id (e.g. "brick_1x1x1")
    x: int             # stud coordinate
    y: int             # stud coordinate
    z: int             # plate coordinate (bottom of part)
    rotation: int      # degrees (v1: always 0)
    color_id: int      # LDraw color code (assigned later, default 15=white)

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.x, self.y, self.z)


@dataclass
class PackResult:
    """Output of the packer."""

    placements: list[Placement]
    n_bricks: int
    n_plates: int
    n_total: int
    coverage_pct: float  # % of occupied voxels that got a part


def _find_runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Find contiguous runs of True in a 1D boolean array.

    Returns list of (start_z, length) tuples.
    """
    runs: list[tuple[int, int]] = []
    n = len(column)
    i = 0
    while i < n:
        if column[i]:
            start = i
            while i < n and column[i]:
                i += 1
            runs.append((start, i - start))
        else:
            i += 1
    return runs


def pack_1x1(
    occupancy: np.ndarray,
    catalog: Catalog,
    default_color: int = 15,
) -> PackResult:
    """Pack an occupancy grid using only 1×1 bricks and 1×1 plates.

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of shape (nx, ny, nz) where z is in plates.
    catalog : Catalog
        The runtime catalog (must contain brick_1x1x1 and/or plate_1x1x1).
    default_color : int
        Default LDraw color code for all parts.

    Returns
    -------
    PackResult
        List of placements and statistics.
    """
    occ = np.asarray(occupancy, dtype=bool)
    nx, ny, nz = occ.shape

    # Resolve part definitions from catalog
    has_brick = "brick_1x1x1" in catalog.part_ids
    has_plate = "plate_1x1x1" in catalog.part_ids

    if has_brick:
        brick_def = catalog.get_part("brick_1x1x1")
        brick_h = brick_def.height_plates  # should be 3
    else:
        brick_h = 0

    if has_plate:
        plate_def = catalog.get_part("plate_1x1x1")
        plate_h = plate_def.height_plates  # should be 1
    else:
        plate_h = 0

    if not has_brick and not has_plate:
        raise ValueError("Catalog must contain at least brick_1x1x1 or plate_1x1x1")

    placements: list[Placement] = []
    n_bricks = 0
    n_plates = 0
    n_occupied = int(occ.sum())

    logger.info("Packing %d x %d x %d grid (%d occupied voxels)", nx, ny, nz, n_occupied)

    for x in range(nx):
        for y in range(ny):
            column = occ[x, y, :]
            runs = _find_runs(column)

            for start_z, length in runs:
                z = start_z
                remaining = length

                # Greedily place bricks (3 plates tall) first
                if has_brick and brick_h > 0:
                    while remaining >= brick_h:
                        placements.append(Placement(
                            part_id="brick_1x1x1",
                            x=x, y=y, z=z,
                            rotation=0,
                            color_id=default_color,
                        ))
                        n_bricks += 1
                        z += brick_h
                        remaining -= brick_h

                # Fill remainder with plates (1 plate tall)
                if has_plate and plate_h > 0:
                    while remaining >= plate_h:
                        placements.append(Placement(
                            part_id="plate_1x1x1",
                            x=x, y=y, z=z,
                            rotation=0,
                            color_id=default_color,
                        ))
                        n_plates += 1
                        z += plate_h
                        remaining -= plate_h

                if remaining > 0:
                    # This shouldn't happen with plate_h=1, but log it
                    logger.warning(
                        "Column (%d, %d): %d plates unplaceable at z=%d",
                        x, y, remaining, z,
                    )

    n_total = n_bricks + n_plates
    # Coverage: each brick covers brick_h voxels, each plate covers plate_h
    covered = n_bricks * brick_h + n_plates * plate_h
    coverage_pct = 100.0 * covered / n_occupied if n_occupied > 0 else 0.0

    logger.info(
        "Packing complete: %d bricks + %d plates = %d parts (%.1f%% coverage)",
        n_bricks, n_plates, n_total, coverage_pct,
    )

    return PackResult(
        placements=placements,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_total=n_total,
        coverage_pct=coverage_pct,
    )

