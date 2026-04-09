"""Frontier-based candidate generator for optimization solver.

**Phase 3 (TDD Task 3.1)**: Generates candidate part placements at the frontier
of the current partial solution.

Algorithm from TDD §7:
1. Identify frontier voxels (empty voxels adjacent to placed parts)
2. For each frontier voxel:
   a. Query legal universe for parts that can fit
   b. Check collision with existing placements
   c. Check structural support (stud connections or z=0)
   d. Score candidate by objective function
3. Return ranked list of candidates

Color Convention
----------------
All color integers in this module are **LDraw color codes**.  BrickLink IDs
are converted to LDraw codes once at catalog-ingestion time
(``rubric.catalog.ingest``).  ``PartDef.available_colors`` is therefore a
``frozenset[int]`` of LDraw codes (or ``None`` = any color allowed).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import PartDef
    from rubric.catalog.universe import LegalUniverse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """A candidate part placement.

    From TDD §7.2.

    All color fields use **LDraw color codes** (the single color ID system
    used throughout the pipeline).
    """
    part: PartDef
    position: tuple[int, int, int]  # (x, y, z) in grid coordinates
    rotation: int  # 0, 90, 180, 270 degrees
    color: int  # LDraw color code

    # Scoring
    coverage_score: float = 0.0  # How many target voxels this covers
    cost_score: float = 0.0  # Cost efficiency score
    structural_score: float = 0.0  # Structural quality bonus
    surface_score: float = 0.0  # Surface quality score
    aesthetic_score: float = 0.0  # Aesthetic quality score
    cost_penalty: float = 0.0  # Cost penalty (legacy)
    total_score: float = 0.0  # Combined score

    # Metadata
    covered_voxels: np.ndarray | None = None  # Boolean mask of covered voxels


@dataclass
class SolverState:
    """Current state of the solver.

    From TDD §7.3.
    """
    target_grid: object  # FeatureVoxelGrid
    placements: list[Candidate]
    occupied_grid: np.ndarray  # Boolean grid of placed voxels
    remaining_grid: np.ndarray  # Boolean grid of remaining target voxels
    frontier_voxels: set[tuple[int, int, int]]  # Current frontier
    coverage_ratio: float
    total_cost: float
    n_parts: int
    legal_universe: object  # LegalUniverse

    def is_frontier_voxel(self, x: int, y: int, z: int) -> bool:
        """Determine if a voxel at (x, y, z) is on the frontier."""
        if self.occupied_grid[x, y, z]:
            return False

        neighbors = [
            (x+1, y, z), (x-1, y, z), (x, y+1, z), (x, y-1, z),
            (x, y, z+1), (x, y, z-1)
        ]

        for nx, ny, nz in neighbors:
            if (0 <= nx < self.occupied_grid.shape[0]) and \
               (0 <= ny < self.occupied_grid.shape[1]) and \
               (0 <= nz < self.occupied_grid.shape[2]) and \
               self.occupied_grid[nx, ny, nz]:
                return True

        return False


# ---------------------------------------------------------------------------
# Frontier Computation
# ---------------------------------------------------------------------------

def compute_frontier(
    target_grid: np.ndarray,
    occupied_grid: np.ndarray,
    max_frontier_size: int = 1000,
) -> set[tuple[int, int, int]]:
    """Compute frontier voxels.

    Frontier = target voxels that are adjacent to occupied voxels or at z=0.

    Parameters
    ----------
    target_grid : np.ndarray
        Boolean target occupancy grid
    occupied_grid : np.ndarray
        Boolean grid of already-placed voxels
    max_frontier_size : int
        Maximum number of frontier voxels to return

    Returns
    -------
    set[tuple[int, int, int]]
        Set of frontier voxel positions
    """
    remaining = target_grid & ~occupied_grid
    frontier: set[tuple[int, int, int]] = set()

    # Ground layer voxels are always frontier
    for x in range(remaining.shape[0]):
        for y in range(remaining.shape[1]):
            if remaining[x, y, 0]:
                frontier.add((x, y, 0))
                if len(frontier) >= max_frontier_size:
                    return frontier

    # Voxels adjacent to occupied voxels
    if occupied_grid.any():
        for x in range(remaining.shape[0]):
            for y in range(remaining.shape[1]):
                for z in range(remaining.shape[2]):
                    if not remaining[x, y, z]:
                        continue

                    # Check 6-connected neighbors
                    for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        nx, ny, nz = x+dx, y+dy, z+dz
                        if (0 <= nx < occupied_grid.shape[0] and
                            0 <= ny < occupied_grid.shape[1] and
                            0 <= nz < occupied_grid.shape[2] and
                            occupied_grid[nx, ny, nz]):
                            frontier.add((x, y, z))
                            break

                    if len(frontier) >= max_frontier_size:
                        return frontier

    return frontier


# ---------------------------------------------------------------------------
# Candidate Generation
# ---------------------------------------------------------------------------

def generate_candidates(
    state: SolverState,
    max_candidates: int = 100,
    color_palette: list[int] | None = None,
) -> list[Candidate]:
    """Generate candidate placements at the frontier.

    Algorithm from TDD §7.5:
    1. Compute frontier voxels
    2. For each frontier voxel:
       a. Query parts that can fit at this position
       b. For each part and rotation:
          - Check collision
          - Check structural support
          - Score candidate
    3. Sort by score and return top N

    Parameters
    ----------
    state : SolverState
        Current solver state
    max_candidates : int
        Maximum number of candidates to return
    color_palette : list[int] or None
        Allowed LDraw color codes (global palette).  Per-part availability
        is further restricted by ``part.available_colors``.

    Returns
    -------
    list[Candidate]
        Sorted list of candidates (best first)
    """
    logger.debug(f"Generating candidates from {len(state.frontier_voxels)} frontier voxels")

    candidates = []

    if color_palette is None:
        color_palette = [15]  # Default: white (LDraw code)

    # Sample frontier voxels (don't try all of them for performance)
    frontier_sample = list(state.frontier_voxels)[:100]

    for pos in frontier_sample:
        x, y, z = pos

        # Query parts from legal universe
        for part in state.legal_universe.parts[:50]:  # Limit for performance

            # Pre-compute which colors are valid for this part
            if part.available_colors is not None:
                # Intersect global palette with part's available LDraw colors
                valid_colors = [c for c in color_palette if c in part.available_colors]
            else:
                valid_colors = color_palette

            if not valid_colors:
                continue  # No valid colors for this part - skip entirely

            # Try each allowed rotation
            for rotation in part.rotations:

                # Try each valid color (already filtered by availability)
                for color in valid_colors[:3]:  # Limit colors for performance

                    # Check if part can be placed here
                    candidate = try_place_part(
                        part=part,
                        position=pos,
                        rotation=rotation,
                        color=color,
                        state=state,
                    )

                    if candidate is not None:
                        candidates.append(candidate)

    # Sort by total score (descending)
    candidates.sort(key=lambda c: c.total_score, reverse=True)

    logger.debug(f"Generated {len(candidates)} valid candidates")

    return candidates[:max_candidates]


def try_place_part(
    part: PartDef,
    position: tuple[int, int, int],
    rotation: int,
    color: int,
    state: SolverState,
) -> Candidate | None:
    """Try to place a part at the given position.

    Parameters
    ----------
    part : PartDef
        Part definition
    position : tuple[int, int, int]
        (x, y, z) position
    rotation : int
        Rotation in degrees
    color : int
        LDraw color code
    state : SolverState
        Current solver state

    Returns
    -------
    Candidate or None
        Candidate if placement is valid, None otherwise
    """
    x, y, z = position

    # Get occupancy mask for this rotation
    if part.geometry is None or part.geometry.occupancy_masks is None:
        return None

    if rotation not in part.geometry.occupancy_masks:
        return None

    occ_mask = part.geometry.occupancy_masks[rotation]
    px, py, pz = occ_mask.shape

    # Check bounds
    X, Y, Z = state.occupied_grid.shape
    if x + px > X or y + py > Y or z + pz > Z:
        return None

    # Check collision
    placement_region = state.occupied_grid[x:x+px, y:y+py, z:z+pz]
    if np.any(placement_region & occ_mask):
        return None

    # Check structural support (z=0 or has support below)
    if z > 0 and not has_support_below(x, y, z, occ_mask, state.occupied_grid):
        return None

    # Score the candidate
    return score_candidate(part, position, rotation, color, occ_mask, state)


def has_support_below(
    x: int,
    y: int,
    z: int,
    occ_mask: np.ndarray,
    occupied_grid: np.ndarray,
) -> bool:
    """Check if a part has structural support below.

    Parameters
    ----------
    x, y, z : int
        Position of part
    occ_mask : np.ndarray
        Occupancy mask of part
    occupied_grid : np.ndarray
        Current occupied voxels

    Returns
    -------
    bool
        True if supported
    """
    px, py, pz = occ_mask.shape

    # Check bottom layer of part
    bottom_layer = occ_mask[:, :, 0]

    # Check if anything is below
    if z == 0:
        return True

    support_region = occupied_grid[x:x+px, y:y+py, z-1:z]
    if support_region.shape != (px, py, 1):
        return False

    support_layer = support_region[:, :, 0]

    # Need at least one support point
    return bool(np.any(support_layer & bottom_layer))


def score_candidate(
    part: PartDef,
    position: tuple[int, int, int],
    rotation: int,
    color: int,
    covered_voxels: np.ndarray,
    state: SolverState,
) -> Candidate:
    """Score a candidate placement.

    Parameters
    ----------
    part : PartDef
        Part definition
    position : tuple
        (x, y, z) position
    rotation : int
        Rotation in degrees
    color : int
        LDraw color code
    covered_voxels : np.ndarray
        Occupancy mask
    state : SolverState
        Current state

    Returns
    -------
    Candidate
        Scored candidate
    """
    x, y, z = position
    px, py, pz = covered_voxels.shape

    # Coverage score: how many remaining target voxels does this cover?
    target_region = state.remaining_grid[x:x+px, y:y+py, z:z+pz]
    coverage = float(np.sum(target_region & covered_voxels))

    # Structural score: prefer parts on ground or well-supported
    structural = 1.0 if z == 0 else 0.5

    # Cost penalty
    cost = part.cost if hasattr(part, "cost") else 1.0

    # Total score
    total = coverage * 100.0 + structural * 10.0 - cost

    return Candidate(
        part=part,
        position=position,
        rotation=rotation,
        color=color,
        coverage_score=coverage,
        structural_score=structural,
        cost_penalty=cost,
        total_score=total,
        covered_voxels=covered_voxels,
    )


# ---------------------------------------------------------------------------
# State Updates
# ---------------------------------------------------------------------------

def apply_candidate(state: SolverState, candidate: Candidate) -> SolverState:
    """Apply a candidate to the solver state.

    Parameters
    ----------
    state : SolverState
        Current state
    candidate : Candidate
        Candidate to apply

    Returns
    -------
    SolverState
        New state with candidate applied
    """
    x, y, z = candidate.position
    occ_mask = candidate.covered_voxels

    if occ_mask is None:
        return state

    px, py, pz = occ_mask.shape

    # Update occupied grid
    new_occupied = state.occupied_grid.copy()
    new_occupied[x:x+px, y:y+py, z:z+pz] |= occ_mask

    # Update remaining grid
    new_remaining = state.remaining_grid.copy()
    new_remaining[x:x+px, y:y+py, z:z+pz] &= ~occ_mask

    # Update placements
    new_placements = state.placements + [candidate]

    # Update coverage
    target_total = float(state.target_grid.occupancy.sum()) if hasattr(state.target_grid, 'occupancy') else float(state.target_grid.sum()) if hasattr(state.target_grid, 'sum') else 1.0
    covered_total = float(new_occupied.sum())
    coverage_ratio = covered_total / target_total if target_total > 0 else 0.0

    # Update cost
    new_cost = state.total_cost + (candidate.part.cost if hasattr(candidate.part, 'cost') else 0.0)

    # Update frontier
    new_frontier = compute_frontier(
        state.target_grid.occupancy if hasattr(state.target_grid, 'occupancy') else state.target_grid,
        new_occupied,
    )

    return SolverState(
        target_grid=state.target_grid,
        placements=new_placements,
        occupied_grid=new_occupied,
        remaining_grid=new_remaining,
        frontier_voxels=new_frontier,
        coverage_ratio=coverage_ratio,
        total_cost=new_cost,
        n_parts=len(new_placements),
        legal_universe=state.legal_universe,
    )
