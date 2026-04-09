"""Phase 5: Color-Aware Piece Consolidation.

This module implements color-aware consolidation for the multi-pass V2 pipeline.
It replaces groups of adjacent same-color 1×1 parts with larger catalog parts,
reducing part count and cost while strictly respecting color boundaries.

Key Features:
- Greedy largest-first consolidation algorithm
- Strict color coherence: only merge same-color parts
- Excludes slopes and support parts from consolidation
- Respects support requirements (parts must have support below)
- Tracks consolidation metrics and blocked attempts

Algorithm Overview:
1. Build consolidation candidates (sorted by volume, excluding slopes/1×1s)
2. Build eligibility grid (only 1×1 bricks/plates that haven't been consolidated)
3. Scan bottom-up (z=0 to nz), left-to-right (x, then y)
4. For each eligible voxel:
   a. Try largest parts first
   b. Check: bounds, color uniformity, eligibility, support, gain threshold
   c. If all checks pass: remove old parts, place new consolidated part
   d. Mark region as ineligible for further consolidation
5. Return updated grid with consolidated parts

Special Rules:
- Brick consolidation requires all 3 plate layers to have same color
- Slopes placed by Phase 4 are marked ineligible
- Support parts from Phase 3 are marked ineligible
- Consolidation only happens if it replaces at least N parts (gain threshold)
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog, PartDef
    from rubric.pack.pack_1x1 import Placement
    from rubric.pack.pack_multipass import MultipassConfig, PhaseResult
    from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _is_consolidatable_part(part: PartDef, catalog: Catalog) -> bool:
    """Check if a part is eligible for consolidation.

    A part is eligible if it's a small brick, plate, or slope that can be
    merged into larger parts of the same type.

    Parameters
    ----------
    part : PartDef
        Part definition to check
    catalog : Catalog
        Part catalog

    Returns
    -------
    bool
        True if the part can be consolidated into larger parts
    """
    # Only small parts can be consolidated (1×1 or 1×2)
    # Larger parts are consolidation targets, not sources
    max_consolidatable_size = 2
    if part.width > max_consolidatable_size or part.depth > max_consolidatable_size:
        return False

    # Include bricks, plates, and slopes (use part.type, not attachment_type)
    if part.type not in ("brick", "plate", "slope"):
        return False

    return True


def _build_eligibility_grid(
    grid: PlacementGrid,
    catalog: Catalog,
    support_color_id: int,
) -> np.ndarray:
    """Build a boolean grid marking which voxels are eligible for consolidation.

    A voxel is eligible if:
    - It's occupied by a 1×1 brick or plate
    - It's not a slope part
    - It's not a support part (color != support_color_id)

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    catalog : Catalog
        Part catalog
    support_color_id : int
        LDraw color code used for support parts (these are ineligible)

    Returns
    -------
    np.ndarray
        Boolean array of shape (nx, ny, nz) with True at eligible voxels
    """
    eligible = np.zeros(grid.shape, dtype=bool)

    for idx, p in enumerate(grid.placements):
        if p is None:
            continue

        # Skip support parts
        if p.color_id == support_color_id:
            continue

        # Check if this is a consolidatable part
        part = catalog.get_part(p.part_id)
        if not _is_consolidatable_part(part, catalog):
            continue

        # Mark all voxels of this part as eligible
        w, d = grid._get_rotated_dims(part, p.rotation)
        h = part.height_plates

        eligible[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = True

    return eligible


def _get_consolidation_candidates(catalog: Catalog) -> list[PartDef]:
    """Get list of parts suitable for consolidation, sorted to prefer bricks over plates.

    Includes larger bricks, plates, and slopes that can replace multiple smaller parts.
    Excludes very small parts (nothing to consolidate into).

    CRITICAL: Bricks (height >= 3) are sorted BEFORE plates (height == 1) of equal or
    similar volume. This prevents the "plate cascade" problem where plates consume layers
    that could have been consolidated into bricks, leading to excessive plate usage.

    Parameters
    ----------
    catalog : Catalog
        Part catalog

    Returns
    -------
    list[PartDef]
        List of candidate parts, sorted by (height descending, volume descending)
    """
    candidates = []

    for part_id in catalog.part_ids:
        part = catalog.get_part(part_id)

        # Skip 1×1 plates (nothing to consolidate into - same as source)
        # BUT keep 1×1 bricks (they consolidate 3 stacked plates vertically!)
        # Also keep 1×2, 1×4, 2×2, 2×4, etc.
        if part.width == 1 and part.depth == 1 and part.height_plates <= 1:
            continue

        # Only include bricks, plates, and slopes (use part.type, not attachment_type)
        if part.type not in ("brick", "plate", "slope"):
            continue

        candidates.append(part)

    # CRITICAL FIX: Sort by HEIGHT FIRST (tallest first), then by volume (largest first)
    # This ensures bricks (height >= 3) are always tried before plates (height == 1)
    # Example order after this sort:
    #   1. brick_1x1x3 (height=9, volume=9)
    #   2. brick_1x4x1 (height=3, volume=12)
    #   3. brick_1x1x1 (height=3, volume=3)
    #   4. slope_45_2x1 (height=3, volume=6)
    #   5. plate_2x6x1 (height=1, volume=12)
    #   6. plate_3x3x1 (height=1, volume=9)
    #   7. plate_2x4x1 (height=1, volume=8)
    #   8. plate_2x2x1 (height=1, volume=4)
    candidates.sort(
        key=lambda p: (
            -p.height_plates,  # Tallest first (bricks before plates)
            -p.width * p.depth * p.height_plates,  # Then largest volume first
        )
    )

    return candidates


def _check_color_uniformity(
    grid: PlacementGrid,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
) -> tuple[bool, int]:
    """Check if all voxels in a region have the same color.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    x, y, z : int
        Starting position of the region
    w, d, h : int
        Dimensions of the region

    Returns
    -------
    tuple[bool, int]
        (is_uniform, color_id) where:
        - is_uniform: True if all voxels have the same color
        - color_id: The uniform color, or -1 if not uniform
    """
    region_colors = grid.color_id[x : x + w, y : y + d, z : z + h]

    # Check if region is empty
    if region_colors.size == 0:
        return False, -1

    # Get unique colors
    unique_colors = np.unique(region_colors)

    # Filter out -1 (uncolored)
    unique_colors = unique_colors[unique_colors >= 0]

    if len(unique_colors) == 0:
        return False, -1

    if len(unique_colors) == 1:
        return True, int(unique_colors[0])

    return False, -1


def _count_parts_in_region(
    grid: PlacementGrid,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
) -> int:
    """Count how many distinct parts are in a region.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    x, y, z : int
        Starting position of the region
    w, d, h : int
        Dimensions of the region

    Returns
    -------
    int
        Number of distinct parts in the region
    """
    region_indices = grid.part_idx[x : x + w, y : y + d, z : z + h]

    # Get unique part indices (excluding -1)
    unique_indices = np.unique(region_indices)
    unique_indices = unique_indices[unique_indices >= 0]

    return len(unique_indices)


def _remove_parts_in_region(
    grid: PlacementGrid,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
    catalog: Catalog,
) -> list[int]:
    """Remove all parts that occupy any voxel in the given region.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    x, y, z : int
        Starting position of the region
    w, d, h : int
        Dimensions of the region
    catalog : Catalog
        Part catalog

    Returns
    -------
    list[int]
        List of removed part indices
    """
    region_indices = grid.part_idx[x : x + w, y : y + d, z : z + h]

    # Get unique part indices (excluding -1)
    unique_indices = np.unique(region_indices)
    unique_indices = unique_indices[unique_indices >= 0]

    removed = []
    for idx in unique_indices:
        try:
            grid.remove(int(idx), catalog)
            removed.append(int(idx))
        except (ValueError, IndexError) as e:
            logger.warning("Failed to remove part %d: %s", idx, e)

    return removed


def _mark_region_ineligible(
    eligible: np.ndarray,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
) -> None:
    """Mark all voxels in a region as ineligible for further consolidation.

    Parameters
    ----------
    eligible : np.ndarray
        Eligibility grid (modified in-place)
    x, y, z : int
        Starting position of the region
    w, d, h : int
        Dimensions of the region
    """
    eligible[x : x + w, y : y + d, z : z + h] = False


def _all_parts_contained_in_region(
    grid: PlacementGrid,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
    catalog: Catalog,
) -> bool:
    """Check that every part overlapping the region is fully contained within it.

    This is a critical safety check for consolidation.  Without it, a
    consolidation with a short target (e.g. plate, h=1) can *remove* a tall
    source part (e.g. brick, h=3) that extends above the region, destroying
    voxels that the new target part does not cover and creating vertical gaps.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    x, y, z : int
        Starting position of the consolidation region
    w, d, h : int
        Dimensions of the consolidation region
    catalog : Catalog
        Part catalog

    Returns
    -------
    bool
        True only if **every** part that touches the region is wholly inside it
    """
    region_indices = grid.part_idx[x : x + w, y : y + d, z : z + h]
    unique_indices = np.unique(region_indices)
    unique_indices = unique_indices[unique_indices >= 0]

    for idx in unique_indices:
        p = grid.placements[int(idx)]
        if p is None:
            continue

        part = catalog.get_part(p.part_id)
        pw, pd = grid._get_rotated_dims(part, p.rotation)
        ph = part.height_plates

        # Part must not extend beyond the region in any dimension
        if p.x < x or p.x + pw > x + w:
            return False
        if p.y < y or p.y + pd > y + d:
            return False
        if p.z < z or p.z + ph > z + h:
            return False

    return True


def _check_slope_compatibility(
    grid: PlacementGrid,
    x: int,
    y: int,
    z: int,
    w: int,
    d: int,
    h: int,
    target_part: PartDef,
    target_rotation: int,
    catalog: Catalog,
) -> bool:
    """Check if all parts in a region are slopes compatible with the target slope.

    For slope consolidation, all existing slopes must:
    - Have the same slope_angle as target
    - Have the same rotation (orientation) as target
    - Have the same height_plates as target
    - Be aligned in a flat row (same z level for the base)

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    x, y, z : int
        Starting position of the region
    w, d, h : int
        Dimensions of the region
    target_part : PartDef
        The consolidation target part (larger slope)
    target_rotation : int
        The rotation of the target part
    catalog : Catalog
        Part catalog

    Returns
    -------
    bool
        True if all parts in region are compatible slopes
    """
    # If target is not a slope, skip this check
    if target_part.type != "slope":
        return True

    # Get target slope properties
    target_angle = getattr(target_part, "slope_angle", None)
    if target_angle is None:
        return True  # No angle info, allow consolidation

    # Get all unique part indices in the region
    region_indices = grid.part_idx[x : x + w, y : y + d, z : z + h]
    unique_indices = np.unique(region_indices)
    unique_indices = unique_indices[unique_indices >= 0]

    # Check each part in the region
    for idx in unique_indices:
        p = grid.placements[int(idx)]
        if p is None:
            continue

        part = catalog.get_part(p.part_id)

        # Must be a slope (use part.type, not attachment_type)
        if part.type != "slope":
            return False

        # Must have same slope angle
        part_angle = getattr(part, "slope_angle", None)
        if part_angle is None or abs(part_angle - target_angle) > 0.1:
            return False

        # Must have same height
        if part.height_plates != target_part.height_plates:
            return False

        # Must have same rotation (all slopes facing same direction)
        if p.rotation != target_rotation:
            return False

        # Must be at same z level (flat row, not stacked)
        if p.z != z:
            return False

    return True


# ---------------------------------------------------------------------------
# Main Consolidation Algorithm
# ---------------------------------------------------------------------------


def phase5_consolidation(
    grid: PlacementGrid,
    catalog: Catalog,
    config: MultipassConfig,
) -> PhaseResult:
    """Phase 5: Color-aware piece consolidation.

    Replaces groups of adjacent same-color 1×1 parts with larger catalog parts.
    This reduces part count and cost while strictly respecting color boundaries.

    Algorithm:
    1. Build consolidation candidates (sorted by volume, excluding slopes/1×1s)
    2. Build eligibility grid (only 1×1 bricks/plates that haven't been consolidated)
    3. Scan bottom-up (z=0 to nz), left-to-right (x, then y)
    4. For each eligible voxel, try largest parts first
    5. Check: bounds, color uniformity, eligibility, support, gain threshold
    6. If all checks pass: remove old parts, place new consolidated part

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid (modified in-place)
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    PhaseResult
        Phase result with metrics including:
        - n_consolidations: number of consolidation operations performed
        - n_parts_before: part count before consolidation
        - n_parts_after: part count after consolidation
        - reduction_pct: percentage reduction in part count
        - consolidation_by_type: dict of {part_id: count}
        - n_blocked_by_color: consolidations blocked by color mismatch
        - n_blocked_by_support: consolidations blocked by support requirements
    """
    from rubric.pack.pack_1x1 import Placement

    start_time = time.perf_counter()

    if config.verbose:
        logger.info("Phase 5: Starting color-aware consolidation")

    # Get initial part counts
    initial_placements = grid.to_placement_list()
    n_parts_before = len(initial_placements)

    # Build consolidation candidates
    candidates = _get_consolidation_candidates(catalog)

    if config.verbose:
        logger.info("Found %d consolidation candidate part types", len(candidates))
        for part in candidates[:5]:  # Log top 5
            vol = part.width * part.depth * part.height_plates
            logger.info(
                "  - %s: %dx%dx%d (volume=%d)",
                part.id,
                part.width,
                part.depth,
                part.height_plates,
                vol,
            )

    if len(candidates) == 0:
        logger.warning("No consolidation candidates found in catalog")
        return _build_phase_result(
            grid, start_time, n_parts_before, n_parts_before, {}, 0, 0, 0
        )

    # Build eligibility grid
    eligible = _build_eligibility_grid(grid, catalog, config.support_color_id)
    n_eligible = int(eligible.sum())

    if config.verbose:
        logger.info("Eligibility: %d voxels eligible for consolidation", n_eligible)

    if n_eligible == 0:
        logger.info("No eligible voxels for consolidation")
        return _build_phase_result(
            grid, start_time, n_parts_before, n_parts_before, {}, 0, 0, 0
        )

    # Tracking metrics
    n_consolidations = 0
    consolidation_by_type: dict[str, int] = defaultdict(int)
    n_blocked_by_color = 0
    n_blocked_by_support = 0

    # Scan bottom-up, left-to-right
    nx, ny, nz = grid.shape

    for z in range(nz):
        for x in range(nx):
            for y in range(ny):
                # Skip if not eligible
                if not eligible[x, y, z]:
                    continue

                # Try each candidate part (largest first)
                consolidated = False

                for part in candidates:
                    if consolidated:
                        break

                    # Try each allowed rotation
                    for rotation in part.rotations:
                        if consolidated:
                            break

                        # Get rotated dimensions
                        w, d = part.width, part.depth
                        if rotation in (90, 270):
                            w, d = d, w
                        h = part.height_plates

                        # Bounds check
                        if x + w > nx or y + d > ny or z + h > nz:
                            continue

                        # Eligibility check: ALL voxels must be eligible
                        region_eligible = eligible[x : x + w, y : y + d, z : z + h]
                        if not region_eligible.all():
                            continue

                        # Color uniformity check
                        is_uniform, color_id = _check_color_uniformity(grid, x, y, z, w, d, h)
                        if not is_uniform:
                            n_blocked_by_color += 1
                            continue

                        # Support check
                        if not grid.has_support(x, y, z, w, d):
                            n_blocked_by_support += 1
                            continue

                        # Gain check: must replace at least N parts
                        n_replaced = _count_parts_in_region(grid, x, y, z, w, d, h)
                        if n_replaced < config.consolidation_min_gain:
                            continue

                        # Slope compatibility check (for slope consolidation)
                        if not _check_slope_compatibility(
                            grid, x, y, z, w, d, h, part, rotation, catalog
                        ):
                            continue

                        # Containment check: every part that overlaps
                        # the region must be fully inside it.  Without
                        # this, a plate (h=1) consolidation can remove
                        # a brick (h=3) that extends above the region,
                        # destroying voxels the new part does not cover.
                        if not _all_parts_contained_in_region(
                            grid, x, y, z, w, d, h, catalog
                        ):
                            continue

                        # ✅ All checks passed — consolidate!
                        try:
                            # Remove old parts
                            removed_indices = _remove_parts_in_region(
                                grid, x, y, z, w, d, h, catalog
                            )

                            # Place new consolidated part
                            new_placement = Placement(
                                part_id=part.id,
                                x=x,
                                y=y,
                                z=z,
                                rotation=rotation,
                                color_id=color_id,
                            )
                            grid.place(new_placement, catalog)

                            # Mark region as ineligible
                            _mark_region_ineligible(eligible, x, y, z, w, d, h)

                            # Update metrics
                            n_consolidations += 1
                            consolidation_by_type[part.id] += 1

                            if config.verbose and n_consolidations % 100 == 0:
                                logger.info(
                                    "Consolidation %d: %s at (%d,%d,%d) replaced %d parts",
                                    n_consolidations,
                                    part.id,
                                    x,
                                    y,
                                    z,
                                    n_replaced,
                                )

                            consolidated = True

                        except (ValueError, IndexError) as e:
                            logger.warning(
                                "Failed to consolidate %s at (%d,%d,%d): %s",
                                part.id,
                                x,
                                y,
                                z,
                                e,
                            )
                            # Try to recover: mark region as ineligible
                            _mark_region_ineligible(eligible, x, y, z, w, d, h)

    # Get final part counts
    final_placements = grid.to_placement_list()
    n_parts_after = len(final_placements)

    elapsed = time.perf_counter() - start_time

    if config.verbose:
        logger.info(
            "Phase 5 complete: %d consolidations, %d → %d parts (%.1f%% reduction) in %.2fs",
            n_consolidations,
            n_parts_before,
            n_parts_after,
            100.0 * (n_parts_before - n_parts_after) / n_parts_before
            if n_parts_before > 0
            else 0.0,
            elapsed,
        )

    return _build_phase_result(
        grid,
        start_time,
        n_parts_before,
        n_parts_after,
        consolidation_by_type,
        n_consolidations,
        n_blocked_by_color,
        n_blocked_by_support,
    )


def _build_phase_result(
    grid: PlacementGrid,
    start_time: float,
    n_parts_before: int,
    n_parts_after: int,
    consolidation_by_type: dict[str, int],
    n_consolidations: int,
    n_blocked_by_color: int,
    n_blocked_by_support: int,
) -> PhaseResult:
    """Build a PhaseResult for Phase 5.

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    start_time : float
        Start time from time.perf_counter()
    n_parts_before : int
        Part count before consolidation
    n_parts_after : int
        Part count after consolidation
    consolidation_by_type : dict[str, int]
        Count of each consolidated part type
    n_consolidations : int
        Total number of consolidation operations
    n_blocked_by_color : int
        Consolidations blocked by color mismatch
    n_blocked_by_support : int
        Consolidations blocked by support requirements

    Returns
    -------
    PhaseResult
        Phase result with all metrics
    """
    from rubric.pack.pack_multipass import PhaseResult

    elapsed = time.perf_counter() - start_time
    placements = grid.to_placement_list()

    # Count part types
    n_bricks = sum(1 for p in placements if "brick" in p.part_id.lower())
    n_plates = sum(1 for p in placements if "plate" in p.part_id.lower())
    n_slopes = sum(1 for p in placements if "slope" in p.part_id.lower())

    # Calculate coverage (assume all placements are valid)
    stats = grid.get_stats()
    coverage_pct = stats["occupancy_pct"]

    # Calculate reduction percentage
    reduction_pct = (
        100.0 * (n_parts_before - n_parts_after) / n_parts_before if n_parts_before > 0 else 0.0
    )

    return PhaseResult(
        phase_name="Phase 5: Consolidation",
        placements=placements,
        n_parts=n_parts_after,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=n_slopes,
        n_support=0,  # Support parts are excluded from consolidation
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "n_parts_before": n_parts_before,
            "n_parts_after": n_parts_after,
            "n_consolidations": n_consolidations,
            "reduction_pct": reduction_pct,
            "consolidation_by_type": dict(consolidation_by_type),
            "n_blocked_by_color": n_blocked_by_color,
            "n_blocked_by_support": n_blocked_by_support,
        },
    )

