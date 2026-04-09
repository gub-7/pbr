"""Phase 3: Overhang Detection & Support Network Solver.

This module identifies regions where parts are unsupported (overhangs, voids, undercuts)
and synthesizes a minimal support network to make the model buildable.

Key Features:
- Detects unsupported placements (no support below)
- Clusters unsupported regions using flood fill
- Analyzes column gaps to determine support requirements
- Computes minimal support network using set-cover algorithm
- Places support parts with configurable spacing and color

Algorithm Overview:
1. Find all unsupported placements (no ground or support below)
2. Cluster unsupported placements into connected overhang regions
3. For each region, analyze column gaps (distance from support to overhang)
4. Compute minimal support plan (columns + horizontal spans)
5. Place support parts into grid
6. Verify all placements are now supported
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog
    from rubric.pack.pack_1x1 import Placement
    from rubric.pack.pack_multipass import MultipassConfig, PhaseResult
    from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class ColumnGap:
    """Represents a vertical gap in a single (x, y) column.

    Parameters
    ----------
    x : int
        Column x-coordinate
    y : int
        Column y-coordinate
    gap_bottom : int
        Z-coordinate where support surface exists (or 0 for ground)
    gap_top : int
        Z-coordinate where overhang starts (lowest unsupported z)
    gap_height : int
        Height of the gap in plates (gap_top - gap_bottom)
    """

    x: int
    y: int
    gap_bottom: int
    gap_top: int
    gap_height: int


@dataclass
class OverhangRegion:
    """Represents a connected region of unsupported parts.

    Parameters
    ----------
    placement_indices : list[int]
        Indices into grid.placements for parts in this region
    bbox_min : tuple[int, int, int]
        (x_min, y_min, z_min) bounding box corner
    bbox_max : tuple[int, int, int]
        (x_max, y_max, z_max) bounding box corner
    volume_voxels : int
        Total number of voxels in this region
    lowest_z : int
        Lowest z-coordinate in the region
    columns : set[tuple[int, int]]
        Set of (x, y) columns involved in this region
    """

    placement_indices: list[int]
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]
    volume_voxels: int
    lowest_z: int
    columns: set[tuple[int, int]]


@dataclass
class SupportPlan:
    """Plan for supporting an overhang region.

    Parameters
    ----------
    column_supports : list[tuple[int, int, int, int]]
        List of (x, y, z_bottom, z_top) for vertical support columns
    span_plates : list[Placement]
        Horizontal spanning plates between columns
    n_parts_needed : int
        Total number of parts required for this plan
    """

    column_supports: list[tuple[int, int, int, int]] = field(default_factory=list)
    span_plates: list[Placement] = field(default_factory=list)
    n_parts_needed: int = 0

    def to_placements(self, catalog: Catalog, color_id: int) -> list[Placement]:
        """Convert plan into concrete Placement objects.

        Parameters
        ----------
        catalog : Catalog
            Part catalog for resolving part definitions
        color_id : int
            LDraw color code for support parts

        Returns
        -------
        list[Placement]
            List of placements for all support parts
        """
        from rubric.pack.pack_1x1 import Placement

        placements = []

        # Add vertical column supports
        for x, y, z_bottom, z_top in self.column_supports:
            z = z_bottom
            remaining = z_top - z_bottom

            # Use bricks (3 plates) first
            if "brick_1x1x1" in catalog.part_ids:
                brick_h = catalog.get_part("brick_1x1x1").height_plates
                while remaining >= brick_h:
                    placements.append(
                        Placement(
                            part_id="brick_1x1x1",
                            x=x,
                            y=y,
                            z=z,
                            rotation=0,
                            color_id=color_id,
                        )
                    )
                    z += brick_h
                    remaining -= brick_h

            # Fill remainder with plates
            if "plate_1x1x1" in catalog.part_ids:
                plate_h = catalog.get_part("plate_1x1x1").height_plates
                while remaining >= plate_h:
                    placements.append(
                        Placement(
                            part_id="plate_1x1x1",
                            x=x,
                            y=y,
                            z=z,
                            rotation=0,
                            color_id=color_id,
                        )
                    )
                    z += plate_h
                    remaining -= plate_h

        # Add horizontal span plates
        placements.extend(self.span_plates)

        return placements


# ---------------------------------------------------------------------------
# Step 1: Identify Unsupported Placements
# ---------------------------------------------------------------------------


def find_unsupported(grid: PlacementGrid, catalog: Catalog) -> list[int]:
    """Find all placements that lack support below.

    A placement is unsupported if:
    - It's not on the ground (z > 0), AND
    - No voxel directly below its footprint is occupied

    Parameters
    ----------
    grid : PlacementGrid
        Current placement grid
    catalog : Catalog
        Part catalog

    Returns
    -------
    list[int]
        Indices of unsupported placements
    """
    unsupported = []

    for idx, p in enumerate(grid.placements):
        if p is None:  # Removed placement
            continue

        if p.z == 0:  # Ground-supported
            continue

        # Get part dimensions
        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        if p.rotation in (90, 270):
            w, d = d, w

        # Check if any voxel directly below this part's footprint is occupied
        if p.z > 0:  # Safety check
            below_region = grid.occupied[p.x : p.x + w, p.y : p.y + d, p.z - 1]
            if not below_region.any():
                unsupported.append(idx)

    return unsupported


# ---------------------------------------------------------------------------
# Step 2: Cluster into Overhang Regions
# ---------------------------------------------------------------------------


def cluster_overhangs(
    unsupported_indices: list[int],
    grid: PlacementGrid,
    catalog: Catalog,
) -> list[OverhangRegion]:
    """Group unsupported placements into connected overhang regions.

    Uses 6-connected flood fill on the voxel grid to find spatially
    connected components.

    Parameters
    ----------
    unsupported_indices : list[int]
        Indices of unsupported placements
    grid : PlacementGrid
        Current placement grid
    catalog : Catalog
        Part catalog

    Returns
    -------
    list[OverhangRegion]
        List of connected overhang regions
    """
    if not unsupported_indices:
        return []

    # Build a mask of all voxels belonging to unsupported parts
    nx, ny, nz = grid.shape
    unsupported_mask = np.zeros((nx, ny, nz), dtype=bool)

    for idx in unsupported_indices:
        p = grid.placements[idx]
        if p is None:
            continue

        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        if p.rotation in (90, 270):
            w, d = d, w
        h = part.height_plates

        unsupported_mask[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = True

    # Flood fill to find connected components
    visited = np.zeros((nx, ny, nz), dtype=bool)
    regions: list[OverhangRegion] = []

    for idx in unsupported_indices:
        p = grid.placements[idx]
        if p is None:
            continue

        # Check if any voxel of this placement has been visited
        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        if p.rotation in (90, 270):
            w, d = d, w
        h = part.height_plates

        region_voxels = unsupported_mask[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h]
        region_visited = visited[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h]

        if (region_voxels & ~region_visited).any():
            # Start a new region from this placement
            region = _flood_fill_region(
                start_idx=idx,
                unsupported_indices=unsupported_indices,
                unsupported_mask=unsupported_mask,
                visited=visited,
                grid=grid,
                catalog=catalog,
            )
            if region.volume_voxels > 0:
                regions.append(region)

    return regions


def _flood_fill_region(
    start_idx: int,
    unsupported_indices: list[int],
    unsupported_mask: np.ndarray,
    visited: np.ndarray,
    grid: PlacementGrid,
    catalog: Catalog,
) -> OverhangRegion:
    """Flood fill from a starting placement to find a connected region.

    Parameters
    ----------
    start_idx : int
        Index of starting placement
    unsupported_indices : list[int]
        All unsupported placement indices
    unsupported_mask : np.ndarray
        Boolean mask of unsupported voxels
    visited : np.ndarray
        Boolean mask of visited voxels (modified in-place)
    grid : PlacementGrid
        Placement grid
    catalog : Catalog
        Part catalog

    Returns
    -------
    OverhangRegion
        The connected region found
    """
    start_p = grid.placements[start_idx]
    if start_p is None:
        return OverhangRegion(
            placement_indices=[],
            bbox_min=(0, 0, 0),
            bbox_max=(0, 0, 0),
            volume_voxels=0,
            lowest_z=0,
            columns=set(),
        )

    nx, ny, nz = grid.shape

    # BFS from starting voxel
    part = catalog.get_part(start_p.part_id)
    w, d = part.width, part.depth
    if start_p.rotation in (90, 270):
        w, d = d, w
    h = part.height_plates

    # Start from the first voxel of the starting placement
    start_voxel = (start_p.x, start_p.y, start_p.z)
    queue = deque([start_voxel])
    visited[start_voxel] = True

    region_voxels: set[tuple[int, int, int]] = {start_voxel}
    region_placement_indices: set[int] = {start_idx}

    # 6-connected neighborhood offsets
    neighbors = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ]

    while queue:
        x, y, z = queue.popleft()

        # Check all 6 neighbors
        for dx, dy, dz in neighbors:
            nx_pos, ny_pos, nz_pos = x + dx, y + dy, z + dz

            # Bounds check
            if not (0 <= nx_pos < nx and 0 <= ny_pos < ny and 0 <= nz_pos < nz):
                continue

            # Skip if already visited
            if visited[nx_pos, ny_pos, nz_pos]:
                continue

            # Skip if not unsupported
            if not unsupported_mask[nx_pos, ny_pos, nz_pos]:
                continue

            # Mark as visited and add to queue
            visited[nx_pos, ny_pos, nz_pos] = True
            queue.append((nx_pos, ny_pos, nz_pos))
            region_voxels.add((nx_pos, ny_pos, nz_pos))

            # Track which placement this voxel belongs to
            part_idx = grid.part_idx[nx_pos, ny_pos, nz_pos]
            if part_idx >= 0 and part_idx in unsupported_indices:
                region_placement_indices.add(part_idx)

    # Compute bounding box and columns
    if not region_voxels:
        return OverhangRegion(
            placement_indices=[],
            bbox_min=(0, 0, 0),
            bbox_max=(0, 0, 0),
            volume_voxels=0,
            lowest_z=0,
            columns=set(),
        )

    voxel_array = np.array(list(region_voxels))
    bbox_min = tuple(voxel_array.min(axis=0).tolist())
    bbox_max = tuple(voxel_array.max(axis=0).tolist())
    lowest_z = int(bbox_min[2])
    columns = {(int(x), int(y)) for x, y, z in region_voxels}

    return OverhangRegion(
        placement_indices=list(region_placement_indices),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        volume_voxels=len(region_voxels),
        lowest_z=lowest_z,
        columns=columns,
    )


# ---------------------------------------------------------------------------
# Step 3: Analyze Column Gaps
# ---------------------------------------------------------------------------


def analyze_column_gaps(
    region: OverhangRegion,
    grid: PlacementGrid,
) -> list[ColumnGap]:
    """For each column in the region, find the gap between support and overhang.

    Parameters
    ----------
    region : OverhangRegion
        The overhang region to analyze
    grid : PlacementGrid
        Placement grid

    Returns
    -------
    list[ColumnGap]
        List of gaps, one per column in the region
    """
    gaps: list[ColumnGap] = []

    for x, y in region.columns:
        # Find the lowest unsupported z in this column within the region
        overhang_z = region.bbox_max[2] + 1  # Start above max

        # Scan through the region's z-range
        for z in range(region.bbox_min[2], region.bbox_max[2] + 1):
            if grid.occupied[x, y, z]:
                part_idx = grid.part_idx[x, y, z]
                if part_idx in region.placement_indices:
                    overhang_z = min(overhang_z, z)

        if overhang_z > region.bbox_max[2]:
            # No overhang found in this column (shouldn't happen)
            continue

        # Scan downward from overhang_z to find support
        support_z = 0  # Default: ground

        for z in range(overhang_z - 1, -1, -1):
            if grid.occupied[x, y, z]:
                # Found support
                support_z = z + 1
                break

        gap_height = overhang_z - support_z

        gaps.append(
            ColumnGap(
                x=x,
                y=y,
                gap_bottom=support_z,
                gap_top=overhang_z,
                gap_height=gap_height,
            )
        )

    return gaps


# ---------------------------------------------------------------------------
# Step 4: Compute Support Plan
# ---------------------------------------------------------------------------


def compute_support_plan(
    region: OverhangRegion,
    gaps: list[ColumnGap],
    grid: PlacementGrid,
    catalog: Catalog,
    config: MultipassConfig,
) -> SupportPlan:
    """Compute minimal support structure for an overhang region.

    Uses a greedy set-cover algorithm to select support column positions
    that cover all overhang columns within the max span distance.

    Parameters
    ----------
    region : OverhangRegion
        The overhang region to support
    gaps : list[ColumnGap]
        Column gaps for this region
    grid : PlacementGrid
        Placement grid
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    SupportPlan
        Plan containing column supports and span plates
    """
    from rubric.pack.pack_1x1 import Placement

    if not gaps:
        return SupportPlan()

    # Build a map of (x, y) -> ColumnGap
    gap_map = {(g.x, g.y): g for g in gaps}

    # Select support column positions using greedy set-cover
    support_columns = _select_support_columns(
        region=region,
        gaps=gaps,
        spacing=config.support_column_spacing,
        max_span=config.support_max_span_studs,
    )

    # For each support column, determine the support height needed
    column_supports: list[tuple[int, int, int, int]] = []

    for x, y in support_columns:
        # Find the gap at this position
        if (x, y) in gap_map:
            gap = gap_map[(x, y)]
            z_bottom = gap.gap_bottom
            z_top = gap.gap_top
        else:
            # This column might be a support column not directly under an overhang
            # Find the nearest overhang column to determine height
            min_z_top = region.bbox_min[2]
            for gx, gy in region.columns:
                if (gx, gy) in gap_map:
                    min_z_top = max(min_z_top, gap_map[(gx, gy)].gap_top)

            # Support from ground to just below the overhang
            z_bottom = 0
            z_top = min_z_top

        # Only add if there's actually a gap
        if z_top > z_bottom:
            column_supports.append((x, y, z_bottom, z_top))

    # Compute horizontal span plates (if needed)
    span_plates = _compute_span_plates(
        region=region,
        support_columns=support_columns,
        gaps=gaps,
        grid=grid,
        catalog=catalog,
        config=config,
    )

    # Count total parts needed
    n_parts = 0
    for x, y, z_bottom, z_top in column_supports:
        height = z_top - z_bottom
        # Bricks are 3 plates, plates are 1 plate
        n_parts += height // 3  # Bricks
        n_parts += height % 3  # Remaining plates

    n_parts += len(span_plates)

    return SupportPlan(
        column_supports=column_supports,
        span_plates=span_plates,
        n_parts_needed=n_parts,
    )


def _select_support_columns(
    region: OverhangRegion,
    gaps: list[ColumnGap],
    spacing: int,
    max_span: int,
) -> set[tuple[int, int]]:
    """Select support column positions using greedy set-cover.

    Places columns at regular intervals to minimize count while ensuring
    every overhang column is within max_span of a support column.

    Parameters
    ----------
    region : OverhangRegion
        Overhang region
    gaps : list[ColumnGap]
        Column gaps
    spacing : int
        Desired spacing between support columns
    max_span : int
        Maximum distance from support to overhang

    Returns
    -------
    set[tuple[int, int]]
        Set of (x, y) positions for support columns
    """
    # Start with a grid of candidate positions at regular spacing
    x_min, y_min, _ = region.bbox_min
    x_max, y_max, _ = region.bbox_max

    # Generate candidate positions on a grid
    candidates: set[tuple[int, int]] = set()
    for x in range(x_min, x_max + 1, spacing):
        for y in range(y_min, y_max + 1, spacing):
            candidates.add((x, y))

    # Ensure we have at least one candidate
    if not candidates:
        candidates = {(x_min, y_min)}

    # Set of overhang columns that need coverage
    uncovered = set(region.columns)

    # Greedy set-cover: iteratively select the candidate that covers the most uncovered columns
    selected: set[tuple[int, int]] = set()

    while uncovered:
        best_candidate = None
        best_coverage = 0

        for cx, cy in candidates:
            if (cx, cy) in selected:
                continue

            # Count how many uncovered columns this candidate would cover
            coverage = 0
            for ox, oy in uncovered:
                dist = max(abs(ox - cx), abs(oy - cy))  # Chebyshev distance
                if dist <= max_span:
                    coverage += 1

            if coverage > best_coverage:
                best_coverage = coverage
                best_candidate = (cx, cy)

        if best_candidate is None or best_coverage == 0:
            # Can't cover any more columns with current candidates
            # Add support columns directly under remaining uncovered columns
            for ox, oy in uncovered:
                selected.add((ox, oy))
            break

        # Add the best candidate
        selected.add(best_candidate)

        # Remove covered columns from uncovered set
        cx, cy = best_candidate
        newly_covered = set()
        for ox, oy in uncovered:
            dist = max(abs(ox - cx), abs(oy - cy))
            if dist <= max_span:
                newly_covered.add((ox, oy))

        uncovered -= newly_covered

    return selected


def _compute_span_plates(
    region: OverhangRegion,
    support_columns: list[tuple[int, int, int, int]],
    gaps: list[ColumnGap],
    grid: PlacementGrid,
    catalog: Catalog,
    config: MultipassConfig,
) -> list[Placement]:
    """Compute horizontal spanning plates between support columns.

    For now, this is a simplified implementation that returns an empty list.
    A full implementation would place horizontal plates at each z-level
    to span between support columns and distribute load.

    Parameters
    ----------
    region : OverhangRegion
        Overhang region
    support_columns : list[tuple[int, int, int, int]]
        Support column positions and heights
    gaps : list[ColumnGap]
        Column gaps
    grid : PlacementGrid
        Placement grid
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Configuration

    Returns
    -------
    list[Placement]
        List of horizontal span plate placements
    """
    # TODO: Implement horizontal spanning plates
    # For MVP, we'll rely on vertical columns only
    return []


# ---------------------------------------------------------------------------
# Step 5: Place Support Network
# ---------------------------------------------------------------------------


def place_support_network(
    grid: PlacementGrid,
    plan: SupportPlan,
    catalog: Catalog,
    config: MultipassConfig,
) -> int:
    """Place support parts into the grid.

    Parameters
    ----------
    grid : PlacementGrid
        Placement grid (modified in-place)
    plan : SupportPlan
        Support plan to execute
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Configuration

    Returns
    -------
    int
        Number of support parts successfully placed
    """
    placements = plan.to_placements(catalog, config.support_color_id)
    n_added = 0

    for p in placements:
        try:
            if grid.can_place(p.part_id, p.x, p.y, p.z, p.rotation, catalog):
                grid.place(p, catalog)
                n_added += 1
            else:
                logger.debug(
                    "Support collision at (%d, %d, %d) part %s — skipping",
                    p.x,
                    p.y,
                    p.z,
                    p.part_id,
                )
        except ValueError as e:
            logger.debug("Support placement failed: %s", e)

    return n_added


# ---------------------------------------------------------------------------
# Main Phase 3 Function
# ---------------------------------------------------------------------------


def phase3_overhang_support(
    grid: PlacementGrid,
    occupancy: np.ndarray,
    catalog: Catalog,
    config: MultipassConfig,
) -> PhaseResult:
    """Phase 3: Overhang detection and support network placement.

    Identifies unsupported placements, clusters them into regions,
    computes minimal support plans, and places support parts.

    Parameters
    ----------
    grid : PlacementGrid
        Placement grid from Phase 2 (modified in-place)
    occupancy : np.ndarray
        Original occupancy grid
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
        logger.info("Phase 3: Overhang detection and support network")

    # Step 1: Find unsupported placements
    unsupported_indices = find_unsupported(grid, catalog)

    if config.verbose:
        logger.info("  Found %d unsupported placements", len(unsupported_indices))

    if not unsupported_indices:
        # No unsupported placements - nothing to do
        elapsed = time.perf_counter() - start_time
        return PhaseResult(
            phase_name="Phase 3: Overhang Support",
            placements=grid.to_placement_list(),
            n_parts=len(grid.to_placement_list()),
            n_bricks=0,
            n_plates=0,
            n_slopes=0,
            n_support=0,
            coverage_pct=100.0,
            elapsed_sec=elapsed,
            details={
                "n_overhang_regions": 0,
                "n_support_columns": 0,
                "n_support_parts": 0,
                "n_still_unsupported": 0,
            },
        )

    # Step 2: Cluster into overhang regions
    regions = cluster_overhangs(unsupported_indices, grid, catalog)

    if config.verbose:
        logger.info("  Found %d overhang regions", len(regions))

    # Step 3-4: Analyze gaps and compute support plans for each region
    total_support_parts = 0
    total_support_columns = 0
    largest_overhang_volume = 0

    for i, region in enumerate(regions):
        if config.verbose:
            logger.info(
                "  Region %d: %d voxels, %d columns, bbox %s to %s",
                i,
                region.volume_voxels,
                len(region.columns),
                region.bbox_min,
                region.bbox_max,
            )

        largest_overhang_volume = max(largest_overhang_volume, region.volume_voxels)

        # Analyze column gaps
        gaps = analyze_column_gaps(region, grid)

        if config.verbose:
            logger.info("    Analyzed %d column gaps", len(gaps))

        # Compute support plan
        plan = compute_support_plan(region, gaps, grid, catalog, config)

        if config.verbose:
            logger.info(
                "    Support plan: %d columns, %d span plates, %d total parts",
                len(plan.column_supports),
                len(plan.span_plates),
                plan.n_parts_needed,
            )

        # Place support network
        n_placed = place_support_network(grid, plan, catalog, config)

        if config.verbose:
            logger.info("    Placed %d support parts", n_placed)

        total_support_parts += n_placed
        total_support_columns += len(plan.column_supports)

    # Step 6: Verify all placements are now supported
    still_unsupported = find_unsupported(grid, catalog)

    if still_unsupported:
        logger.warning(
            "Phase 3: %d placements still unsupported after support placement",
            len(still_unsupported),
        )

        # Fallback: add direct columns to ground for remaining unsupported
        if config.verbose:
            logger.info("  Applying fallback support for %d placements", len(still_unsupported))

        n_fallback = _apply_fallback_support(grid, still_unsupported, catalog, config)
        total_support_parts += n_fallback

        # Check again
        still_unsupported_after_fallback = find_unsupported(grid, catalog)
        if still_unsupported_after_fallback:
            logger.error(
                "Phase 3: %d placements still unsupported after fallback!",
                len(still_unsupported_after_fallback),
            )

    # Calculate metrics
    final_placements = grid.to_placement_list()
    n_total = len(final_placements)

    # Count part types
    n_bricks = sum(1 for p in final_placements if "brick" in p.part_id.lower())
    n_plates = sum(1 for p in final_placements if "plate" in p.part_id.lower())
    n_slopes = sum(1 for p in final_placements if "slope" in p.part_id.lower())
    n_support = sum(1 for p in final_placements if p.color_id == config.support_color_id)

    # Coverage
    n_occupied = int(grid.occupied.sum())
    n_target = int(occupancy.sum())
    coverage_pct = 100.0 * n_occupied / n_target if n_target > 0 else 0.0

    elapsed = time.perf_counter() - start_time

    result = PhaseResult(
        phase_name="Phase 3: Overhang Support",
        placements=final_placements,
        n_parts=n_total,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=n_slopes,
        n_support=n_support,
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "n_overhang_regions": len(regions),
            "n_support_columns": total_support_columns,
            "n_support_parts": total_support_parts,
            "n_still_unsupported": len(still_unsupported),
            "largest_overhang_volume": largest_overhang_volume,
        },
    )

    if config.verbose:
        result.log_summary()

    return result


def _apply_fallback_support(
    grid: PlacementGrid,
    unsupported_indices: list[int],
    catalog: Catalog,
    config: MultipassConfig,
) -> int:
    """Apply fallback support by adding direct columns to ground.

    This is a last-resort measure when the main support algorithm
    fails to support some placements.

    Parameters
    ----------
    grid : PlacementGrid
        Placement grid
    unsupported_indices : list[int]
        Indices of still-unsupported placements
    catalog : Catalog
        Part catalog
    config : MultipassConfig
        Configuration

    Returns
    -------
    int
        Number of fallback support parts placed
    """
    from rubric.pack.pack_1x1 import Placement

    n_placed = 0

    for idx in unsupported_indices:
        p = grid.placements[idx]
        if p is None:
            continue

        # Get the footprint
        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        if p.rotation in (90, 270):
            w, d = d, w

        # Add support column at each (x, y) position in the footprint
        for dx in range(w):
            for dy in range(d):
                x, y = p.x + dx, p.y + dy

                # Find the gap from ground to this part
                z_bottom = 0
                z_top = p.z

                # Check if there's already support in this column
                has_support = False
                for z in range(z_bottom, z_top):
                    if grid.occupied[x, y, z]:
                        has_support = True
                        z_bottom = z + 1
                        break

                # Add support column if needed
                if z_top > z_bottom:
                    z = z_bottom
                    remaining = z_top - z_bottom

                    # Use bricks first
                    if "brick_1x1x1" in catalog.part_ids:
                        brick_h = catalog.get_part("brick_1x1x1").height_plates
                        while remaining >= brick_h:
                            try:
                                if grid.can_place("brick_1x1x1", x, y, z, 0, catalog):
                                    placement = Placement(
                                        part_id="brick_1x1x1",
                                        x=x,
                                        y=y,
                                        z=z,
                                        rotation=0,
                                        color_id=config.support_color_id,
                                    )
                                    grid.place(placement, catalog)
                                    n_placed += 1
                                    z += brick_h
                                    remaining -= brick_h
                                else:
                                    break
                            except ValueError:
                                break

                    # Fill remainder with plates
                    if "plate_1x1x1" in catalog.part_ids:
                        plate_h = catalog.get_part("plate_1x1x1").height_plates
                        while remaining >= plate_h:
                            try:
                                if grid.can_place("plate_1x1x1", x, y, z, 0, catalog):
                                    placement = Placement(
                                        part_id="plate_1x1x1",
                                        x=x,
                                        y=y,
                                        z=z,
                                        rotation=0,
                                        color_id=config.support_color_id,
                                    )
                                    grid.place(placement, catalog)
                                    n_placed += 1
                                    z += plate_h
                                    remaining -= plate_h
                                else:
                                    break
                            except ValueError:
                                break

    return n_placed

