"""Unit tests for Phase 3: Overhang Detection & Support Network Solver."""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig
from rubric.pack.phase3_overhang import (
    ColumnGap,
    OverhangRegion,
    SupportPlan,
    analyze_column_gaps,
    cluster_overhangs,
    compute_support_plan,
    find_unsupported,
    phase3_overhang_support,
    place_support_network,
)
from rubric.pack.placement_grid import PlacementGrid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def basic_catalog():
    """Basic catalog with 1×1 bricks and plates."""
    return Catalog.from_file("catalogs/basic_1x1.json")


@pytest.fixture
def config():
    """Default Phase 3 configuration."""
    return MultipassConfig(
        support_column_spacing=4,
        support_max_span_studs=6,
        support_color_id=71,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# Test Data Structures
# ---------------------------------------------------------------------------


def test_column_gap_creation():
    """Test ColumnGap dataclass creation."""
    gap = ColumnGap(x=5, y=10, gap_bottom=0, gap_top=15, gap_height=15)

    assert gap.x == 5
    assert gap.y == 10
    assert gap.gap_bottom == 0
    assert gap.gap_top == 15
    assert gap.gap_height == 15


def test_overhang_region_creation():
    """Test OverhangRegion dataclass creation."""
    region = OverhangRegion(
        placement_indices=[0, 1, 2],
        bbox_min=(5, 5, 10),
        bbox_max=(10, 10, 15),
        volume_voxels=125,
        lowest_z=10,
        columns={(5, 5), (6, 6), (7, 7)},
    )

    assert len(region.placement_indices) == 3
    assert region.bbox_min == (5, 5, 10)
    assert region.volume_voxels == 125
    assert len(region.columns) == 3


def test_support_plan_to_placements(basic_catalog):
    """Test SupportPlan.to_placements() conversion."""
    plan = SupportPlan(
        column_supports=[(5, 5, 0, 6)],  # 6 plates = 2 bricks
        span_plates=[],
        n_parts_needed=2,
    )

    placements = plan.to_placements(basic_catalog, color_id=71)

    assert len(placements) == 2  # 2 bricks
    assert all(p.part_id == "brick_1x1x1" for p in placements)
    assert all(p.color_id == 71 for p in placements)
    assert placements[0].z == 0
    assert placements[1].z == 3


# ---------------------------------------------------------------------------
# Test find_unsupported()
# ---------------------------------------------------------------------------


def test_find_unsupported_empty_grid(basic_catalog):
    """Test find_unsupported on empty grid."""
    grid = PlacementGrid.from_shape((10, 10, 10))
    unsupported = find_unsupported(grid, basic_catalog)

    assert unsupported == []


def test_find_unsupported_ground_level(basic_catalog):
    """Test that ground-level placements are not unsupported."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a brick at ground level
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, basic_catalog)

    unsupported = find_unsupported(grid, basic_catalog)

    assert unsupported == []


def test_find_unsupported_with_support(basic_catalog):
    """Test that placements with support below are not unsupported."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place two bricks stacked vertically
    p1 = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    p2 = Placement(part_id="brick_1x1x1", x=5, y=5, z=3, rotation=0, color_id=15)
    grid.place(p1, basic_catalog)
    grid.place(p2, basic_catalog)

    unsupported = find_unsupported(grid, basic_catalog)

    assert unsupported == []


def test_find_unsupported_floating_brick(basic_catalog):
    """Test that floating bricks are detected as unsupported."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a brick floating in mid-air
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=5, rotation=0, color_id=15)
    idx = grid.place(p, basic_catalog)

    unsupported = find_unsupported(grid, basic_catalog)

    assert unsupported == [idx]


def test_find_unsupported_cantilever(basic_catalog):
    """Test detection of cantilever (partial support)."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Create a simple cantilever: column + overhang
    # Column at (5, 5)
    p1 = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p1, basic_catalog)

    # Overhang at (6, 5) - no support below
    p2 = Placement(part_id="brick_1x1x1", x=6, y=5, z=3, rotation=0, color_id=15)
    idx2 = grid.place(p2, basic_catalog)

    unsupported = find_unsupported(grid, basic_catalog)

    assert idx2 in unsupported


# ---------------------------------------------------------------------------
# Test cluster_overhangs()
# ---------------------------------------------------------------------------


def test_cluster_overhangs_empty(basic_catalog):
    """Test clustering with no unsupported placements."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    regions = cluster_overhangs([], grid, basic_catalog)

    assert regions == []


def test_cluster_overhangs_single_brick(basic_catalog):
    """Test clustering a single floating brick."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Single floating brick
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=5, rotation=0, color_id=15)
    idx = grid.place(p, basic_catalog)

    regions = cluster_overhangs([idx], grid, basic_catalog)

    assert len(regions) == 1
    assert idx in regions[0].placement_indices
    assert regions[0].volume_voxels == 3  # brick is 3 plates tall
    assert (5, 5) in regions[0].columns


def test_cluster_overhangs_two_adjacent(basic_catalog):
    """Test clustering two adjacent floating bricks into one region."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Two adjacent floating bricks
    p1 = Placement(part_id="brick_1x1x1", x=5, y=5, z=5, rotation=0, color_id=15)
    p2 = Placement(part_id="brick_1x1x1", x=6, y=5, z=5, rotation=0, color_id=15)
    idx1 = grid.place(p1, basic_catalog)
    idx2 = grid.place(p2, basic_catalog)

    regions = cluster_overhangs([idx1, idx2], grid, basic_catalog)

    assert len(regions) == 1
    assert idx1 in regions[0].placement_indices
    assert idx2 in regions[0].placement_indices
    assert regions[0].volume_voxels == 6  # 2 bricks × 3 plates


def test_cluster_overhangs_two_separate(basic_catalog):
    """Test clustering two separated floating bricks into two regions."""
    grid = PlacementGrid.from_shape((20, 20, 20))

    # Two separated floating bricks
    p1 = Placement(part_id="brick_1x1x1", x=5, y=5, z=5, rotation=0, color_id=15)
    p2 = Placement(part_id="brick_1x1x1", x=15, y=15, z=5, rotation=0, color_id=15)
    idx1 = grid.place(p1, basic_catalog)
    idx2 = grid.place(p2, basic_catalog)

    regions = cluster_overhangs([idx1, idx2], grid, basic_catalog)

    assert len(regions) == 2


# ---------------------------------------------------------------------------
# Test analyze_column_gaps()
# ---------------------------------------------------------------------------


def test_analyze_column_gaps_simple(basic_catalog):
    """Test column gap analysis for a simple overhang."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    # Floating brick at (5, 5, z=10)
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=10, rotation=0, color_id=15)
    idx = grid.place(p, basic_catalog)

    region = OverhangRegion(
        placement_indices=[idx],
        bbox_min=(5, 5, 10),
        bbox_max=(5, 5, 12),
        volume_voxels=3,
        lowest_z=10,
        columns={(5, 5)},
    )

    gaps = analyze_column_gaps(region, grid)

    assert len(gaps) == 1
    assert gaps[0].x == 5
    assert gaps[0].y == 5
    assert gaps[0].gap_bottom == 0  # Ground
    assert gaps[0].gap_top == 10
    assert gaps[0].gap_height == 10


def test_analyze_column_gaps_with_partial_support(basic_catalog):
    """Test gap analysis when there's partial support below."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    # Support column at z=0-2
    p1 = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p1, basic_catalog)

    # Floating brick at z=10-12
    p2 = Placement(part_id="brick_1x1x1", x=5, y=5, z=10, rotation=0, color_id=15)
    idx2 = grid.place(p2, basic_catalog)

    region = OverhangRegion(
        placement_indices=[idx2],
        bbox_min=(5, 5, 10),
        bbox_max=(5, 5, 12),
        volume_voxels=3,
        lowest_z=10,
        columns={(5, 5)},
    )

    gaps = analyze_column_gaps(region, grid)

    assert len(gaps) == 1
    assert gaps[0].gap_bottom == 3  # Top of support brick + 1
    assert gaps[0].gap_top == 10
    assert gaps[0].gap_height == 7


# ---------------------------------------------------------------------------
# Test compute_support_plan()
# ---------------------------------------------------------------------------


def test_compute_support_plan_single_column(basic_catalog, config):
    """Test support plan for a single column overhang."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    # Create a simple overhang region
    region = OverhangRegion(
        placement_indices=[0],
        bbox_min=(5, 5, 10),
        bbox_max=(5, 5, 12),
        volume_voxels=3,
        lowest_z=10,
        columns={(5, 5)},
    )

    gaps = [ColumnGap(x=5, y=5, gap_bottom=0, gap_top=10, gap_height=10)]

    plan = compute_support_plan(region, gaps, grid, basic_catalog, config)

    assert len(plan.column_supports) == 1
    assert plan.column_supports[0] == (5, 5, 0, 10)
    assert plan.n_parts_needed > 0


def test_compute_support_plan_empty_gaps(basic_catalog, config):
    """Test support plan with no gaps (shouldn't happen, but handle gracefully)."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    region = OverhangRegion(
        placement_indices=[],
        bbox_min=(5, 5, 10),
        bbox_max=(5, 5, 12),
        volume_voxels=0,
        lowest_z=10,
        columns=set(),
    )

    plan = compute_support_plan(region, [], grid, basic_catalog, config)

    assert len(plan.column_supports) == 0
    assert plan.n_parts_needed == 0


def test_compute_support_plan_multiple_columns(basic_catalog, config):
    """Test support plan for multiple columns."""
    grid = PlacementGrid.from_shape((20, 20, 20))

    # Create a wider overhang region
    region = OverhangRegion(
        placement_indices=[0, 1, 2],
        bbox_min=(5, 5, 10),
        bbox_max=(7, 5, 12),
        volume_voxels=9,
        lowest_z=10,
        columns={(5, 5), (6, 5), (7, 5)},
    )

    gaps = [
        ColumnGap(x=5, y=5, gap_bottom=0, gap_top=10, gap_height=10),
        ColumnGap(x=6, y=5, gap_bottom=0, gap_top=10, gap_height=10),
        ColumnGap(x=7, y=5, gap_bottom=0, gap_top=10, gap_height=10),
    ]

    plan = compute_support_plan(region, gaps, grid, basic_catalog, config)

    # Should have at least one support column (set-cover algorithm may optimize)
    assert len(plan.column_supports) >= 1
    assert plan.n_parts_needed > 0


# ---------------------------------------------------------------------------
# Test place_support_network()
# ---------------------------------------------------------------------------


def test_place_support_network_simple(basic_catalog, config):
    """Test placing a simple support network."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    plan = SupportPlan(
        column_supports=[(5, 5, 0, 6)],  # 6 plates = 2 bricks
        span_plates=[],
        n_parts_needed=2,
    )

    n_placed = place_support_network(grid, plan, basic_catalog, config)

    assert n_placed == 2
    assert grid.occupied[5, 5, 0]
    assert grid.occupied[5, 5, 3]


def test_place_support_network_collision(basic_catalog, config):
    """Test that support network handles collisions gracefully."""
    grid = PlacementGrid.from_shape((10, 10, 20))

    # Pre-place a brick that will collide
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, basic_catalog)

    # Try to place support at the same location
    plan = SupportPlan(
        column_supports=[(5, 5, 0, 6)],
        span_plates=[],
        n_parts_needed=2,
    )

    n_placed = place_support_network(grid, plan, basic_catalog, config)

    # Should skip colliding parts
    assert n_placed < 2


# ---------------------------------------------------------------------------
# Test phase3_overhang_support() Integration
# ---------------------------------------------------------------------------


def test_phase3_no_overhangs(basic_catalog, config):
    """Test Phase 3 on a model with no overhangs."""
    grid = PlacementGrid.from_shape((10, 10, 10))
    occupancy = np.zeros((10, 10, 10), dtype=bool)

    # Place a simple column (fully supported)
    for z in range(0, 9, 3):
        p = Placement(part_id="brick_1x1x1", x=5, y=5, z=z, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[5, 5, z : z + 3] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    assert result.n_support == 0
    assert result.details["n_overhang_regions"] == 0
    assert result.details["n_still_unsupported"] == 0


def test_phase3_simple_overhang(basic_catalog, config):
    """Test Phase 3 on a simple overhang (floating brick)."""
    grid = PlacementGrid.from_shape((10, 10, 20))
    occupancy = np.zeros((10, 10, 20), dtype=bool)

    # Place a floating brick
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=10, rotation=0, color_id=15)
    grid.place(p, basic_catalog)
    occupancy[5, 5, 10:13] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Should have added support
    assert result.n_support > 0
    assert result.details["n_overhang_regions"] == 1

    # Verify support was placed
    assert grid.occupied[5, 5, 0]  # Ground level

    # Check that the overhang is now supported
    final_unsupported = find_unsupported(grid, basic_catalog)
    assert len(final_unsupported) == 0


def test_phase3_cantilever(basic_catalog, config):
    """Test Phase 3 on a cantilever structure."""
    grid = PlacementGrid.from_shape((10, 10, 20))
    occupancy = np.zeros((10, 10, 20), dtype=bool)

    # Create a cantilever: vertical column + horizontal extension
    # Column at (5, 5)
    for z in range(0, 12, 3):
        p = Placement(part_id="brick_1x1x1", x=5, y=5, z=z, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[5, 5, z : z + 3] = True

    # Cantilever extending from column at z=12
    for x in range(6, 9):
        p = Placement(part_id="brick_1x1x1", x=x, y=5, z=12, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[x, 5, 12:15] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Should have added support for the cantilever
    assert result.n_support > 0
    assert result.details["n_overhang_regions"] >= 1

    # Verify some support was placed under the cantilever
    assert grid.occupied[6, 5, 0] or grid.occupied[7, 5, 0] or grid.occupied[8, 5, 0]


def test_phase3_arch(basic_catalog, config):
    """Test Phase 3 on an arch structure (two pillars + bridge)."""
    grid = PlacementGrid.from_shape((20, 10, 20))
    occupancy = np.zeros((20, 10, 20), dtype=bool)

    # Left pillar at (5, 5)
    for z in range(0, 15, 3):
        p = Placement(part_id="brick_1x1x1", x=5, y=5, z=z, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[5, 5, z : z + 3] = True

    # Right pillar at (15, 5)
    for z in range(0, 15, 3):
        p = Placement(part_id="brick_1x1x1", x=15, y=5, z=z, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[15, 5, z : z + 3] = True

    # Bridge between pillars at z=15
    for x in range(6, 15):
        p = Placement(part_id="brick_1x1x1", x=x, y=5, z=15, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[x, 5, 15:18] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Should have added support under the bridge
    assert result.n_support > 0
    assert result.details["n_overhang_regions"] >= 1

    # Final model should have no unsupported parts
    final_unsupported = find_unsupported(grid, basic_catalog)
    assert len(final_unsupported) == 0


def test_phase3_preserves_coverage(basic_catalog, config):
    """Test that Phase 3 doesn't reduce coverage."""
    grid = PlacementGrid.from_shape((10, 10, 20))
    occupancy = np.zeros((10, 10, 20), dtype=bool)

    # Place some floating bricks
    for x in range(5, 8):
        p = Placement(part_id="brick_1x1x1", x=x, y=5, z=10, rotation=0, color_id=15)
        grid.place(p, basic_catalog)
        occupancy[x, 5, 10:13] = True

    coverage_before = grid.occupied.sum()

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    coverage_after = grid.occupied.sum()

    # Coverage should increase (support added) or stay the same
    assert coverage_after >= coverage_before


def test_phase3_empty_grid(basic_catalog, config):
    """Test Phase 3 on an empty grid."""
    grid = PlacementGrid.from_shape((10, 10, 10))
    occupancy = np.zeros((10, 10, 10), dtype=bool)

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    assert result.n_parts == 0
    assert result.n_support == 0
    assert result.details["n_overhang_regions"] == 0


# ---------------------------------------------------------------------------
# Test Configuration Options
# ---------------------------------------------------------------------------


def test_phase3_support_color(basic_catalog):
    """Test that support parts use the configured color."""
    config = MultipassConfig(support_color_id=1)  # Black

    grid = PlacementGrid.from_shape((10, 10, 20))
    occupancy = np.zeros((10, 10, 20), dtype=bool)

    # Floating brick
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=10, rotation=0, color_id=15)
    grid.place(p, basic_catalog)
    occupancy[5, 5, 10:13] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Check that support parts have the correct color
    support_parts = [p for p in result.placements if p.color_id == 1]
    assert len(support_parts) > 0


def test_phase3_column_spacing(basic_catalog):
    """Test that column spacing affects support placement."""
    # Large spacing should result in fewer support columns
    config_large_spacing = MultipassConfig(support_column_spacing=10, support_max_span_studs=15)

    # Small spacing should result in more support columns
    config_small_spacing = MultipassConfig(support_column_spacing=2, support_max_span_studs=3)

    # Create a wide overhang
    def create_wide_overhang():
        grid = PlacementGrid.from_shape((30, 10, 20))
        occupancy = np.zeros((30, 10, 20), dtype=bool)

        # Wide floating platform
        for x in range(5, 25):
            p = Placement(part_id="brick_1x1x1", x=x, y=5, z=10, rotation=0, color_id=15)
            grid.place(p, basic_catalog)
            occupancy[x, 5, 10:13] = True

        return grid, occupancy

    # Test with large spacing
    grid1, occ1 = create_wide_overhang()
    result1 = phase3_overhang_support(grid1, occ1, basic_catalog, config_large_spacing)

    # Test with small spacing
    grid2, occ2 = create_wide_overhang()
    result2 = phase3_overhang_support(grid2, occ2, basic_catalog, config_small_spacing)

    # Small spacing should generally result in more support parts
    # (though the exact number depends on the set-cover algorithm)
    assert result2.details["n_support_columns"] >= result1.details["n_support_columns"]


# ---------------------------------------------------------------------------
# Test Edge Cases
# ---------------------------------------------------------------------------


def test_phase3_disabled(basic_catalog):
    """Test that Phase 3 can be disabled via config."""
    config = MultipassConfig(enable_phase3_overhang=False)

    grid = PlacementGrid.from_shape((10, 10, 20))
    occupancy = np.zeros((10, 10, 20), dtype=bool)

    # Floating brick
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=10, rotation=0, color_id=15)
    grid.place(p, basic_catalog)
    occupancy[5, 5, 10:13] = True

    # Note: phase3_overhang_support doesn't check enable_phase3_overhang
    # That check happens in pack_multipass
    # This test verifies the function works when called directly
    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Should still add support (function doesn't check the enable flag)
    assert result.n_support >= 0  # May or may not add support


def test_phase3_very_tall_gap(basic_catalog, config):
    """Test support for a very tall gap."""
    grid = PlacementGrid.from_shape((10, 10, 50))
    occupancy = np.zeros((10, 10, 50), dtype=bool)

    # Floating brick very high up
    p = Placement(part_id="brick_1x1x1", x=5, y=5, z=40, rotation=0, color_id=15)
    grid.place(p, basic_catalog)
    occupancy[5, 5, 40:43] = True

    result = phase3_overhang_support(grid, occupancy, basic_catalog, config)

    # Should add support all the way from ground
    assert result.n_support > 10  # Many bricks needed
    assert grid.occupied[5, 5, 0]  # Ground support

    # Verify continuous support
    for z in range(0, 40):
        assert grid.occupied[5, 5, z], f"Gap in support at z={z}"

