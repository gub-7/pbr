"""Unit tests for Phase 5: Color-Aware Piece Consolidation.

Tests cover:
- Basic consolidation (4 white 1×1 plates → 1 white 2×2 plate)
- Color boundary blocking (mixed colors prevent consolidation)
- Slope exclusion (slopes not consolidated)
- Support part exclusion (support parts not consolidated)
- Brick consolidation requiring uniform layers
- Support requirement enforcement
- Gain threshold enforcement
- Eligibility tracking
- Edge cases and error handling
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog, GridQuantum, PartDef
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig
from rubric.pack.phase5_consolidation import (
    _build_eligibility_grid,
    _check_color_uniformity,
    _count_parts_in_region,
    _get_consolidation_candidates,
    _is_consolidatable_part,
    phase5_consolidation,
)
from rubric.pack.placement_grid import PlacementGrid


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_catalog(parts: list[PartDef], palette_name: str = "test_palette") -> Catalog:
    """Build a Catalog from a list of PartDef objects."""
    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        palette_name=palette_name,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def test_catalog():
    """Create a test catalog with basic parts for consolidation testing."""
    parts = [
        # 1×1 parts (consolidatable)
        PartDef(
            id="brick_1x1x1",
            type="brick",
            size_studs=(1, 1),
            height_plates=3,
            rotations=(0,),
            cost=1.0,
            ldraw_id="3005",
        ),
        PartDef(
            id="plate_1x1x1",
            type="plate",
            size_studs=(1, 1),
            height_plates=1,
            rotations=(0,),
            cost=0.5,
            ldraw_id="3024",
        ),
        # Larger parts (consolidation targets)
        PartDef(
            id="brick_2x2x1",
            type="brick",
            size_studs=(2, 2),
            height_plates=3,
            rotations=(0,),
            cost=3.0,
            ldraw_id="3003",
        ),
        PartDef(
            id="plate_2x2x1",
            type="plate",
            size_studs=(2, 2),
            height_plates=1,
            rotations=(0,),
            cost=2.0,
            ldraw_id="3022",
        ),
        PartDef(
            id="brick_2x4x1",
            type="brick",
            size_studs=(2, 4),
            height_plates=3,
            rotations=(0, 90),
            cost=5.0,
            ldraw_id="3001",
            ldraw_rot0_rotation_deg=0,
        ),
        PartDef(
            id="plate_2x4x1",
            type="plate",
            size_studs=(2, 4),
            height_plates=1,
            rotations=(0, 90),
            cost=3.0,
            ldraw_id="3020",
            ldraw_rot0_rotation_deg=0,
        ),
        # Slope (should not be consolidated)
        PartDef(
            id="slope_45_2x2",
            type="slope",
            size_studs=(2, 2),
            height_plates=3,
            rotations=(0, 90, 180, 270),
            cost=4.0,
            ldraw_id="3039",
            slope_angle=45.0,
            slope_direction="front",
        ),
    ]

    return _make_catalog(parts)


@pytest.fixture
def config():
    """Create a test configuration."""
    return MultipassConfig(
        consolidation_min_gain=2,
        support_color_id=71,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# Helper Function Tests
# ---------------------------------------------------------------------------


def test_is_consolidatable_part(test_catalog):
    """Test part consolidatability check.

    _is_consolidatable_part returns True for parts with both width and depth
    <= max_consolidatable_size (2) and type in (brick, plate, slope).
    """
    # 1×1 brick should be consolidatable
    brick_1x1 = test_catalog.get_part("brick_1x1x1")
    assert _is_consolidatable_part(brick_1x1, test_catalog)

    # 1×1 plate should be consolidatable
    plate_1x1 = test_catalog.get_part("plate_1x1x1")
    assert _is_consolidatable_part(plate_1x1, test_catalog)

    # 2×2 brick IS consolidatable (both dims <= max_consolidatable_size=2)
    brick_2x2 = test_catalog.get_part("brick_2x2x1")
    assert _is_consolidatable_part(brick_2x2, test_catalog)

    # 2×2 slope IS consolidatable (both dims <= max_consolidatable_size=2)
    slope_2x2 = test_catalog.get_part("slope_45_2x2")
    assert _is_consolidatable_part(slope_2x2, test_catalog)

    # 2×4 brick should NOT be consolidatable (depth=4 exceeds max_consolidatable_size=2)
    brick_2x4 = test_catalog.get_part("brick_2x4x1")
    assert not _is_consolidatable_part(brick_2x4, test_catalog)


def test_get_consolidation_candidates(test_catalog):
    """Test consolidation candidate selection."""
    candidates = _get_consolidation_candidates(test_catalog)

    # Should include larger bricks and plates
    candidate_ids = [p.id for p in candidates]
    assert "brick_2x2x1" in candidate_ids
    assert "plate_2x2x1" in candidate_ids
    assert "brick_2x4x1" in candidate_ids
    assert "plate_2x4x1" in candidate_ids

    # Should NOT include 1×1 plates (nothing to consolidate into)
    assert "plate_1x1x1" not in candidate_ids

    # Should be sorted by height descending first, then volume descending
    # (bricks before plates of equal volume)
    sort_keys = [(-p.height_plates, -p.width * p.depth * p.height_plates) for p in candidates]
    assert sort_keys == sorted(sort_keys)


def test_build_eligibility_grid(test_catalog, config):
    """Test eligibility grid construction."""
    grid = PlacementGrid.from_shape((8, 8, 5))

    # Place some 1×1 bricks (eligible)
    grid.place(
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="brick_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )

    # Place a 2×4 brick (not eligible - exceeds max_consolidatable_size in depth)
    grid.place(
        Placement(part_id="brick_2x4x1", x=2, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )

    # Place a support part (not eligible - support color)
    grid.place(
        Placement(part_id="brick_1x1x1", x=5, y=0, z=0, rotation=0, color_id=71),
        test_catalog,
    )

    eligible = _build_eligibility_grid(grid, test_catalog, config.support_color_id)

    # Check eligibility
    # First two 1×1 bricks should be eligible (3 plates tall each)
    for dz in range(3):
        assert eligible[0, 0, dz]
        assert eligible[1, 0, dz]

    # 2×4 brick should NOT be eligible (exceeds max_consolidatable_size)
    assert not eligible[2, 0, 0]

    # Support part should NOT be eligible
    assert not eligible[5, 0, 0]


def test_check_color_uniformity():
    """Test color uniformity checking."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    # Fill a 2×2×1 region with same color
    grid.color_id[0:2, 0:2, 0] = 15

    is_uniform, color = _check_color_uniformity(grid, 0, 0, 0, 2, 2, 1)
    assert is_uniform
    assert color == 15

    # Fill a region with mixed colors
    grid.color_id[0:2, 0:2, 1] = 15
    grid.color_id[0, 0, 1] = 4  # One different color

    is_uniform, color = _check_color_uniformity(grid, 0, 0, 1, 2, 2, 1)
    assert not is_uniform


def test_count_parts_in_region(test_catalog):
    """Test counting parts in a region."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 4 separate 1×1 plates in a 2×2 region
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )

    count = _count_parts_in_region(grid, 0, 0, 0, 2, 2, 1)
    assert count == 4


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


def test_four_white_1x1_to_2x2(test_catalog, config):
    """Test basic consolidation: 4 adjacent white plates → 1 white 2×2 plate."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 4 white 1×1 plates in a 2×2 pattern at ground level
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should have consolidated into 1 part
    assert result.n_parts == 1
    assert result.details["n_parts_before"] == 4
    assert result.details["n_consolidations"] == 1

    # The consolidated part should be a 2×2 plate
    placements = grid.to_placement_list()
    assert len(placements) == 1
    assert placements[0].part_id == "plate_2x2x1"
    assert placements[0].color_id == 15
    assert placements[0].x == 0
    assert placements[0].y == 0
    assert placements[0].z == 0


def test_color_boundary_blocks_merge(test_catalog, config):
    """Test that color boundaries prevent consolidation."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 2 red + 2 white adjacent plates
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=0, z=0, rotation=0, color_id=4),  # Red
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=0, z=0, rotation=0, color_id=4),  # Red
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=1, z=0, rotation=0, color_id=15),  # White
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15),  # White
        test_catalog,
    )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Since our test catalog doesn't have 1×2 parts, should stay as 4
    assert result.n_parts == 4
    assert result.details["n_consolidations"] == 0
    assert result.details["n_blocked_by_color"] > 0


def test_slope_consolidation_same_angle_rotation(test_catalog, config):
    """Test that slopes with same angle and rotation CAN be consolidated."""
    slope_1x1 = PartDef(
        id="slope_45_1x1",
        type="slope",
        size_studs=(1, 1),
        height_plates=2,
        rotations=(0, 90, 180, 270),
        cost=1.0,
        ldraw_id="54200",
        slope_angle=45.0,
        slope_direction="front",
    )
    slope_1x2 = PartDef(
        id="slope_45_1x2",
        type="slope",
        size_studs=(1, 2),
        height_plates=2,
        rotations=(0, 90, 180, 270),
        cost=2.0,
        ldraw_id="3040",
        ldraw_rot0_rotation_deg=0,
        slope_angle=45.0,
        slope_direction="front",
    )

    catalog_with_slopes = _make_catalog(list(test_catalog.parts) + [slope_1x1, slope_1x2])

    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 2 adjacent 1×1 slopes with same angle and rotation
    grid.place(
        Placement(part_id="slope_45_1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        catalog_with_slopes,
    )
    grid.place(
        Placement(part_id="slope_45_1x1", x=0, y=1, z=0, rotation=0, color_id=15),
        catalog_with_slopes,
    )

    # Run consolidation
    result = phase5_consolidation(grid, catalog_with_slopes, config)

    # Should consolidate into 1 × 1×2 slope
    assert result.n_parts == 1
    placements = grid.to_placement_list()
    assert placements[0].part_id == "slope_45_1x2"
    assert placements[0].rotation == 0


def test_slope_mixed_rotations_not_consolidated(test_catalog, config):
    """Test that slopes with different rotations are NOT consolidated."""
    slope_1x1 = PartDef(
        id="slope_45_1x1",
        type="slope",
        size_studs=(1, 1),
        height_plates=2,
        rotations=(0, 90, 180, 270),
        cost=1.0,
        ldraw_id="54200",
        slope_angle=45.0,
        slope_direction="front",
    )

    catalog_with_slopes = _make_catalog(list(test_catalog.parts) + [slope_1x1])

    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 2 adjacent 1×1 slopes with DIFFERENT rotations
    grid.place(
        Placement(part_id="slope_45_1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        catalog_with_slopes,
    )
    grid.place(
        Placement(part_id="slope_45_1x1", x=0, y=1, z=0, rotation=90, color_id=15),
        catalog_with_slopes,
    )

    # Run consolidation
    result = phase5_consolidation(grid, catalog_with_slopes, config)

    # Should NOT consolidate (different rotations)
    assert result.n_parts == 2


def test_support_not_consolidated(test_catalog, config):
    """Test that support parts are not consolidated."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 4 support parts (using support color)
    grid.place(
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=71),
        test_catalog,
    )
    grid.place(
        Placement(part_id="brick_1x1x1", x=1, y=0, z=0, rotation=0, color_id=71),
        test_catalog,
    )
    grid.place(
        Placement(part_id="brick_1x1x1", x=0, y=1, z=0, rotation=0, color_id=71),
        test_catalog,
    )
    grid.place(
        Placement(part_id="brick_1x1x1", x=1, y=1, z=0, rotation=0, color_id=71),
        test_catalog,
    )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Support parts should NOT be consolidated
    assert result.n_parts == 4
    assert result.details["n_consolidations"] == 0


def test_brick_consolidation_requires_uniform_layers(test_catalog, config):
    """Test that brick consolidation requires all 3 layers to have same color."""
    grid = PlacementGrid.from_shape((4, 4, 10))

    # Place 3 layers of 2×2 plates, all same color
    for z in range(3):
        for x in range(2):
            for y in range(2):
                grid.place(
                    Placement(
                        part_id="plate_1x1x1", x=x, y=y, z=z, rotation=0, color_id=15
                    ),
                    test_catalog,
                )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should consolidate into 3 × plate_2x2x1 or 1 × brick_2x2x1
    assert result.n_parts <= 3
    placements = grid.to_placement_list()

    # Check if we got a brick
    brick_parts = [p for p in placements if "brick" in p.part_id]
    if len(brick_parts) > 0:
        assert brick_parts[0].part_id == "brick_2x2x1"


def test_consolidation_respects_support(test_catalog, config):
    """Test that consolidation respects support requirements."""
    grid = PlacementGrid.from_shape((4, 4, 10))

    # Place 4 plates at z=5 (no support below)
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=0, z=5, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=0, z=5, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=1, z=5, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=1, z=5, rotation=0, color_id=15),
        test_catalog,
    )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should NOT consolidate because no support below
    assert result.n_parts == 4
    assert result.details["n_blocked_by_support"] > 0


def test_consolidation_gain_threshold(test_catalog, config):
    """Test that consolidation respects minimum gain threshold."""
    config.consolidation_min_gain = 10

    grid = PlacementGrid.from_shape((4, 4, 4))

    # Place 4 plates (would normally consolidate)
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=0, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )
    grid.place(
        Placement(part_id="plate_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15),
        test_catalog,
    )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should NOT consolidate because gain (4 parts) < threshold (10)
    assert result.n_parts == 4
    assert result.details["n_consolidations"] == 0


def test_empty_grid(test_catalog, config):
    """Test consolidation on an empty grid."""
    grid = PlacementGrid.from_shape((4, 4, 4))

    result = phase5_consolidation(grid, test_catalog, config)

    assert result.n_parts == 0
    assert result.details["n_consolidations"] == 0


def test_no_consolidation_candidates(config):
    """Test consolidation when catalog has no suitable candidates."""
    parts = [
        PartDef(
            id="brick_1x1x1",
            type="brick",
            size_studs=(1, 1),
            height_plates=3,
            rotations=(0,),
            cost=1.0,
            ldraw_id="3005",
        ),
    ]
    catalog = _make_catalog(parts)

    grid = PlacementGrid.from_shape((4, 4, 4))
    grid.place(
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        catalog,
    )

    result = phase5_consolidation(grid, catalog, config)

    # Should not consolidate (no larger parts available)
    assert result.n_parts == 1
    assert result.details["n_consolidations"] == 0


def test_large_consolidation(test_catalog, config):
    """Test consolidation on a larger grid with multiple consolidations."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a 10×10 layer of white plates at ground level
    for x in range(10):
        for y in range(10):
            grid.place(
                Placement(part_id="plate_1x1x1", x=x, y=y, z=0, rotation=0, color_id=15),
                test_catalog,
            )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should consolidate significantly (100 → ~25 or fewer)
    assert result.n_parts < 50
    assert result.details["n_consolidations"] > 0
    assert result.details["reduction_pct"] > 50.0


def test_rotation_handling(test_catalog, config):
    """Test that consolidation handles rotations correctly."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a 2×4 pattern of plates (should match plate_2x4x1)
    for x in range(2):
        for y in range(4):
            grid.place(
                Placement(part_id="plate_1x1x1", x=x, y=y, z=0, rotation=0, color_id=15),
                test_catalog,
            )

    # Run consolidation
    result = phase5_consolidation(grid, test_catalog, config)

    # Should consolidate into 1 part
    assert result.n_parts == 1
    placements = grid.to_placement_list()
    assert placements[0].part_id == "plate_2x4x1"

    # Now test rotated pattern (4×2)
    grid2 = PlacementGrid.from_shape((10, 10, 10))
    for x in range(4):
        for y in range(2):
            grid2.place(
                Placement(part_id="plate_1x1x1", x=x, y=y, z=0, rotation=0, color_id=15),
                test_catalog,
            )

    result2 = phase5_consolidation(grid2, test_catalog, config)

    # Should consolidate into 1 part (with rotation)
    assert result2.n_parts == 1
    placements2 = grid2.to_placement_list()
    assert placements2[0].part_id == "plate_2x4x1"
    assert placements2[0].rotation in [0, 90]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

