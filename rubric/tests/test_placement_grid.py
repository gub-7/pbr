"""Unit tests for PlacementGrid."""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog, load_catalog
from rubric.pack.pack_1x1 import Placement
from rubric.pack.placement_grid import PlacementGrid


@pytest.fixture
def simple_catalog(tmp_path):
    """Create a simple catalog with 1×1 and 2×2 parts."""
    catalog_data = {
        "units": {
            "stud_pitch_mm": 8.0,
            "plate_height_mm": 3.2,
        },
        "colors": {
            "palette": "lego_official_basic",
            "allow_custom_rgb": False,
        },
        "parts": [
            {
                "id": "brick_1x1x1",
                "type": "brick",
                "size_studs": [1, 1],
                "height_plates": 3,
                "rotations": [0],
                "cost": 1.0,
                "ldraw_id": "3005",
            },
            {
                "id": "plate_1x1x1",
                "type": "plate",
                "size_studs": [1, 1],
                "height_plates": 1,
                "rotations": [0],
                "cost": 0.5,
                "ldraw_id": "3024",
            },
            {
                "id": "brick_2x2x1",
                "type": "brick",
                "size_studs": [2, 2],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 2.0,
                "ldraw_id": "3003",
            },
            {
                "id": "plate_2x2x1",
                "type": "plate",
                "size_studs": [2, 2],
                "height_plates": 1,
                "rotations": [0, 90, 180, 270],
                "cost": 1.0,
                "ldraw_id": "3022",
            },
            {
                "id": "brick_2x4x1",
                "type": "brick",
                "size_studs": [2, 4],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 3.0,
                "ldraw_id": "3001",
                "ldraw_rot0_rotation_deg": 0,
            },
        ],
    }

    catalog_path = tmp_path / "test_catalog.json"
    import json

    with open(catalog_path, "w") as f:
        json.dump(catalog_data, f)

    return load_catalog(catalog_path)


class TestPlacementGridBasics:
    """Test basic PlacementGrid functionality."""

    def test_from_shape_creates_empty_grid(self):
        """Test that from_shape creates an empty grid with correct dimensions."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        assert grid.shape == (10, 10, 20)
        assert grid.occupied.shape == (10, 10, 20)
        assert grid.part_idx.shape == (10, 10, 20)
        assert grid.color_id.shape == (10, 10, 20)

        assert not grid.occupied.any()
        assert (grid.part_idx == -1).all()
        assert (grid.color_id == -1).all()
        assert len(grid.placements) == 0
        assert grid._next_idx == 0

    def test_place_1x1_brick(self, simple_catalog):
        """Test placing a single 1×1 brick."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        placement = Placement(
            part_id="brick_1x1x1",
            x=5,
            y=5,
            z=0,
            rotation=0,
            color_id=15,
        )

        idx = grid.place(placement, simple_catalog)

        assert idx == 0
        assert len(grid.placements) == 1
        assert grid.placements[0] == placement

        # Check occupied region (1×1 studs, 3 plates tall)
        assert grid.occupied[5, 5, 0:3].all()
        assert grid.occupied.sum() == 3

        # Check part_idx
        assert (grid.part_idx[5, 5, 0:3] == 0).all()

        # Check color_id
        assert (grid.color_id[5, 5, 0:3] == 15).all()

    def test_place_2x2_brick(self, simple_catalog):
        """Test placing a 2×2 brick."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        placement = Placement(
            part_id="brick_2x2x1",
            x=3,
            y=4,
            z=0,
            rotation=0,
            color_id=14,
        )

        idx = grid.place(placement, simple_catalog)

        assert idx == 0
        # 2×2 studs, 3 plates tall = 12 voxels
        assert grid.occupied.sum() == 12
        assert grid.occupied[3:5, 4:6, 0:3].all()
        assert (grid.part_idx[3:5, 4:6, 0:3] == 0).all()
        assert (grid.color_id[3:5, 4:6, 0:3] == 14).all()

    def test_place_multiple_parts(self, simple_catalog):
        """Test placing multiple non-overlapping parts."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
        p2 = Placement("brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=14)
        p3 = Placement("plate_1x1x1", x=0, y=0, z=3, rotation=0, color_id=4)

        idx1 = grid.place(p1, simple_catalog)
        idx2 = grid.place(p2, simple_catalog)
        idx3 = grid.place(p3, simple_catalog)

        assert idx1 == 0
        assert idx2 == 1
        assert idx3 == 2
        assert len(grid.placements) == 3
        assert grid.occupied.sum() == 7  # 3 + 3 + 1


class TestPlacementGridCollision:
    """Test collision detection."""

    def test_collision_detection_exact_overlap(self, simple_catalog):
        """Test that placing a part on top of another raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        p2 = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=14)

        with pytest.raises(ValueError, match="collides"):
            grid.place(p2, simple_catalog)

    def test_collision_detection_partial_overlap(self, simple_catalog):
        """Test collision with partial overlap."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # Place 2×2 brick at (0, 0)
        p1 = Placement("brick_2x2x1", x=0, y=0, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        # Try to place another 2×2 brick at (1, 1) - should overlap
        p2 = Placement("brick_2x2x1", x=1, y=1, z=0, rotation=0, color_id=14)

        with pytest.raises(ValueError, match="collides"):
            grid.place(p2, simple_catalog)

    def test_collision_detection_vertical_overlap(self, simple_catalog):
        """Test collision in vertical direction."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # Place brick at z=0 (occupies z=0,1,2)
        p1 = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        # Try to place plate at z=2 (would overlap)
        p2 = Placement("plate_1x1x1", x=5, y=5, z=2, rotation=0, color_id=14)

        with pytest.raises(ValueError, match="collides"):
            grid.place(p2, simple_catalog)

    def test_can_place_returns_false_on_collision(self, simple_catalog):
        """Test that can_place returns False for colliding placements."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_2x2x1", x=0, y=0, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        # Overlapping placement
        assert not grid.can_place("brick_2x2x1", 1, 1, 0, 0, simple_catalog)

        # Non-overlapping placement
        assert grid.can_place("brick_2x2x1", 3, 3, 0, 0, simple_catalog)


class TestPlacementGridBounds:
    """Test bounds checking."""

    def test_place_out_of_bounds_x(self, simple_catalog):
        """Test that placing out of X bounds raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x2x1", x=9, y=0, z=0, rotation=0, color_id=15)

        with pytest.raises(ValueError, match="exceeds grid bounds"):
            grid.place(p, simple_catalog)

    def test_place_out_of_bounds_y(self, simple_catalog):
        """Test that placing out of Y bounds raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x2x1", x=0, y=9, z=0, rotation=0, color_id=15)

        with pytest.raises(ValueError, match="exceeds grid bounds"):
            grid.place(p, simple_catalog)

    def test_place_out_of_bounds_z(self, simple_catalog):
        """Test that placing out of Z bounds raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=0, y=0, z=18, rotation=0, color_id=15)

        with pytest.raises(ValueError, match="exceeds grid bounds"):
            grid.place(p, simple_catalog)

    def test_place_negative_coordinates(self, simple_catalog):
        """Test that negative coordinates raise ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=-1, y=0, z=0, rotation=0, color_id=15)

        with pytest.raises(ValueError, match="negative coordinates"):
            grid.place(p, simple_catalog)

    def test_can_place_out_of_bounds(self, simple_catalog):
        """Test that can_place returns False for out-of-bounds placements."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        assert not grid.can_place("brick_2x2x1", 9, 0, 0, 0, simple_catalog)
        assert not grid.can_place("brick_2x2x1", 0, 9, 0, 0, simple_catalog)
        assert not grid.can_place("brick_1x1x1", 0, 0, 18, 0, simple_catalog)
        assert not grid.can_place("brick_1x1x1", -1, 0, 0, 0, simple_catalog)


class TestPlacementGridRemove:
    """Test part removal."""

    def test_remove_single_part(self, simple_catalog):
        """Test removing a part."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        idx = grid.place(p, simple_catalog)

        removed = grid.remove(idx, simple_catalog)

        assert removed == p
        assert grid.placements[idx] is None
        assert not grid.occupied.any()
        assert (grid.part_idx == -1).all()
        assert (grid.color_id == -1).all()

    def test_remove_one_of_many(self, simple_catalog):
        """Test removing one part when multiple are placed."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
        p2 = Placement("brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=14)
        p3 = Placement("brick_1x1x1", x=4, y=4, z=0, rotation=0, color_id=4)

        idx1 = grid.place(p1, simple_catalog)
        idx2 = grid.place(p2, simple_catalog)
        idx3 = grid.place(p3, simple_catalog)

        # Remove middle part
        grid.remove(idx2, simple_catalog)

        assert grid.placements[idx1] == p1
        assert grid.placements[idx2] is None
        assert grid.placements[idx3] == p3

        # Check that p1 and p3 regions are still occupied
        assert grid.occupied[0, 0, 0:3].all()
        assert grid.occupied[4, 4, 0:3].all()
        # Check that p2 region is cleared
        assert not grid.occupied[2, 2, 0:3].any()

    def test_remove_invalid_index(self, simple_catalog):
        """Test that removing invalid index raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        with pytest.raises(ValueError, match="Invalid placement index"):
            grid.remove(0, simple_catalog)

        with pytest.raises(ValueError, match="Invalid placement index"):
            grid.remove(-1, simple_catalog)

    def test_remove_already_removed(self, simple_catalog):
        """Test that removing already-removed part raises ValueError."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        idx = grid.place(p, simple_catalog)
        grid.remove(idx, simple_catalog)

        with pytest.raises(ValueError, match="already removed"):
            grid.remove(idx, simple_catalog)


class TestPlacementGridRotation:
    """Test rotation handling."""

    def test_place_2x4_brick_rotation_0(self, simple_catalog):
        """Test placing 2×4 brick at rotation 0."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x4x1", x=0, y=0, z=0, rotation=0, color_id=15)
        grid.place(p, simple_catalog)

        # At rotation 0: width=2, depth=4
        assert grid.occupied[0:2, 0:4, 0:3].all()
        assert grid.occupied.sum() == 2 * 4 * 3

    def test_place_2x4_brick_rotation_90(self, simple_catalog):
        """Test placing 2×4 brick at rotation 90."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x4x1", x=0, y=0, z=0, rotation=90, color_id=15)
        grid.place(p, simple_catalog)

        # At rotation 90: width=4, depth=2 (swapped)
        assert grid.occupied[0:4, 0:2, 0:3].all()
        assert grid.occupied.sum() == 4 * 2 * 3

    def test_can_place_respects_rotation(self, simple_catalog):
        """Test that can_place respects rotation for bounds checking."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # 2×4 brick at (7, 0) with rotation 0 should fit (needs 2×4 space)
        assert grid.can_place("brick_2x4x1", 7, 0, 0, 0, simple_catalog)

        # Same position with rotation 90 should NOT fit (would need 4×2 space)
        assert not grid.can_place("brick_2x4x1", 7, 0, 0, 90, simple_catalog)


class TestPlacementGridSupport:
    """Test support checking."""

    def test_has_support_ground_level(self, simple_catalog):
        """Test that parts at z=0 always have support."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        assert grid.has_support(0, 0, 0, 1, 1)
        assert grid.has_support(5, 5, 0, 2, 2)

    def test_has_support_with_part_below(self, simple_catalog):
        """Test that parts with occupied voxels below have support."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # Place brick at z=0
        p1 = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        # Check support for position directly above
        assert grid.has_support(5, 5, 3, 1, 1)

    def test_has_support_no_support(self, simple_catalog):
        """Test that parts without support below return False."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # No parts placed, z > 0 should have no support
        assert not grid.has_support(5, 5, 5, 1, 1)

    def test_has_support_partial_footprint(self, simple_catalog):
        """Test support with partial footprint coverage."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # Place 1×1 brick at (0, 0)
        p1 = Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
        grid.place(p1, simple_catalog)

        # 2×2 footprint at (0, 0, 3) should have support (partial overlap)
        assert grid.has_support(0, 0, 3, 2, 2)

        # 2×2 footprint at (5, 5, 3) should NOT have support (no overlap)
        assert not grid.has_support(5, 5, 3, 2, 2)


class TestPlacementGridColor:
    """Test color management."""

    def test_color_at_returns_correct_color(self, simple_catalog):
        """Test that color_at returns the correct color for occupied voxels."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=14)
        grid.place(p, simple_catalog)

        assert grid.color_at(5, 5, 0) == 14
        assert grid.color_at(5, 5, 1) == 14
        assert grid.color_at(5, 5, 2) == 14

    def test_color_at_unoccupied_returns_minus_one(self, simple_catalog):
        """Test that color_at returns -1 for unoccupied voxels."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        assert grid.color_at(0, 0, 0) == -1

    def test_color_at_out_of_bounds_returns_minus_one(self, simple_catalog):
        """Test that color_at returns -1 for out-of-bounds coordinates."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        assert grid.color_at(-1, 0, 0) == -1
        assert grid.color_at(0, -1, 0) == -1
        assert grid.color_at(0, 0, -1) == -1
        assert grid.color_at(20, 0, 0) == -1
        assert grid.color_at(0, 20, 0) == -1
        assert grid.color_at(0, 0, 30) == -1

    def test_set_color_updates_all_voxels(self, simple_catalog):
        """Test that set_color updates all voxels of a placement."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x2x1", x=0, y=0, z=0, rotation=0, color_id=15)
        idx = grid.place(p, simple_catalog)

        # Change color
        grid.set_color(idx, 4, simple_catalog)

        # Check all voxels
        for x in range(2):
            for y in range(2):
                for z in range(3):
                    assert grid.color_at(x, y, z) == 4

        # Check that placement was updated
        assert grid.placements[idx].color_id == 4

    def test_set_color_invalid_index(self, simple_catalog):
        """Test that set_color raises ValueError for invalid index."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        with pytest.raises(ValueError, match="Invalid placement index"):
            grid.set_color(0, 15, simple_catalog)


class TestPlacementGridUtilities:
    """Test utility methods."""

    def test_voxels_of_returns_correct_voxels(self, simple_catalog):
        """Test that voxels_of returns all voxels occupied by a part."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        idx = grid.place(p, simple_catalog)

        voxels = grid.voxels_of(idx, simple_catalog)

        assert len(voxels) == 3
        assert (5, 5, 0) in voxels
        assert (5, 5, 1) in voxels
        assert (5, 5, 2) in voxels

    def test_voxels_of_2x2_brick(self, simple_catalog):
        """Test voxels_of for a 2×2 brick."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_2x2x1", x=0, y=0, z=0, rotation=0, color_id=15)
        idx = grid.place(p, simple_catalog)

        voxels = grid.voxels_of(idx, simple_catalog)

        assert len(voxels) == 12  # 2×2×3
        assert (0, 0, 0) in voxels
        assert (1, 1, 2) in voxels

    def test_to_placement_list_excludes_removed(self, simple_catalog):
        """Test that to_placement_list excludes removed placements."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
        p2 = Placement("brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=14)
        p3 = Placement("brick_1x1x1", x=4, y=4, z=0, rotation=0, color_id=4)

        idx1 = grid.place(p1, simple_catalog)
        idx2 = grid.place(p2, simple_catalog)
        idx3 = grid.place(p3, simple_catalog)

        grid.remove(idx2, simple_catalog)

        placements = grid.to_placement_list()

        assert len(placements) == 2
        assert p1 in placements
        assert p2 not in placements
        assert p3 in placements

    def test_rebuild_from_placements(self, simple_catalog):
        """Test rebuilding grid from a placement list."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        placements = [
            Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
            Placement("brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=14),
            Placement("plate_1x1x1", x=4, y=4, z=0, rotation=0, color_id=4),
        ]

        grid.rebuild_from_placements(placements, simple_catalog)

        assert len(grid.placements) == 3
        assert grid.occupied.sum() == 7  # 3 + 3 + 1
        assert grid.color_at(0, 0, 0) == 15
        assert grid.color_at(2, 2, 0) == 14
        assert grid.color_at(4, 4, 0) == 4

    def test_find_exposed_surface_empty_grid(self, simple_catalog):
        """Test find_exposed_surface on empty grid."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        exposed = grid.find_exposed_surface()

        assert not exposed.any()

    def test_find_exposed_surface_single_brick(self, simple_catalog):
        """Test find_exposed_surface for a single isolated brick."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
        grid.place(p, simple_catalog)

        exposed = grid.find_exposed_surface()

        # All voxels of an isolated brick should be exposed
        assert exposed[5, 5, 0:3].all()
        assert exposed.sum() == 3

    def test_find_exposed_surface_interior_not_exposed(self, simple_catalog):
        """Test that interior voxels are not marked as exposed."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        # Create a 3×3×3 solid cube
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    p = Placement("plate_1x1x1", x=x, y=y, z=z, rotation=0, color_id=15)
                    grid.place(p, simple_catalog)

        exposed = grid.find_exposed_surface()

        # Center voxel (1, 1, 1) should NOT be exposed
        assert not exposed[1, 1, 1]

        # Corner and edge voxels should be exposed
        assert exposed[0, 0, 0]
        assert exposed[2, 2, 2]

    def test_get_stats(self, simple_catalog):
        """Test get_stats returns correct statistics."""
        grid = PlacementGrid.from_shape((10, 10, 20))

        p1 = Placement("brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
        p2 = Placement("brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=14)

        grid.place(p1, simple_catalog)
        grid.place(p2, simple_catalog)

        stats = grid.get_stats()

        assert stats["n_placements"] == 2
        assert stats["n_occupied"] == 6
        assert stats["n_total"] == 10 * 10 * 20
        assert stats["occupancy_pct"] == pytest.approx(100.0 * 6 / 2000)
        assert stats["n_colors"] == 2  # Two different colors

