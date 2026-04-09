"""Unit tests for rotation and placement logic.

Tests verify:
1. Dimension rotation is correct
2. Grid occupancy tracking prevents overlaps
3. LDraw export calculates correct center offsets
4. Rotation matrices are correct
"""

import numpy as np
import pytest

from rubric.pack.pack_general import _rotate_dimensions, PackerGrid
from rubric.export.ldraw import _get_rotation_matrix


class TestDimensionRotation:
    """Test dimension rotation logic."""

    def test_rotation_0_no_change(self):
        """Rotation 0° should not change dimensions."""
        w, h = _rotate_dimensions(2, 4, 0)
        assert w == 2
        assert h == 4

    def test_rotation_90_swaps(self):
        """Rotation 90° should swap dimensions."""
        w, h = _rotate_dimensions(2, 4, 90)
        assert w == 4
        assert h == 2

    def test_rotation_180_no_change(self):
        """Rotation 180° should not change dimensions."""
        w, h = _rotate_dimensions(2, 4, 180)
        assert w == 2
        assert h == 4

    def test_rotation_270_swaps(self):
        """Rotation 270° should swap dimensions."""
        w, h = _rotate_dimensions(2, 4, 270)
        assert w == 4
        assert h == 2

    def test_square_part_all_rotations(self):
        """Square parts should have same dimensions for all rotations."""
        for rot in [0, 90, 180, 270]:
            w, h = _rotate_dimensions(2, 2, rot)
            assert w == 2
            assert h == 2


class TestPackerGrid:
    """Test grid occupancy tracking and collision detection."""

    def test_can_place_empty_grid(self):
        """Should be able to place part in empty grid."""
        grid = PackerGrid((10, 10, 10))
        assert grid.can_place(0, 0, 0, 2, 4, 3)

    def test_can_place_out_of_bounds_x(self):
        """Should reject placement that exceeds X bounds."""
        grid = PackerGrid((10, 10, 10))
        assert not grid.can_place(9, 0, 0, 2, 4, 3)  # 9+2=11 > 10

    def test_can_place_out_of_bounds_y(self):
        """Should reject placement that exceeds Y bounds."""
        grid = PackerGrid((10, 10, 10))
        assert not grid.can_place(0, 9, 0, 2, 4, 3)  # 9+4=13 > 10

    def test_can_place_out_of_bounds_z(self):
        """Should reject placement that exceeds Z bounds."""
        grid = PackerGrid((10, 10, 10))
        assert not grid.can_place(0, 0, 9, 2, 4, 3)  # 9+3=12 > 10

    def test_place_marks_region(self):
        """Placing a part should mark all voxels as occupied."""
        grid = PackerGrid((10, 10, 10))
        grid.place(0, 0, 0, 2, 4, 3)

        # Check that region is marked
        assert grid.placed[0:2, 0:4, 0:3].all()

        # Check that outside region is not marked
        assert not grid.placed[2, 0, 0]
        assert not grid.placed[0, 4, 0]
        assert not grid.placed[0, 0, 3]

    def test_can_place_detects_collision(self):
        """Should detect collision with already-placed part."""
        grid = PackerGrid((10, 10, 10))

        # Place first part at (0, 0, 0) size 2×4×3
        grid.place(0, 0, 0, 2, 4, 3)

        # Try to place overlapping part - should fail
        assert not grid.can_place(0, 0, 0, 2, 4, 3)  # Exact overlap
        assert not grid.can_place(1, 1, 1, 2, 4, 3)  # Partial overlap
        assert not grid.can_place(0, 2, 0, 2, 4, 3)  # Overlaps in Y

    def test_can_place_adjacent_parts(self):
        """Should allow adjacent parts (no overlap)."""
        grid = PackerGrid((10, 10, 10))

        # Place first part at (0, 0, 0) size 2×4×3
        grid.place(0, 0, 0, 2, 4, 3)

        # Adjacent parts should be allowed
        assert grid.can_place(2, 0, 0, 2, 4, 3)  # Adjacent in X
        assert grid.can_place(0, 4, 0, 2, 4, 3)  # Adjacent in Y
        assert grid.can_place(0, 0, 3, 2, 4, 3)  # Stacked in Z

    def test_rotation_collision_detection(self):
        """Test collision detection with rotated parts."""
        grid = PackerGrid((10, 10, 10))

        # Place 2×4 brick at rotation 0°
        grid.place(0, 0, 0, 2, 4, 3)
        # Occupies [0,2) × [0,4) × [0,3)

        # Try to place 2×4 brick at rotation 90° (becomes 4×2)
        # At (0, 4, 0) should be OK (adjacent)
        assert grid.can_place(0, 4, 0, 4, 2, 3)

        # At (1, 0, 0) should fail (overlaps)
        assert not grid.can_place(1, 0, 0, 4, 2, 3)

    def test_has_support_ground(self):
        """Parts on ground (z=0) should have support."""
        grid = PackerGrid((10, 10, 10))
        assert grid.has_support(0, 0, 0, 2, 4)

    def test_has_support_floating(self):
        """Floating parts (no support below) should fail."""
        grid = PackerGrid((10, 10, 10))
        assert not grid.has_support(0, 0, 1, 2, 4)

    def test_has_support_stacked(self):
        """Parts stacked on other parts should have support."""
        grid = PackerGrid((10, 10, 10))

        # Place base part
        grid.place(0, 0, 0, 2, 4, 3)

        # Part directly above should have support
        assert grid.has_support(0, 0, 3, 2, 4)

        # Part partially above should have support (any overlap)
        assert grid.has_support(1, 1, 3, 2, 4)

        # Part completely to the side should not have support
        assert not grid.has_support(2, 0, 3, 2, 4)


class TestRotationMatrices:
    """Test LDraw rotation matrix generation."""

    def test_rotation_0_identity(self):
        """Rotation 0° should be identity matrix."""
        m = _get_rotation_matrix(0)
        assert m == (1, 0, 0, 0, 1, 0, 0, 0, 1)

    def test_rotation_90(self):
        """Rotation 90° around Y-axis."""
        m = _get_rotation_matrix(90)
        assert m == (0, 0, 1, 0, 1, 0, -1, 0, 0)

    def test_rotation_180(self):
        """Rotation 180° around Y-axis."""
        m = _get_rotation_matrix(180)
        assert m == (-1, 0, 0, 0, 1, 0, 0, 0, -1)

    def test_rotation_270(self):
        """Rotation 270° around Y-axis."""
        m = _get_rotation_matrix(270)
        assert m == (0, 0, -1, 0, 1, 0, 1, 0, 0)

    def test_rotation_matrix_orthogonal(self):
        """Rotation matrices should be orthogonal (det=1, R^T R = I)."""
        for rot in [0, 90, 180, 270]:
            m = _get_rotation_matrix(rot)
            # Convert to 3×3 numpy matrix
            R = np.array([
                [m[0], m[1], m[2]],
                [m[3], m[4], m[5]],
                [m[6], m[7], m[8]]
            ])

            # Check determinant = ±1
            det = np.linalg.det(R)
            assert np.isclose(abs(det), 1.0), f"Rotation {rot}° has det={det}"

            # Check R^T R = I
            RtR = R.T @ R
            I = np.eye(3)
            assert np.allclose(RtR, I), f"Rotation {rot}° not orthogonal"


class TestCompleteFlow:
    """Integration tests for complete placement flow."""

    def test_no_overlaps_simple_pattern(self):
        """Place multiple parts and verify no overlaps."""
        grid = PackerGrid((10, 10, 10))

        placements = [
            (0, 0, 0, 2, 4, 3),  # 2×4 brick at origin
            (2, 0, 0, 2, 4, 3),  # Adjacent in X
            (0, 4, 0, 2, 4, 3),  # Adjacent in Y
            (4, 0, 0, 4, 2, 3),  # Rotated 2×4 (now 4×2)
        ]

        for x, y, z, w, h, height in placements:
            assert grid.can_place(x, y, z, w, h, height), \
                f"Cannot place part at ({x}, {y}, {z}) size {w}×{h}×{height}"
            grid.place(x, y, z, w, h, height)

        # Verify total occupied voxels
        expected_voxels = 4 * (2 * 4 * 3)  # 4 parts, each 2×4×3 = 24 voxels
        assert grid.placed.sum() == expected_voxels

    def test_stacking_pattern(self):
        """Test vertical stacking with support."""
        grid = PackerGrid((10, 10, 10))

        # Layer 0: 4×4 plate (height=1)
        grid.place(0, 0, 0, 4, 4, 1)
        assert grid.placed[0:4, 0:4, 0:1].all()

        # Layer 1: 2×2 plate on top (with support)
        assert grid.has_support(0, 0, 1, 2, 2)
        grid.place(0, 0, 1, 2, 2, 1)

        # Layer 1: Another 2×2 plate adjacent
        assert grid.has_support(2, 0, 1, 2, 2)
        grid.place(2, 0, 1, 2, 2, 1)

        # Layer 2: 2×4 brick (height=3)
        assert grid.has_support(0, 0, 2, 2, 4)
        grid.place(0, 0, 2, 2, 4, 3)

        # Verify no overlaps
        expected = 4*4*1 + 2*2*1 + 2*2*1 + 2*4*3
        assert grid.placed.sum() == expected

    def test_rotation_prevents_overlap(self):
        """Verify rotated parts don't overlap."""
        grid = PackerGrid((10, 10, 10))

        # Place 1×4 brick horizontally at (0, 0, 0)
        grid.place(0, 0, 0, 1, 4, 3)
        # Occupies [0,1) × [0,4) × [0,3)

        # Try to place 1×4 brick vertically (rotated 90°) at (1, 0, 0)
        # Rotated: 4×1, occupies [1,5) × [0,1) × [0,3)
        assert grid.can_place(1, 0, 0, 4, 1, 3)
        grid.place(1, 0, 0, 4, 1, 3)

        # Verify they dont overlap
        # Original: [0,1) x [0,4) x [0,3)
        # Rotated:  [1,5) x [0,1) x [0,3)
        # No overlap since x ranges are disjoint
        assert grid.placed[0, 0, 0]  # Original occupies (0,0,0)
        assert grid.placed[1, 0, 0]  # Rotated occupies (1,0,0)
        assert grid.placed[0, 1, 0]  # Original occupies (0,1,0) - y=1 is in [0,4)
        assert grid.placed[2, 0, 0]  # Rotated occupies (2,0,0) - x=2 is in [1,5)
        assert not grid.placed[0, 4, 0]  # Original stops at y=4
        assert not grid.placed[5, 0, 0]  # Rotated stops at x=5
        assert not grid.placed[1, 1, 0]  # Neither part covers (1,1,0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

