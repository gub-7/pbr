"""Comprehensive collision detection tests for rotational artifacts fix.

Tests verify that the TDD implementation correctly handles:
1. Rectangular parts don't overlap when packed
2. LDraw export coordinates match grid occupancy
3. Rotation composition works correctly
4. Non-square parts require ldraw_rot0_rotation_deg field
"""

import numpy as np
import pytest
from pathlib import Path

from rubric.catalog.catalog import load_catalog, PartDef
from rubric.pack.pack_general import Placement, PackerGrid, _rotate_dimensions
from rubric.export.ldraw import _placement_to_ldraw_line, LDU_PER_STUD, LDU_PER_PLATE


class TestCatalogValidation:
    """Test catalog validation for ldraw_rot0_rotation_deg field."""

    def test_square_parts_allow_missing_ldraw_rot0(self, tmp_path):
        """Square parts can omit ldraw_rot0_rotation_deg (defaults to 0)."""
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_2x2",
                    "type": "brick",
                    "size_studs": [2, 2],
                    "height_plates": 3,
                    "rotations": [0],
                    "cost": 1.0,
                    "ldraw_id": "3003"
                }
            ]
        }""")

        # Should load without error
        catalog = load_catalog(catalog_path)
        part = catalog.get_part("brick_2x2")
        assert part.ldraw_rot0_rotation_deg == 0
        assert part.is_square is True

    def test_rectangular_parts_require_ldraw_rot0(self, tmp_path):
        """Non-square parts must specify ldraw_rot0_rotation_deg."""
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_2x4",
                    "type": "brick",
                    "size_studs": [2, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3001"
                }
            ]
        }""")

        # Should raise ValueError
        with pytest.raises(ValueError, match="must explicitly specify 'ldraw_rot0_rotation_deg'"):
            load_catalog(catalog_path)

    def test_rectangular_parts_with_ldraw_rot0_valid(self, tmp_path):
        """Rectangular parts with ldraw_rot0_rotation_deg should load successfully."""
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_2x4",
                    "type": "brick",
                    "size_studs": [2, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3001",
                    "ldraw_rot0_rotation_deg": 90
                }
            ]
        }""")

        catalog = load_catalog(catalog_path)
        part = catalog.get_part("brick_2x4")
        assert part.ldraw_rot0_rotation_deg == 90
        assert part.is_square is False

    def test_invalid_ldraw_rot0_value(self, tmp_path):
        """Invalid ldraw_rot0_rotation_deg values should be rejected."""
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_2x4",
                    "type": "brick",
                    "size_studs": [2, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3001",
                    "ldraw_rot0_rotation_deg": 45
                }
            ]
        }""")

        with pytest.raises(ValueError, match="must be 0, 90, 180, or 270"):
            load_catalog(catalog_path)


class TestGridOccupancyConsistency:
    """Test that grid occupancy matches rotated part dimensions."""

    def test_rectangular_part_rotation_0(self):
        """2×4 brick at rotation 0° occupies [x,x+2) × [y,y+4) × [z,z+3)."""
        grid = PackerGrid((10, 10, 10))

        # Place 2×4 brick at rotation 0°
        w, h = 2, 4
        w_rot, h_rot = _rotate_dimensions(w, h, 0)
        assert w_rot == 2 and h_rot == 4

        grid.place(0, 0, 0, w_rot, h_rot, 3)

        # Verify occupancy
        assert grid.placed[0:2, 0:4, 0:3].all()
        assert not grid.placed[2, 0, 0]
        assert not grid.placed[0, 4, 0]

    def test_rectangular_part_rotation_90(self):
        """2×4 brick at rotation 90° occupies [x,x+4) × [y,y+2) × [z,z+3)."""
        grid = PackerGrid((10, 10, 10))

        # Place 2×4 brick at rotation 90°
        w, h = 2, 4
        w_rot, h_rot = _rotate_dimensions(w, h, 90)
        assert w_rot == 4 and h_rot == 2

        grid.place(0, 0, 0, w_rot, h_rot, 3)

        # Verify occupancy
        assert grid.placed[0:4, 0:2, 0:3].all()
        assert not grid.placed[4, 0, 0]
        assert not grid.placed[0, 2, 0]

    def test_adjacent_rotated_parts_no_overlap(self):
        """Adjacent rotated parts should not overlap."""
        grid = PackerGrid((10, 10, 10))

        # Place 2×4 brick at (0,0,0) rotation 0°: occupies [0,2) × [0,4) × [0,3)
        grid.place(0, 0, 0, 2, 4, 3)

        # Place 2×4 brick at (2,0,0) rotation 90°: occupies [2,6) × [0,2) × [0,3)
        assert grid.can_place(2, 0, 0, 4, 2, 3)
        grid.place(2, 0, 0, 4, 2, 3)

        # Verify no overlaps
        # First brick: [0,2) × [0,4) × [0,3) = 2×4×3 = 24 voxels
        # Second brick: [2,6) × [0,2) × [0,3) = 4×2×3 = 24 voxels
        # Total: 48 voxels
        assert grid.placed.sum() == 48

    def test_overlapping_rotated_parts_detected(self):
        """Overlapping rotated parts should be detected."""
        grid = PackerGrid((10, 10, 10))

        # Place 2×4 brick at (0,0,0) rotation 0°: occupies [0,2) × [0,4) × [0,3)
        grid.place(0, 0, 0, 2, 4, 3)

        # Try to place 2×4 brick at (1,1,0) rotation 90°: occupies [1,5) × [1,3) × [0,3)
        # This overlaps with first brick at [1,2) × [1,3) × [0,3)
        assert not grid.can_place(1, 1, 0, 4, 2, 3)


class TestLDrawExportConsistency:
    """Test that LDraw export coordinates match grid occupancy."""

    def test_rotation_composition_0_plus_0(self, tmp_path):
        """Placement rotation=0 + ldraw_rot0=0 = final rotation 0."""
        catalog = self._create_test_catalog(tmp_path, ldraw_rot0=0)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=0,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # Should have rotation matrix for 0° (identity)
        assert "1 0 0 0 1 0 0 0 1" in line

    def test_rotation_composition_0_plus_90(self, tmp_path):
        """Placement rotation=0 + ldraw_rot0=90 = final rotation 90."""
        catalog = self._create_test_catalog(tmp_path, ldraw_rot0=90)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=0,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # Should have rotation matrix for 90° (0 0 1 0 1 0 -1 0 0)
        assert "0 0 1 0 1 0 -1 0 0" in line

    def test_rotation_composition_90_plus_90(self, tmp_path):
        """Placement rotation=90 + ldraw_rot0=90 = final rotation 180."""
        catalog = self._create_test_catalog(tmp_path, ldraw_rot0=90)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=90,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # Should have rotation matrix for 180° (-1 0 0 0 1 0 0 0 -1)
        assert "-1 0 0 0 1 0 0 0 -1" in line

    def test_rotation_composition_270_plus_90(self, tmp_path):
        """Placement rotation=270 + ldraw_rot0=90 = final rotation 360=0."""
        catalog = self._create_test_catalog(tmp_path, ldraw_rot0=90)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=270,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # Should have rotation matrix for 0° (identity)
        assert "1 0 0 0 1 0 0 0 1" in line

    def test_center_offset_rotation_0(self, tmp_path):
        """Center offset for 2×4 brick at rotation 0° should be (1.0, 2.0)."""
        catalog = self._create_test_catalog(tmp_path, size=[2, 4], ldraw_rot0=0)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=0,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # LDraw X = (0 + 1.0) * 20 = 20
        # LDraw Z = (0 + 2.0) * 20 = 40
        # LDraw Y = -(0 + 3) * 8 = -24
        # Accept both integer and float formatting
        assert ("15 20 -24 40" in line or "15 20.0 -24 40.0" in line)

    def test_center_offset_rotation_90(self, tmp_path):
        """Center offset for 2×4 brick at rotation 90° should be (2.0, 1.0)."""
        catalog = self._create_test_catalog(tmp_path, size=[2, 4], ldraw_rot0=0)

        placement = Placement(
            part_id="test_brick",
            x=0, y=0, z=0,
            rotation=90,
            color_id=15
        )

        line = _placement_to_ldraw_line(placement, catalog)

        # LDraw X = (0 + 2.0) * 20 = 40
        # LDraw Z = (0 + 1.0) * 20 = 20
        # LDraw Y = -(0 + 3) * 8 = -24
        # Accept both integer and float formatting
        assert ("15 40 -24 20" in line or "15 40.0 -24 20.0" in line)

    def _create_test_catalog(self, tmp_path, size=None, ldraw_rot0=0):
        """Helper to create a test catalog."""
        if size is None:
            size = [2, 4]

        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text(f"""{{
            "units": {{"stud_pitch_mm": 8.0, "plate_height_mm": 3.2}},
            "colors": {{"palette": "lego_official_basic"}},
            "parts": [
                {{
                    "id": "test_brick",
                    "type": "brick",
                    "size_studs": {size},
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3001",
                    "ldraw_rot0_rotation_deg": {ldraw_rot0}
                }}
            ]
        }}""")

        return load_catalog(catalog_path)


class TestIntegrationCollisionFree:
    """Integration tests to verify no collisions in packed models."""

    def test_simple_cube_no_collisions(self, tmp_path):
        """Pack a simple cube and verify no collisions."""
        from rubric.pack.pack_general import pack_general

        # Create 4×4×3 cube occupancy (4 studs × 4 studs × 3 plates)
        occupancy = np.ones((4, 4, 3), dtype=bool)

        # Load catalog with rectangular parts
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_2x4",
                    "type": "brick",
                    "size_studs": [2, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3001",
                    "ldraw_rot0_rotation_deg": 90
                }
            ]
        }""")

        catalog = load_catalog(catalog_path)

        # Pack
        result = pack_general(occupancy, catalog, shell_thickness=1, allow_hollowing=False)

        # Verify no overlaps by reconstructing grid
        grid = PackerGrid((4, 4, 3))
        for p in result.placements:
            part = catalog.get_part(p.part_id)
            w, h = part.size_studs
            w_rot, h_rot = _rotate_dimensions(w, h, p.rotation)

            # Should be able to place (no collision)
            assert grid.can_place(p.x, p.y, p.z, w_rot, h_rot, part.height_plates), \
                f"Collision detected at placement {p}"

            grid.place(p.x, p.y, p.z, w_rot, h_rot, part.height_plates)

        # All placements should be collision-free
        assert len(result.placements) > 0

    def test_mixed_rotations_no_collisions(self, tmp_path):
        """Pack with mixed rotations and verify no collisions."""
        from rubric.pack.pack_general import pack_general

        # Create 8×8×3 occupancy
        occupancy = np.ones((8, 8, 3), dtype=bool)

        # Load catalog with multiple part sizes
        catalog_path = tmp_path / "test_catalog.json"
        catalog_path.write_text("""{
            "units": {"stud_pitch_mm": 8.0, "plate_height_mm": 3.2},
            "colors": {"palette": "lego_official_basic"},
            "parts": [
                {
                    "id": "brick_1x4",
                    "type": "brick",
                    "size_studs": [1, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 1.0,
                    "ldraw_id": "3010",
                    "ldraw_rot0_rotation_deg": 90
                },
                {
                    "id": "brick_2x4",
                    "type": "brick",
                    "size_studs": [2, 4],
                    "height_plates": 3,
                    "rotations": [0, 90],
                    "cost": 2.0,
                    "ldraw_id": "3001",
                    "ldraw_rot0_rotation_deg": 90
                }
            ]
        }""")

        catalog = load_catalog(catalog_path)

        # Pack
        result = pack_general(occupancy, catalog, shell_thickness=1, allow_hollowing=False)

        # Verify no overlaps
        grid = PackerGrid((8, 8, 3))
        for p in result.placements:
            part = catalog.get_part(p.part_id)
            w, h = part.size_studs
            w_rot, h_rot = _rotate_dimensions(w, h, p.rotation)

            assert grid.can_place(p.x, p.y, p.z, w_rot, h_rot, part.height_plates), \
                f"Collision at {p.part_id} ({w}×{h} rot={p.rotation}°) at ({p.x},{p.y},{p.z})"

            grid.place(p.x, p.y, p.z, w_rot, h_rot, part.height_plates)


class TestRealWorldCatalogs:
    """Test that real catalog files load correctly."""

    def test_basic_standard_catalog_loads(self):
        """basic_standard.json should load without errors."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_standard.json"
        if not catalog_path.exists():
            pytest.skip("basic_standard.json not found")

        catalog = load_catalog(catalog_path)

        # Verify rectangular parts have ldraw_rot0_rotation_deg
        for part in catalog.parts:
            if not part.is_square:
                assert hasattr(part, 'ldraw_rot0_rotation_deg'), \
                    f"Rectangular part {part.id} missing ldraw_rot0_rotation_deg"
                assert part.ldraw_rot0_rotation_deg in (0, 90, 180, 270), \
                    f"Invalid ldraw_rot0_rotation_deg for {part.id}"

    def test_basic_1x1_catalog_loads(self):
        """basic_1x1.json should load without errors."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_1x1.json"
        if not catalog_path.exists():
            pytest.skip("basic_1x1.json not found")

        catalog = load_catalog(catalog_path)

        # All parts should be square (1×1)
        for part in catalog.parts:
            assert part.is_square


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

