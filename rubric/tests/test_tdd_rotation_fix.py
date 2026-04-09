"""Integration test to verify TDD rotation fix works end-to-end.

This test verifies that the complete fix for rotational artifacts/overlaps
works correctly from catalog loading through packing to LDraw export.
"""

import numpy as np
import pytest
from pathlib import Path

from rubric.catalog.catalog import load_catalog
from rubric.pack.pack_general import pack_general, PackerGrid, _rotate_dimensions


class TestTDDRotationFixIntegration:
    """End-to-end integration tests for the TDD rotation fix."""

    def test_catalog_with_rectangular_parts_loads(self):
        """Verify updated catalogs load without errors."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_standard.json"

        if not catalog_path.exists():
            pytest.skip("basic_standard.json not found")

        # Should load without validation errors
        catalog = load_catalog(catalog_path)

        # Verify all rectangular parts have ldraw_rot0_rotation_deg
        rectangular_parts = [p for p in catalog.parts if not p.is_square]
        assert len(rectangular_parts) > 0, "Catalog should have rectangular parts"

        for part in rectangular_parts:
            assert hasattr(part, 'ldraw_rot0_rotation_deg')
            assert part.ldraw_rot0_rotation_deg in (0, 90, 180, 270)
            print(f"✓ {part.id} ({part.size_studs[0]}×{part.size_studs[1]}): ldraw_rot0={part.ldraw_rot0_rotation_deg}°")

    def test_packing_with_rectangular_parts_no_collisions(self):
        """Pack a model with rectangular parts and verify no collisions."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_standard.json"

        if not catalog_path.exists():
            pytest.skip("basic_standard.json not found")

        catalog = load_catalog(catalog_path)

        # Create a simple 8×8×3 cube occupancy
        occupancy = np.ones((8, 8, 3), dtype=bool)

        # Pack with rectangular parts
        result = pack_general(
            occupancy,
            catalog,
            shell_thickness=1,
            allow_hollowing=False
        )

        print(f"\nPacked {result.n_total} parts:")
        for part_id, count in result.part_counts.items():
            part = catalog.get_part(part_id)
            print(f"  {part_id} ({part.size_studs[0]}×{part.size_studs[1]}×{part.height_plates}): {count}×")

        # Verify no collisions by reconstructing the grid
        grid = PackerGrid((8, 8, 3))
        collision_count = 0

        for i, placement in enumerate(result.placements):
            part = catalog.get_part(placement.part_id)
            w, h = part.size_studs
            w_rot, h_rot = _rotate_dimensions(w, h, placement.rotation)

            if not grid.can_place(placement.x, placement.y, placement.z, w_rot, h_rot, part.height_plates):
                collision_count += 1
                print(f"✗ Collision #{collision_count} at placement {i}: {placement.part_id} "
                      f"({w}×{h} rot={placement.rotation}°) at ({placement.x},{placement.y},{placement.z})")
            else:
                grid.place(placement.x, placement.y, placement.z, w_rot, h_rot, part.height_plates)

        # Assert no collisions
        assert collision_count == 0, f"Found {collision_count} collisions in packed model"
        print(f"\n✓ All {result.n_total} parts placed without collisions")

    def test_ldraw_export_with_rotation_composition(self):
        """Verify LDraw export correctly composes rotations."""
        from rubric.export.ldraw import _placement_to_ldraw_line
        from rubric.pack.pack_general import Placement

        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_standard.json"

        if not catalog_path.exists():
            pytest.skip("basic_standard.json not found")

        catalog = load_catalog(catalog_path)

        # Find a rectangular part with ldraw_rot0_rotation_deg != 0
        rect_part = None
        for part in catalog.parts:
            if not part.is_square and part.ldraw_rot0_rotation_deg != 0:
                rect_part = part
                break

        if rect_part is None:
            pytest.skip("No rectangular parts with ldraw_rot0 != 0 found")

        print(f"\nTesting {rect_part.id} ({rect_part.size_studs[0]}×{rect_part.size_studs[1]})")
        print(f"  ldraw_rot0_rotation_deg: {rect_part.ldraw_rot0_rotation_deg}°")

        # Test rotation composition
        test_cases = [
            (0, rect_part.ldraw_rot0_rotation_deg, "identity + correction"),
            (90, (90 + rect_part.ldraw_rot0_rotation_deg) % 360, "90° + correction"),
            (180, (180 + rect_part.ldraw_rot0_rotation_deg) % 360, "180° + correction"),
            (270, (270 + rect_part.ldraw_rot0_rotation_deg) % 360, "270° + correction"),
        ]

        for placement_rot, expected_final_rot, desc in test_cases:
            placement = Placement(
                part_id=rect_part.id,
                x=0, y=0, z=0,
                rotation=placement_rot,
                color_id=15
            )

            line = _placement_to_ldraw_line(placement, catalog)

            # Extract rotation matrix from line
            parts = line.split()
            matrix = [int(parts[i]) for i in range(5, 14)]  # indices 5-13 are the rotation matrix

            # Check if matrix matches expected rotation
            from rubric.export.ldraw import _get_rotation_matrix
            expected_matrix = _get_rotation_matrix(expected_final_rot)

            assert tuple(matrix) == expected_matrix, \
                f"Rotation mismatch for {desc}: placement={placement_rot}°, expected final={expected_final_rot}°"

            print(f"  ✓ {desc}: placement {placement_rot}° → final {expected_final_rot}°")

    def test_full_pipeline_cube_model(self):
        """Run full pipeline on a simple cube model to verify end-to-end."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_standard.json"

        if not catalog_path.exists():
            pytest.skip("basic_standard.json not found")

        catalog = load_catalog(catalog_path)

        # Create a 6×6×6 cube (6 studs × 6 studs × 6 plates = 2 bricks tall)
        occupancy = np.ones((6, 6, 6), dtype=bool)

        print("\n=== Full Pipeline Test: 6×6×6 Cube ===")

        # Step 1: Pack
        result = pack_general(
            occupancy,
            catalog,
            shell_thickness=1,
            allow_hollowing=False
        )

        print(f"\nStep 1: Packing")
        print(f"  Total parts: {result.n_total}")
        print(f"  Coverage: {result.coverage_pct:.1f}%")
        print(f"  Part breakdown:")
        for part_id, count in sorted(result.part_counts.items(), key=lambda x: -x[1]):
            part = catalog.get_part(part_id)
            print(f"    {part_id} ({part.size_studs[0]}×{part.size_studs[1]}): {count}×")

        # Step 2: Verify no collisions
        grid = PackerGrid((6, 6, 6))
        collision_count = 0

        for placement in result.placements:
            part = catalog.get_part(placement.part_id)
            w, h = part.size_studs
            w_rot, h_rot = _rotate_dimensions(w, h, placement.rotation)

            if not grid.can_place(placement.x, placement.y, placement.z, w_rot, h_rot, part.height_plates):
                collision_count += 1
            else:
                grid.place(placement.x, placement.y, placement.z, w_rot, h_rot, part.height_plates)

        print(f"\nStep 2: Collision Detection")
        print(f"  Collisions: {collision_count}")
        assert collision_count == 0, f"Found {collision_count} collisions"

        # Step 3: Export to LDraw (generate lines, don't write file)
        from rubric.export.ldraw import _placement_to_ldraw_line

        ldraw_lines = []
        for placement in result.placements:
            line = _placement_to_ldraw_line(placement, catalog)
            ldraw_lines.append(line)

        print(f"\nStep 3: LDraw Export")
        print(f"  Generated {len(ldraw_lines)} LDraw lines")
        print(f"  Sample line: {ldraw_lines[0][:80]}...")

        # Verify all lines are valid format
        for i, line in enumerate(ldraw_lines):
            parts = line.split()
            assert len(parts) == 15, f"Line {i} has {len(parts)} parts, expected 15"
            assert parts[0] == "1", f"Line {i} doesn't start with '1'"
            assert parts[14].endswith(".dat"), f"Line {i} doesn't end with .dat"

        print(f"  ✓ All {len(ldraw_lines)} lines valid")

        print(f"\n✓ Full pipeline completed successfully")
        print(f"✓ TDD fix verified: no collisions, correct rotations, valid LDraw export")


class TestBackwardCompatibility:
    """Test that existing code still works with the changes."""

    def test_1x1_catalog_unchanged(self):
        """Verify 1×1 catalog (square parts only) still works."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_1x1.json"

        if not catalog_path.exists():
            pytest.skip("basic_1x1.json not found")

        # Should load without errors
        catalog = load_catalog(catalog_path)

        # All parts should be square
        for part in catalog.parts:
            assert part.is_square
            # Square parts should have ldraw_rot0_rotation_deg = 0
            assert part.ldraw_rot0_rotation_deg == 0

        print(f"✓ 1×1 catalog loads correctly with {len(catalog.parts)} square parts")

    def test_packing_1x1_still_works(self):
        """Verify packing with 1×1 parts still produces correct results."""
        catalog_path = Path(__file__).parent.parent.parent / "catalogs" / "basic_1x1.json"

        if not catalog_path.exists():
            pytest.skip("basic_1x1.json not found")

        catalog = load_catalog(catalog_path)

        # Create a small 3×3×3 cube
        occupancy = np.ones((3, 3, 3), dtype=bool)

        result = pack_general(occupancy, catalog, shell_thickness=1, allow_hollowing=False)

        # Should pack successfully
        assert result.n_total > 0
        assert result.coverage_pct > 0

        # Verify no collisions
        grid = PackerGrid((3, 3, 3))
        for placement in result.placements:
            part = catalog.get_part(placement.part_id)
            assert grid.can_place(placement.x, placement.y, placement.z, 1, 1, part.height_plates)
            grid.place(placement.x, placement.y, placement.z, 1, 1, part.height_plates)

        print(f"✓ 1×1 packing works: {result.n_total} parts, {result.coverage_pct:.1f}% coverage")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

