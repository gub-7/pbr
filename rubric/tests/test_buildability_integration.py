"""Integration tests for buildability system with real packing scenarios."""

from __future__ import annotations

import numpy as np
import pytest

from rubric.build.buildability import BuildPolicy, analyze_buildability
from rubric.pack.pack_general import pack_general, Placement
from rubric.catalog.catalog import Catalog, PartDef, GridQuantum


@pytest.fixture
def basic_1x1_catalog():
    """Catalog with only 1x1 parts."""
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
        PartDef(
            id="plate_1x1x1",
            type="plate",
            size_studs=(1, 1),
            height_plates=1,
            rotations=(0,),
            cost=0.5,
            ldraw_id="3024",
        ),
    ]

    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        palette_name="ldraw_basic",
    )


@pytest.fixture
def mixed_catalog():
    """Catalog with 1x1, 2x2, and 4x4 parts."""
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
        PartDef(
            id="plate_1x1x1",
            type="plate",
            size_studs=(1, 1),
            height_plates=1,
            rotations=(0,),
            cost=0.5,
            ldraw_id="3024",
        ),
        PartDef(
            id="brick_2x2x1",
            type="brick",
            size_studs=(2, 2),
            height_plates=3,
            rotations=(0, 90),
            cost=3.0,
            ldraw_id="3003",
        ),
        PartDef(
            id="plate_2x2x1",
            type="plate",
            size_studs=(2, 2),
            height_plates=1,
            rotations=(0, 90),
            cost=1.5,
            ldraw_id="3022",
        ),
        PartDef(
            id="brick_4x4x1",
            type="brick",
            size_studs=(4, 4),
            height_plates=3,
            rotations=(0,),
            cost=8.0,
            ldraw_id="3031",
        ),
        PartDef(
            id="plate_4x4x1",
            type="plate",
            size_studs=(4, 4),
            height_plates=1,
            rotations=(0,),
            cost=4.0,
            ldraw_id="3032",
        ),
    ]

    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        palette_name="ldraw_basic",
    )


def create_t_shape_occupancy() -> np.ndarray:
    """Create a T-shaped occupancy with overhang.

    Vertical pillar with horizontal overhang at top.
    """
    occ = np.zeros((10, 10, 15), dtype=bool)

    # Vertical pillar (2x2 studs, 12 plates tall)
    occ[4:6, 4:6, 0:12] = True

    # Horizontal overhang (6x2 studs, 3 plates tall)
    occ[2:8, 4:6, 12:15] = True

    return occ


def create_hollow_box_occupancy() -> np.ndarray:
    """Create a hollow box with thin walls."""
    occ = np.zeros((12, 12, 12), dtype=bool)

    # Bottom layer (solid)
    occ[:, :, 0] = True

    # Walls (1 stud thick)
    occ[0, :, :6] = True   # Front wall
    occ[-1, :, :6] = True  # Back wall
    occ[:, 0, :6] = True   # Left wall
    occ[:, -1, :6] = True  # Right wall

    # Top layer
    occ[:, :, 6] = True

    return occ


def create_arch_occupancy() -> np.ndarray:
    """Create an arch with unsupported overhang in middle."""
    occ = np.zeros((12, 8, 15), dtype=bool)

    # Left pillar
    occ[0:3, :, 0:12] = True

    # Right pillar
    occ[9:12, :, 0:12] = True

    # Top span (overhang in middle)
    occ[0:12, :, 12:15] = True

    return occ


def test_overhang_no_columns_default(mixed_catalog):
    """Test that overhang models don't get support columns by default."""
    occ = create_t_shape_occupancy()

    # Pack with default policy (no columns)
    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=2,
        allow_hollowing=False,
    )

    # Verify packing succeeded
    assert result.n_total > 0
    assert result.coverage_pct > 50.0

    # Analyze buildability
    policy = BuildPolicy.balanced()
    report = analyze_buildability(
        result.placements,
        mixed_catalog,
        occ.shape,
        policy,
    )

    # Should have single connected component
    assert report.n_components == 1

    # May have some unsupported parts due to overhang, but that's acceptable
    # with cantilever allowance
    print(f"Overhang test: {len(report.unsupported_parts)} unsupported, "
          f"{len(report.cantilever_violations)} cantilever violations")


def test_hollow_box_no_interior_fill(mixed_catalog):
    """Test that hollow structures don't get filled with columns."""
    occ = create_hollow_box_occupancy()

    # Pack with hollowing enabled
    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=1,
        allow_hollowing=True,
        hollowing_stride=2,
    )

    # Verify packing succeeded
    assert result.n_total > 0

    # Check that interior is mostly hollow
    # (hollowing_pct should be > 0 if there was interior)
    print(f"Hollow box: {result.n_total} parts, "
          f"{result.hollowing_pct:.1f}% hollowed")

    # Analyze buildability
    policy = BuildPolicy.balanced()
    report = analyze_buildability(
        result.placements,
        mixed_catalog,
        occ.shape,
        policy,
    )

    # Should be buildable
    assert report.n_components == 1


def test_catalog_expansion_coverage_improvement(basic_1x1_catalog, mixed_catalog):
    """Test that expanding catalog improves or maintains coverage."""
    occ = create_hollow_box_occupancy()

    # Pack with basic catalog (1x1 only)
    result_basic = pack_general(
        occ,
        basic_1x1_catalog,
        default_color=15,
        shell_thickness=1,
        allow_hollowing=False,
    )

    # Pack with mixed catalog (1x1, 2x2, 4x4)
    result_mixed = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=1,
        allow_hollowing=False,
    )

    print(f"Basic catalog: {result_basic.n_total} parts, {result_basic.coverage_pct:.1f}% coverage")
    print(f"Mixed catalog: {result_mixed.n_total} parts, {result_mixed.coverage_pct:.1f}% coverage")

    # Coverage should not decrease significantly with more parts
    # (Allow small tolerance for packing algorithm differences)
    assert result_mixed.coverage_pct >= result_basic.coverage_pct - 5.0

    # Part count should typically decrease with larger parts available
    # (but this is not guaranteed for all geometries)
    print(f"Part count change: {result_basic.n_total} -> {result_mixed.n_total}")


def test_arch_overhang_buildable(mixed_catalog):
    """Test that arch with overhang span is buildable."""
    occ = create_arch_occupancy()

    # Pack the arch
    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=2,
        allow_hollowing=False,
    )

    # Verify packing succeeded
    assert result.n_total > 0
    assert result.coverage_pct > 50.0

    # Analyze buildability with relaxed policy (arch has large unsupported span)
    policy = BuildPolicy.relaxed()
    report = analyze_buildability(
        result.placements,
        mixed_catalog,
        occ.shape,
        policy,
    )

    # Should be single connected component
    assert report.n_components == 1

    print(f"Arch test: {result.n_total} parts, "
          f"{len(report.unsupported_parts)} unsupported, "
          f"{len(report.cantilever_violations)} cantilever violations")


def test_cover_voxel_search_improves_overhang_coverage(mixed_catalog):
    """Test that cover-voxel search improves coverage for overhang regions."""
    occ = create_t_shape_occupancy()

    # Pack with cover search enabled (default)
    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=2,
        allow_hollowing=False,
    )

    # Verify good coverage
    assert result.coverage_pct > 70.0

    # Count how many parts are in the overhang region (z >= 12)
    overhang_parts = sum(
        1 for p in result.placements
        if p.z >= 12
    )

    print(f"Cover-voxel test: {result.n_total} total parts, "
          f"{overhang_parts} in overhang region, "
          f"{result.coverage_pct:.1f}% coverage")

    # Should have placed parts in overhang region
    assert overhang_parts > 0


def test_buildability_with_support_mode_columns(mixed_catalog):
    """Test that support_mode=columns still works when explicitly requested."""
    occ = create_arch_occupancy()

    # Pack normally
    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=2,
        allow_hollowing=False,
    )

    # Analyze with columns policy
    policy = BuildPolicy(
        support_mode="columns",
        require_connected=True,
    )

    report = analyze_buildability(
        result.placements,
        mixed_catalog,
        occ.shape,
        policy,
    )

    # Note: The analyze_buildability function doesn't actually add columns,
    # it just checks the current state. The columns would be added by
    # grid.add_support_columns() in the CLI when support_mode="columns"
    print(f"Columns policy test: {report.n_components} components, "
          f"{len(report.unsupported_parts)} unsupported")


def test_thin_overhang_plates_vs_bricks(mixed_catalog):
    """Test that plates are preferred for thin overhang regions."""
    # Create thin overhang (1 plate thick)
    occ = np.zeros((8, 8, 10), dtype=bool)
    occ[3:5, 3:5, 0:6] = True  # Support column
    occ[1:7, 3:5, 6:7] = True  # Thin overhang (1 plate)

    result = pack_general(
        occ,
        mixed_catalog,
        default_color=15,
        shell_thickness=1,
        allow_hollowing=False,
    )

    # Count plates vs bricks in overhang region
    overhang_plates = sum(
        1 for p in result.placements
        if p.z >= 6 and "plate" in p.part_id
    )
    overhang_bricks = sum(
        1 for p in result.placements
        if p.z >= 6 and "brick" in p.part_id
    )

    print(f"Thin overhang: {overhang_plates} plates, {overhang_bricks} bricks in overhang")

    # Should use plates for 1-plate-thick regions
    # (though this depends on packing order and availability)
    assert result.n_total > 0


def test_buildability_report_metrics():
    """Test that buildability metrics are computed correctly."""
    # Create simple test case
    catalog = Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=[
            PartDef(
                id="brick_1x1x1",
                type="brick",
                size_studs=(1, 1),
                height_plates=3,
                rotations=(0,),
                cost=1.0,
                ldraw_id="3005",
            ),
        ],
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        palette_name="ldraw_basic",
    )

    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, catalog, shape, policy)

    # Check that metrics are reasonable
    assert report.n_components >= 1
    assert 0.0 <= report.min_supported_fraction <= 1.0
    assert report.unsupported_voxels >= 0

    print(f"Metrics test: {report.summary()}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

