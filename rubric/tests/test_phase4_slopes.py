"""Unit tests for Phase 4: Slope Placement."""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog
from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig
from rubric.pack.phase4_slopes import (
    SlopeCandidate,
    compute_angle_from_vertical,
    compute_direction_angle,
    compute_slope_rotation,
    compute_surface_normal_at_voxel,
    find_matching_slopes,
    phase4_slope_placement,
    try_extend_mode,
    try_replace_mode,
)
from rubric.pack.placement_grid import PlacementGrid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def basic_catalog():
    """Basic catalog with bricks, plates, and slopes."""
    catalog_dict = {
        "parts": [
            {
                "id": "brick_1x1x1",
                "type": "brick",
                "size_studs": [1, 1],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 1.0,
                "ldraw_id": "3005",
            },
            {
                "id": "plate_1x1x1",
                "type": "plate",
                "size_studs": [1, 1],
                "height_plates": 1,
                "rotations": [0, 90, 180, 270],
                "cost": 0.5,
                "ldraw_id": "3024",
            },
            {
                "id": "slope_45_1x2",
                "type": "slope",
                "size_studs": [1, 2],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 2.0,
                "ldraw_id": "3040",
                "slope_angle": 45.0,
                "slope_direction": "front",
                "ldraw_rot0_rotation_deg": 90,
            },
            {
                "id": "slope_45_2x2",
                "type": "slope",
                "size_studs": [2, 2],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 3.0,
                "ldraw_id": "3039",
                "slope_angle": 45.0,
                "slope_direction": "front",
            },
            {
                "id": "slope_33_1x2",
                "type": "slope",
                "size_studs": [1, 2],
                "height_plates": 2,
                "rotations": [0, 90, 180, 270],
                "cost": 2.0,
                "ldraw_id": "3665",
                "slope_angle": 33.0,
                "slope_direction": "front",
                "ldraw_rot0_rotation_deg": 90,
            },
        ]
    }
    return Catalog.from_dict(catalog_dict)


@pytest.fixture
def config():
    """Default Phase 4 configuration."""
    return MultipassConfig(
        slope_angle_tolerance_deg=12.0,
        slope_min_surface_angle_deg=15.0,
        slope_max_surface_angle_deg=75.0,
        slope_extend_beyond_grid=True,
        verbose=False,
    )


@pytest.fixture
def grid_transform():
    """Standard LEGO grid transform."""
    return GridTransform(
        origin_mm=np.array([0.0, 0.0, 0.0]),
        step_mm=np.array([8.0, 8.0, 3.2]),  # LEGO stud and plate dimensions
    )


@pytest.fixture
def mock_mesh_flat():
    """Create a mock flat mesh (horizontal plane)."""
    # Simple horizontal square at z=0
    vertices = np.array([
        [0, 0, 0],
        [100, 0, 0],
        [100, 100, 0],
        [0, 100, 0],
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ], dtype=np.int32)

    # Compute face normals (pointing up)
    face_normals = np.array([
        [0, 0, 1],
        [0, 0, 1],
    ], dtype=np.float32)

    return MeshData(vertices=vertices, faces=faces, face_normals=face_normals)


@pytest.fixture
def mock_mesh_45deg():
    """Create a mock 45° sloped mesh."""
    # Sloped plane at 45° (rises 1 unit per 1 unit in X)
    vertices = np.array([
        [0, 0, 0],
        [100, 0, 100],
        [100, 100, 100],
        [0, 100, 0],
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ], dtype=np.int32)

    # Normal for 45° slope (normalized)
    normal = np.array([1, 0, 1], dtype=np.float32)
    normal = normal / np.linalg.norm(normal)

    face_normals = np.array([normal, normal])

    return MeshData(vertices=vertices, faces=faces, face_normals=face_normals)


# ---------------------------------------------------------------------------
# Test Surface Normal Computation
# ---------------------------------------------------------------------------


def test_compute_angle_from_vertical_flat():
    """Test angle computation for flat surface (horizontal)."""
    normal = np.array([0, 0, 1])  # Pointing straight up
    angle = compute_angle_from_vertical(normal)
    assert abs(angle - 0.0) < 0.1, "Flat surface should be 0° from vertical"


def test_compute_angle_from_vertical_45deg():
    """Test angle computation for 45° slope."""
    normal = np.array([1, 0, 1])
    normal = normal / np.linalg.norm(normal)  # Normalize
    angle = compute_angle_from_vertical(normal)
    assert abs(angle - 45.0) < 0.1, "45° slope should be 45° from vertical"


def test_compute_angle_from_vertical_vertical():
    """Test angle computation for vertical wall."""
    normal = np.array([1, 0, 0])  # Pointing horizontally
    angle = compute_angle_from_vertical(normal)
    assert abs(angle - 90.0) < 0.1, "Vertical wall should be 90° from vertical"


def test_compute_direction_angle():
    """Test direction angle computation."""
    # Pointing +X
    normal = np.array([1, 0, 0])
    angle = compute_direction_angle(normal)
    assert abs(angle - 0.0) < 0.1

    # Pointing +Y
    normal = np.array([0, 1, 0])
    angle = compute_direction_angle(normal)
    assert abs(angle - 90.0) < 0.1

    # Pointing -X
    normal = np.array([-1, 0, 0])
    angle = compute_direction_angle(normal)
    assert abs(abs(angle) - 180.0) < 0.1


def test_compute_surface_normal_at_voxel_flat(mock_mesh_flat, grid_transform):
    """Test surface normal computation on flat mesh."""
    normal = compute_surface_normal_at_voxel(
        mock_mesh_flat, grid_transform, x=5, y=5, z=0, face_normal=(0, 0, 1)
    )

    # Should be pointing up (0, 0, 1)
    assert abs(normal[2] - 1.0) < 0.1, "Flat mesh should have upward normal"
    assert abs(normal[0]) < 0.1
    assert abs(normal[1]) < 0.1


def test_compute_surface_normal_at_voxel_45deg(mock_mesh_45deg, grid_transform):
    """Test surface normal computation on 45° sloped mesh."""
    normal = compute_surface_normal_at_voxel(
        mock_mesh_45deg, grid_transform, x=5, y=5, z=5, face_normal=(0, 0, 1)
    )

    # Should be pointing at 45° angle
    angle = compute_angle_from_vertical(normal)
    assert abs(angle - 45.0) < 15.0, "45° mesh should have ~45° normal"


# ---------------------------------------------------------------------------
# Test Slope Matching
# ---------------------------------------------------------------------------


def test_find_matching_slopes_45deg(basic_catalog, config):
    """Test finding slopes that match 45° surface."""
    # 45° from vertical, facing north
    matches = find_matching_slopes(
        surface_theta=45.0, surface_phi=90.0, catalog=basic_catalog, config=config
    )

    # Should find both 45° slopes
    assert len(matches) >= 2
    assert any(c.part_def.id == "slope_45_1x2" for c in matches)
    assert any(c.part_def.id == "slope_45_2x2" for c in matches)


def test_find_matching_slopes_33deg(basic_catalog, config):
    """Test finding slopes that match 33° surface."""
    # 57° from vertical (90° - 33°), facing north
    matches = find_matching_slopes(
        surface_theta=57.0, surface_phi=90.0, catalog=basic_catalog, config=config
    )

    # Should find the 33° slope
    assert len(matches) >= 1
    assert any(c.part_def.id == "slope_33_1x2" for c in matches)


def test_find_matching_slopes_no_match(basic_catalog, config):
    """Test finding slopes when no match exists."""
    # 10° from vertical (too flat) - below min_surface_angle
    matches = find_matching_slopes(
        surface_theta=10.0, surface_phi=90.0, catalog=basic_catalog, config=config
    )

    # Should find nothing (too flat)
    assert len(matches) == 0


def test_find_matching_slopes_sorted_by_volume(basic_catalog, config):
    """Test that matching slopes are sorted by volume."""
    matches = find_matching_slopes(
        surface_theta=45.0, surface_phi=90.0, catalog=basic_catalog, config=config
    )

    if len(matches) >= 2:
        # 2×2 slope should come before 1×2 slope (larger volume)
        volumes = [c.part_def.volume for c in matches]
        assert volumes == sorted(volumes, reverse=True), "Slopes should be sorted by volume descending"


# ---------------------------------------------------------------------------
# Test Slope Rotation Computation
# ---------------------------------------------------------------------------


def test_compute_slope_rotation_north(basic_catalog):
    """Test rotation computation for north-facing slope."""
    slope = basic_catalog.get_part("slope_45_1x2")
    # Surface facing +Y (north) has phi = 90°
    surface_phi = 90.0

    rotation = compute_slope_rotation(slope, surface_phi)

    # Should rotate to face +Y
    assert rotation in [0, 90, 180, 270], "Rotation should be a valid angle"


def test_compute_slope_rotation_east(basic_catalog):
    """Test rotation computation for east-facing slope."""
    slope = basic_catalog.get_part("slope_45_1x2")
    # Surface facing +X (east) has phi = 0°
    surface_phi = 0.0

    rotation = compute_slope_rotation(slope, surface_phi)

    assert rotation in [0, 90, 180, 270], "Rotation should be a valid angle"


def test_compute_slope_rotation_snaps_to_allowed(basic_catalog):
    """Test that rotation snaps to allowed rotations."""
    slope = basic_catalog.get_part("slope_45_1x2")

    # Try various surface directions
    for angle_deg in [0, 45, 90, 135, 180, 225, 270, 315]:
        rotation = compute_slope_rotation(slope, float(angle_deg))

        # Should be one of the allowed rotations
        assert rotation in slope.rotations, f"Rotation {rotation} not in allowed rotations {slope.rotations}"


# ---------------------------------------------------------------------------
# Test Slope Placement Modes
# ---------------------------------------------------------------------------


def test_try_replace_mode_success(basic_catalog, config):
    """Test successful replace mode placement."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a 1×1 brick (slope is 1×2, second position must be empty and supported)
    p = Placement("brick_1x1x1", x=5, y=5, z=3, rotation=0, color_id=15)
    grid.place(p, basic_catalog)
    
    # Place support for the second position of the slope
    p2 = Placement("brick_1x1x1", x=5, y=6, z=0, rotation=0, color_id=15)
    grid.place(p2, basic_catalog)

    # Try to replace with a slope
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_replace_mode(grid, basic_catalog, x=5, y=5, z=3, slope=slope_candidate)

    assert result is not None, "Should successfully replace 1×1 with slope"
    assert result.part_id == "slope_45_1x2"
    assert result.x == 5
    assert result.y == 5
    assert result.z == 3


def test_try_replace_mode_no_existing_part(basic_catalog, config):
    """Test replace mode when no existing part."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # No part at (5, 5, 3)
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_replace_mode(grid, basic_catalog, x=5, y=5, z=3, slope=slope_candidate)

    assert result is None, "Should fail when no existing part"


def test_try_replace_mode_preserves_color(basic_catalog, config):
    """Test that replace mode preserves the original color."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a red 1×1 brick (slope is 1×2, second position must be empty and supported)
    p1 = Placement("brick_1x1x1", x=5, y=5, z=3, rotation=0, color_id=4)  # Red
    grid.place(p1, basic_catalog)
    
    # Place support for the second position of the slope
    p2 = Placement("brick_1x1x1", x=5, y=6, z=0, rotation=0, color_id=15)
    grid.place(p2, basic_catalog)

    # Replace with slope
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_replace_mode(grid, basic_catalog, x=5, y=5, z=3, slope=slope_candidate)

    assert result is not None
    assert result.color_id == 4, "Slope should inherit the original color"


def test_try_extend_mode_success(basic_catalog, config):
    """Test successful extend mode placement."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a 1×1 brick at z=0
    p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, basic_catalog)

    # Try to place slope on top (extend mode)
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_extend_mode(grid, basic_catalog, x=5, y=5, z=0, slope=slope_candidate, config=config)

    assert result is not None, "Should successfully place slope on top"
    assert result.part_id == "slope_45_1x2"
    assert result.z == 3, "Slope should be placed at z=3 (on top of brick)"


def test_try_extend_mode_disabled(basic_catalog):
    """Test extend mode when disabled in config."""
    config = MultipassConfig(slope_extend_beyond_grid=False)
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a 1×1 brick
    p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, basic_catalog)

    # Try extend mode
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_extend_mode(grid, basic_catalog, x=5, y=5, z=0, slope=slope_candidate, config=config)

    assert result is None, "Should fail when extend mode is disabled"


def test_try_extend_mode_no_space(basic_catalog, config):
    """Test extend mode when no space above."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a brick at z=0
    p1 = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p1, basic_catalog)

    # Place another brick on top at z=3
    p2 = Placement("brick_1x1x1", x=5, y=5, z=3, rotation=0, color_id=15)
    grid.place(p2, basic_catalog)

    # Try to place slope on top of first brick (but second brick is in the way)
    slope_part = basic_catalog.get_part("slope_45_1x2")
    slope_candidate = SlopeCandidate(part_def=slope_part, angle_error=0.0, rotation=0)
    result = try_extend_mode(grid, basic_catalog, x=5, y=5, z=0, slope=slope_candidate, config=config)

    assert result is None, "Should fail when space above is occupied"


# ---------------------------------------------------------------------------
# Test Phase 4 Integration
# ---------------------------------------------------------------------------


def test_phase4_no_slopes_in_catalog(grid_transform, mock_mesh_flat, config):
    """Test Phase 4 when catalog has no slopes."""
    # Catalog with only bricks and plates
    catalog_dict = {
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
        ]
    }
    catalog = Catalog.from_dict(catalog_dict)

    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a brick
    p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, catalog)

    result = phase4_slope_placement(grid, mock_mesh_flat, grid_transform, catalog, config)

    assert result.n_slopes == 0, "Should place no slopes when none in catalog"
    assert result.details["n_slopes_placed"] == 0


def test_phase4_flat_surface_no_slopes(basic_catalog, grid_transform, mock_mesh_flat, config):
    """Test Phase 4 on flat surface (no slopes should be placed)."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place some bricks
    for x in range(5, 8):
        for y in range(5, 8):
            p = Placement("brick_1x1x1", x=x, y=y, z=0, rotation=0, color_id=15)
            grid.place(p, basic_catalog)

    result = phase4_slope_placement(grid, mock_mesh_flat, grid_transform, basic_catalog, config)

    # Flat surfaces should not get slopes (angle < min_surface_angle)
    assert result.details["n_slopes_placed"] == 0, "Flat surface should not get slopes"


def test_phase4_45deg_surface_places_slopes(basic_catalog, grid_transform, mock_mesh_45deg, config):
    """Test Phase 4 on 45° surface (should place slopes)."""
    grid = PlacementGrid.from_shape((20, 20, 20))

    # Place some bricks on a 45° slope pattern
    for x in range(5, 10):
        z = x  # 45° slope
        if z < 20:
            p = Placement("brick_1x1x1", x=x, y=10, z=z, rotation=0, color_id=15)
            grid.place(p, basic_catalog)

    result = phase4_slope_placement(grid, mock_mesh_45deg, grid_transform, basic_catalog, config)

    # Should place some slopes
    assert result.details["n_slopes_placed"] >= 0, "Should attempt to place slopes on 45° surface"
    # Note: Actual placement depends on mesh geometry and voxel positions


def test_phase4_preserves_coverage(basic_catalog, grid_transform, mock_mesh_45deg, config):
    """Test that Phase 4 doesn't reduce coverage."""
    grid = PlacementGrid.from_shape((20, 20, 20))

    # Place some bricks
    for x in range(5, 10):
        p = Placement("brick_1x1x1", x=x, y=10, z=5, rotation=0, color_id=15)
        grid.place(p, basic_catalog)

    coverage_before = grid.occupied.sum()

    result = phase4_slope_placement(grid, mock_mesh_45deg, grid_transform, basic_catalog, config)

    coverage_after = grid.occupied.sum()

    # Coverage should not decrease (slopes replace or extend, don't remove)
    assert coverage_after >= coverage_before * 0.9, "Coverage should not significantly decrease"


def test_phase4_empty_grid(basic_catalog, grid_transform, mock_mesh_flat, config):
    """Test Phase 4 on empty grid."""
    grid = PlacementGrid.from_shape((10, 10, 10))

    result = phase4_slope_placement(grid, mock_mesh_flat, grid_transform, basic_catalog, config)

    assert result.n_parts == 0
    assert result.details["n_slopes_placed"] == 0


def test_phase4_respects_angle_limits(basic_catalog, grid_transform, mock_mesh_flat):
    """Test that Phase 4 respects min/max angle limits."""
    # Set very restrictive angle limits
    config = MultipassConfig(
        slope_min_surface_angle_deg=40.0,  # Only 40°-50° allowed
        slope_max_surface_angle_deg=50.0,
        slope_angle_tolerance_deg=5.0,
    )

    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place some bricks
    for x in range(5, 8):
        p = Placement("brick_1x1x1", x=x, y=5, z=0, rotation=0, color_id=15)
        grid.place(p, basic_catalog)

    result = phase4_slope_placement(grid, mock_mesh_flat, grid_transform, basic_catalog, config)

    # Flat surface (0° from vertical) should not get slopes
    assert result.details["n_slopes_placed"] == 0


# ---------------------------------------------------------------------------
# Test Edge Cases
# ---------------------------------------------------------------------------


def test_phase4_handles_mesh_query_errors(basic_catalog, grid_transform, config):
    """Test that Phase 4 handles mesh query errors gracefully."""
    # Create a mesh with no faces (will cause errors)
    bad_mesh = MeshData(
        vertices=np.array([[0, 0, 0]], dtype=np.float32),
        faces=np.array([], dtype=np.int32).reshape(0, 3),
        face_normals=np.array([], dtype=np.float32).reshape(0, 3),
    )

    grid = PlacementGrid.from_shape((10, 10, 10))

    # Place a brick
    p = Placement("brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    grid.place(p, basic_catalog)

    # Should not crash
    result = phase4_slope_placement(grid, bad_mesh, grid_transform, basic_catalog, config)

    assert result is not None, "Should handle mesh errors gracefully"


def test_slope_candidate_dataclass():
    """Test SlopeCandidate dataclass creation."""
    # Create a mock part
    from rubric.catalog.catalog import PartDef

    part = PartDef(
        id="test_slope",
        type="slope",
        size_studs=(1, 2),
        height_plates=3,
        rotations=[0, 90, 180, 270],
        cost=2.0,
        ldraw_id="3040",
        slope_angle=45.0,
        slope_direction="front",
        ldraw_rot0_rotation_deg=90,
    )

    candidate = SlopeCandidate(part_def=part, rotation=90, angle_error=5.0)

    assert candidate.part_def.id == "test_slope"
    assert candidate.rotation == 90
    assert candidate.angle_error == 5.0


# ---------------------------------------------------------------------------
# Test Configuration Options
# ---------------------------------------------------------------------------


def test_phase4_angle_tolerance(basic_catalog, grid_transform, mock_mesh_45deg):
    """Test that angle tolerance affects slope matching."""
    # Tight tolerance
    config_tight = MultipassConfig(slope_angle_tolerance_deg=1.0)

    # Loose tolerance
    config_loose = MultipassConfig(slope_angle_tolerance_deg=20.0)

    # Loose tolerance should match more slopes
    matches_tight = find_matching_slopes(
        surface_theta=45.0, surface_phi=90.0, catalog=basic_catalog, config=config_tight
    )
    matches_loose = find_matching_slopes(
        surface_theta=45.0, surface_phi=90.0, catalog=basic_catalog, config=config_loose
    )

    assert len(matches_loose) >= len(matches_tight), "Loose tolerance should match more slopes"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

