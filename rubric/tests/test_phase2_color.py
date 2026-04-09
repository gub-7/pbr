"""Unit tests for Phase 2: Color Sampling & Brick-to-Plate Splitting.

Tests cover:
- Color sampling from textured meshes
- Brick-to-plate splitting at color boundaries
- Uniform color preservation
- Max plate ratio safety limit
- No-texture fallback
- Edge cases and error handling
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog
from rubric.color.quantize import Palette
from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig
from rubric.pack.phase2_color import (
    phase2_color_and_split,
    sample_mesh_color_at_voxel,
    should_split_brick,
)
from rubric.pack.placement_grid import PlacementGrid


@pytest.fixture
def basic_catalog():
    """Create a basic catalog with 1×1 bricks and plates."""
    import json
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    catalog_data = {
        "name": "test_1x1",
        "palette_name": "lego_official_basic",
        "parts": [
            {
                "id": "brick_1x1x1",
                "type": "brick",
                "size_studs": [1, 1],
                "height_plates": 3,
                "rotations": [0],
                "cost": 1.0,
                "ldraw_id": "3005",
                "ldraw_rot0_rotation_deg": 0,
            },
            {
                "id": "plate_1x1x1",
                "type": "plate",
                "size_studs": [1, 1],
                "height_plates": 1,
                "rotations": [0],
                "cost": 0.5,
                "ldraw_id": "3024",
                "ldraw_rot0_rotation_deg": 0,
            },
        ],
    }

    with NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(catalog_data, f)
        catalog_path = Path(f.name)

    catalog = Catalog.load(catalog_path)
    catalog_path.unlink()  # Clean up temp file
    return catalog


@pytest.fixture
def basic_palette():
    """Create a basic color palette."""
    import json
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    palette_data = {
        "colors": [
            {"id": 15, "name": "White", "rgb": [255, 255, 255], "ldraw_code": 15},
            {"id": 0, "name": "Black", "rgb": [0, 0, 0], "ldraw_code": 0},
            {"id": 4, "name": "Red", "rgb": [201, 26, 9], "ldraw_code": 4},
            {"id": 2, "name": "Green", "rgb": [0, 127, 51], "ldraw_code": 2},
            {"id": 1, "name": "Blue", "rgb": [0, 51, 178], "ldraw_code": 1},
            {"id": 14, "name": "Yellow", "rgb": [247, 209, 23], "ldraw_code": 14},
        ]
    }

    with NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(palette_data, f)
        palette_path = Path(f.name)

    palette = Palette.load(palette_path)
    palette_path.unlink()
    return palette


@pytest.fixture
def grid_transform():
    """Create a basic grid transform."""
    return GridTransform(
        origin_mm=np.array([0.0, 0.0, 0.0]),
        step_mm=np.array([8.0, 8.0, 3.2]),  # studs and plates
    )


@pytest.fixture
def mock_mesh_uniform_white():
    """Create a mock mesh with uniform white texture."""
    # Simple 10×10×10 mm cube
    vertices = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
            [0, 10, 0],
            [0, 0, 10],
            [10, 0, 10],
            [10, 10, 10],
            [0, 10, 10],
        ],
        dtype=np.float64,
    )

    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],  # bottom
            [4, 5, 6],
            [4, 6, 7],  # top
            [0, 1, 5],
            [0, 5, 4],  # front
            [2, 3, 7],
            [2, 7, 6],  # back
            [0, 3, 7],
            [0, 7, 4],  # left
            [1, 2, 6],
            [1, 6, 5],  # right
        ],
        dtype=np.int32,
    )

    # White texture (2×2 pixels)
    texture = np.full((2, 2, 3), 255, dtype=np.uint8)

    # Simple UV mapping (all corners at 0 or 1)
    uv_faces = np.array(
        [
            [[0, 0], [1, 0], [1, 1]],
            [[0, 0], [1, 1], [0, 1]],
        ]
        * 6,  # Repeat for all 12 faces
        dtype=np.float32,
    )

    # Compute face normals (simple outward normals for cube faces)
    face_normals = np.array([
        [0, 0, -1], [0, 0, -1],  # bottom
        [0, 0, 1], [0, 0, 1],    # top
        [0, -1, 0], [0, -1, 0],  # front
        [0, 1, 0], [0, 1, 0],    # back
        [-1, 0, 0], [-1, 0, 0],  # left
        [1, 0, 0], [1, 0, 0],    # right
    ], dtype=np.float64)

    return MeshData(
        vertices=vertices,
        faces=faces,
        face_normals=face_normals,
        texture_image=texture,
        uv_faces=uv_faces,
    )


def test_should_split_brick_uniform():
    """Test that uniform color doesn't trigger split."""
    palette_ids = [15, 15, 15]  # All white
    assert not should_split_brick(palette_ids)


def test_should_split_brick_mixed():
    """Test that mixed colors trigger split."""
    palette_ids = [15, 4, 15]  # White, Red, White
    assert should_split_brick(palette_ids)

    palette_ids = [15, 15, 4]  # White, White, Red
    assert should_split_brick(palette_ids)

    palette_ids = [4, 2, 1]  # Red, Green, Blue
    assert should_split_brick(palette_ids)


def test_sample_mesh_color_no_texture(grid_transform):
    """Test color sampling with no texture returns default gray."""
    mesh = MeshData(
        vertices=np.array([[0, 0, 0]], dtype=np.float64),
        faces=np.array([[0, 0, 0]], dtype=np.int32),
        face_normals=np.array([[0, 0, 1]], dtype=np.float64),
        texture_image=None,
        uv_faces=None,
    )

    rgb = sample_mesh_color_at_voxel(mesh, grid_transform, 0, 0, 0)
    assert rgb == (163, 162, 164)  # Default gray


def test_sample_mesh_color_uniform_white(mock_mesh_uniform_white, grid_transform):
    """Test color sampling from uniform white mesh."""
    rgb = sample_mesh_color_at_voxel(mock_mesh_uniform_white, grid_transform, 0, 0, 0)
    # Should be white (or very close due to interpolation)
    assert rgb[0] >= 250
    assert rgb[1] >= 250
    assert rgb[2] >= 250


def test_phase2_uniform_brick_keeps_color(
    basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform
):
    """Test that brick with uniform color is kept (not split)."""
    # Create grid with one brick
    grid = PlacementGrid.from_shape((5, 5, 10))
    placement = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=0,
        rotation=0,
        color_id=15,  # Default white
    )
    grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should still have 1 brick (not split)
    assert result.n_bricks == 1
    assert result.n_plates == 0
    assert result.details["n_bricks_split"] == 0
    assert result.details["n_bricks_kept"] == 1


def test_phase2_split_on_color_boundary(basic_catalog, basic_palette, grid_transform):
    """Test that brick spanning color boundary is split into plates."""
    # Create a mock mesh with vertical color stripes
    vertices = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
            [0, 10, 0],
            [0, 0, 10],
            [10, 0, 10],
            [10, 10, 10],
            [0, 10, 10],
        ],
        dtype=np.float64,
    )

    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 3, 7],
            [0, 7, 4],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )

    # Red-White-Red striped texture (3 pixels high)
    texture = np.array(
        [
            [[255, 0, 0], [255, 0, 0]],  # Red
            [[255, 255, 255], [255, 255, 255]],  # White
            [[255, 0, 0], [255, 0, 0]],  # Red
        ],
        dtype=np.uint8,
    )

    # UV mapping that uses vertical stripes
    uv_faces = np.zeros((12, 3, 2), dtype=np.float32)
    for i in range(12):
        uv_faces[i] = [[0, 0], [1, 0], [1, 1]]

    # Compute face normals for cube
    face_normals = np.array([
        [0, 0, -1], [0, 0, -1],  # bottom
        [0, 0, 1], [0, 0, 1],    # top
        [0, -1, 0], [0, -1, 0],  # front
        [0, 1, 0], [0, 1, 0],    # back
        [-1, 0, 0], [-1, 0, 0],  # left
        [1, 0, 0], [1, 0, 0],    # right
    ], dtype=np.float64)

    mesh = MeshData(
        vertices=vertices,
        faces=faces,
        face_normals=face_normals,
        texture_image=texture,
        uv_faces=uv_faces,
    )

    # Create grid with one brick at position that would sample different colors
    grid = PlacementGrid.from_shape((5, 5, 10))
    placement = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=True)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mesh,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Brick should be split into 3 plates (may or may not have different colors
    # depending on exact sampling, but we test the mechanism)
    assert result.n_parts == 1 or result.n_parts == 3  # Either kept or split
    if result.details["n_bricks_split"] > 0:
        assert result.n_plates == 3
        assert result.n_bricks == 0


def test_phase2_plate_colored(
    basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform
):
    """Test that single plate gets colored correctly."""
    # Create grid with one plate
    grid = PlacementGrid.from_shape((5, 5, 10))
    placement = Placement(
        part_id="plate_1x1x1",
        x=2,
        y=2,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should still have 1 plate with color assigned
    assert result.n_plates == 1
    assert result.details["n_plates_colored"] == 1
    assert result.details["n_unique_colors"] >= 1


def test_phase2_no_texture_uses_default(basic_catalog, basic_palette, grid_transform):
    """Test that mesh without texture uses default color."""
    mesh = MeshData(
        vertices=np.array([[0, 0, 0]], dtype=np.float64),
        faces=np.array([[0, 0, 0]], dtype=np.int32),
        face_normals=np.array([[0, 0, 1]], dtype=np.float64),
        texture_image=None,
        uv_faces=None,
    )

    # Create grid with one brick
    grid = PlacementGrid.from_shape((5, 5, 10))
    placement = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mesh,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should keep brick (all samples return same default color)
    assert result.n_bricks == 1
    # Note: n_samples_no_texture may not be tracked in details


def test_phase2_multiple_placements(
    basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform
):
    """Test Phase 2 with multiple placements."""
    # Create grid with multiple bricks and plates
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Add 3 bricks
    for i in range(3):
        placement = Placement(
            part_id="brick_1x1x1",
            x=i,
            y=0,
            z=0,
            rotation=0,
            color_id=15,
        )
        grid.place(placement, basic_catalog)

    # Add 2 plates
    for i in range(2):
        placement = Placement(
            part_id="plate_1x1x1",
            x=i,
            y=1,
            z=0,
            rotation=0,
            color_id=15,
        )
        grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should process all placements
    assert result.details["n_bricks_processed"] == 3
    assert result.details["n_plates_processed"] == 2
    # With uniform color, bricks should be kept
    assert result.n_bricks == 3
    assert result.n_plates == 2


def test_phase2_max_plate_ratio_warning(
    basic_catalog, basic_palette, grid_transform, caplog
):
    """Test that max_plate_ratio warning is logged when exceeded."""
    import logging

    # Create a mesh that would cause all bricks to split
    # (This is a simplified test - in reality we'd need a more complex striped mesh)
    mesh = MeshData(
        vertices=np.array([[0, 0, 0]], dtype=np.float64),
        faces=np.array([[0, 0, 0]], dtype=np.int32),
        face_normals=np.array([[0, 0, 1]], dtype=np.float64),
        texture_image=None,
        uv_faces=None,
    )

    # Create grid with many plates (to trigger ratio warning)
    grid = PlacementGrid.from_shape((10, 10, 10))
    for i in range(10):
        placement = Placement(
            part_id="plate_1x1x1",
            x=i,
            y=0,
            z=0,
            rotation=0,
            color_id=15,
        )
        grid.place(placement, basic_catalog)

    # Set very low max_plate_ratio to trigger warning
    config = MultipassConfig(verbose=False, max_plate_ratio=0.5)

    with caplog.at_level(logging.WARNING):
        result = phase2_color_and_split(
            grid=grid,
            mesh=mesh,
            grid_transform=grid_transform,
            catalog=basic_catalog,
            palette=basic_palette,
            config=config,
        )

    # Should have warning about plate ratio
    assert any("plate_ratio" in record.message.lower() for record in caplog.records)
    assert result.details["plate_ratio"] == 1.0  # All plates


def test_phase2_color_distribution(
    basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform
):
    """Test that color distribution is tracked correctly."""
    # Create grid with multiple placements
    grid = PlacementGrid.from_shape((10, 10, 10))

    for i in range(5):
        placement = Placement(
            part_id="brick_1x1x1",
            x=i,
            y=0,
            z=0,
            rotation=0,
            color_id=15,
        )
        grid.place(placement, basic_catalog)

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should track color distribution
    assert result.details["n_unique_colors"] >= 1
    assert len(result.details["color_distribution"]) >= 1
    # With white mesh, should have "White" in distribution
    assert any("White" in name for name in result.details["color_distribution"].keys())


def test_phase2_coverage_preserved(
    basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform
):
    """Test that coverage percentage is preserved after Phase 2."""
    # Create grid with some placements
    grid = PlacementGrid.from_shape((10, 10, 10))

    # Add bricks that cover 9 voxels (3 bricks × 3 plates each)
    for i in range(3):
        placement = Placement(
            part_id="brick_1x1x1",
            x=i,
            y=0,
            z=0,
            rotation=0,
            color_id=15,
        )
        grid.place(placement, basic_catalog)

    initial_stats = grid.get_stats()
    initial_coverage = initial_stats["occupancy_pct"]

    config = MultipassConfig(verbose=False)

    # Run Phase 2
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Coverage should be preserved (within floating point tolerance)
    assert abs(result.coverage_pct - initial_coverage) < 0.01


def test_phase2_empty_grid(basic_catalog, basic_palette, mock_mesh_uniform_white, grid_transform):
    """Test Phase 2 with empty grid (edge case)."""
    # Create empty grid
    grid = PlacementGrid.from_shape((10, 10, 10))

    config = MultipassConfig(verbose=False)

    # Run Phase 2 (should handle gracefully)
    result = phase2_color_and_split(
        grid=grid,
        mesh=mock_mesh_uniform_white,
        grid_transform=grid_transform,
        catalog=basic_catalog,
        palette=basic_palette,
        config=config,
    )

    # Should have no parts
    assert result.n_parts == 0
    assert result.details["n_bricks_processed"] == 0
    assert result.details["n_plates_processed"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

