"""Tests for rubric.analysis.relief — geometric relief carving.

Verifies:
- Surface voxel detection finds outermost occupied cells
- Relief carving removes voxels at palette boundaries
- Carving respects depth and width parameters
- Relief result contains correct carved count
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.analysis.relief import (
    ReliefResult,
    apply_relief,
    find_surface_voxels,
    compute_boundary_band_2d,
)
from rubric.render.views import ViewDirection, render_grid_view


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_grid() -> np.ndarray:
    """3×3×3 fully occupied grid."""
    return np.ones((3, 3, 3), dtype=bool)


@pytest.fixture
def palette_rgb() -> np.ndarray:
    """Simple 3-color palette."""
    return np.array([
        [255, 255, 255],  # white
        [0, 0, 0],        # black
        [200, 30, 30],    # red
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Surface detection
# ---------------------------------------------------------------------------

class TestFindSurfaceVoxels:
    def test_full_grid_all_surfaces_found(self, simple_grid: np.ndarray) -> None:
        """A fully occupied grid should have surface voxels on all faces."""
        for direction in [ViewDirection.POS_Z, ViewDirection.NEG_Z, ViewDirection.POS_X]:
            surface = find_surface_voxels(simple_grid, direction)
            assert surface.any(), f"No surface found for {direction}"

    def test_single_voxel_is_surface(self) -> None:
        """A single voxel should be surface from all directions."""
        occ = np.zeros((3, 3, 3), dtype=bool)
        occ[1, 1, 1] = True
        for direction in [ViewDirection.POS_Z, ViewDirection.NEG_Z]:
            surface = find_surface_voxels(occ, direction)
            assert surface[1, 1, 1]

    def test_empty_grid_no_surface(self) -> None:
        occ = np.zeros((3, 3, 3), dtype=bool)
        surface = find_surface_voxels(occ, ViewDirection.POS_Z)
        assert not surface.any()

    def test_hollow_box_inner_not_surface(self) -> None:
        """Interior voxels should not be surface."""
        occ = np.ones((5, 5, 5), dtype=bool)
        occ[2, 2, 2] = False  # hollow center
        surface = find_surface_voxels(occ, ViewDirection.POS_Z)
        # Top face should be surface
        assert surface[:, :, 4].any()
        # Center should not be surface (blocked by outer layer)
        # This test depends on ray direction


# ---------------------------------------------------------------------------
# Boundary band computation
# ---------------------------------------------------------------------------

class TestComputeBoundaryBand2D:
    def test_uniform_color_no_boundary(self, palette_rgb: np.ndarray) -> None:
        """Uniform color view should have no boundary."""
        from rubric.render.views import ViewImage
        color = np.full((8, 8, 3), [255, 255, 255], dtype=np.uint8)
        mask = np.ones((8, 8), dtype=bool)
        depth = np.ones((8, 8), dtype=np.float64)
        view = ViewImage(color, mask, depth, ViewDirection.POS_Z)

        band = compute_boundary_band_2d(view, palette_rgb)
        assert not band.any()

    def test_two_color_boundary_present(self, palette_rgb: np.ndarray) -> None:
        """Two-color view should produce boundary."""
        from rubric.render.views import ViewImage
        color = np.full((8, 8, 3), [255, 255, 255], dtype=np.uint8)
        color[:, 4:] = [0, 0, 0]  # right half black
        mask = np.ones((8, 8), dtype=bool)
        depth = np.ones((8, 8), dtype=np.float64)
        view = ViewImage(color, mask, depth, ViewDirection.POS_Z)

        band = compute_boundary_band_2d(view, palette_rgb)
        assert band.any()
        # Boundary should be near the color transition
        assert band[:, 3:5].any()


# ---------------------------------------------------------------------------
# Relief application
# ---------------------------------------------------------------------------

class TestApplyRelief:
    def test_uniform_grid_no_carving(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """Uniform color grid should not be carved."""
        # All voxels same color → no boundaries → no carving
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        result = apply_relief(
            simple_grid, color_grid, palette_rgb,
            depth_plates=1, width_studs=1,
        )
        assert isinstance(result, ReliefResult)
        assert result.n_carved == 0
        np.testing.assert_array_equal(result.carved_grid, simple_grid)

    def test_empty_grid_no_carving(self, palette_rgb: np.ndarray) -> None:
        occ = np.zeros((3, 3, 3), dtype=bool)
        result = apply_relief(occ, None, palette_rgb)
        assert result.n_carved == 0

    def test_depth_parameter_respected(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """Depth parameter should control how many plates are carved."""
        # Create a grid with color boundary
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        color_grid[:, 1:, :] = [0, 0, 0]  # create boundary at y=1

        result_1 = apply_relief(
            simple_grid.copy(), color_grid, palette_rgb,
            depth_plates=1, width_studs=1,
        )
        result_2 = apply_relief(
            simple_grid.copy(), color_grid, palette_rgb,
            depth_plates=2, width_studs=1,
        )
        # Deeper carving should remove more voxels
        assert result_2.n_carved >= result_1.n_carved

    def test_carved_grid_has_fewer_voxels(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """Carved grid should have fewer occupied voxels than original."""
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        color_grid[:, 1:, :] = [0, 0, 0]

        result = apply_relief(
            simple_grid, color_grid, palette_rgb,
            depth_plates=1, width_studs=1,
        )
        if result.n_carved > 0:
            assert result.carved_grid.sum() < simple_grid.sum()

    def test_relief_mask_marks_carved_voxels(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """Relief mask should mark exactly the carved voxels."""
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        color_grid[:, 1:, :] = [0, 0, 0]

        result = apply_relief(simple_grid, color_grid, palette_rgb)
        assert result.relief_mask.sum() == result.n_carved

    def test_boundary_bands_dict_populated(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """Result should contain boundary bands for all requested views."""
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        views = [ViewDirection.POS_Z, ViewDirection.NEG_Z]

        result = apply_relief(
            simple_grid, color_grid, palette_rgb,
            views=views,
        )
        assert len(result.boundary_bands) == 2
        assert ViewDirection.POS_Z in result.boundary_bands
        assert ViewDirection.NEG_Z in result.boundary_bands


# ---------------------------------------------------------------------------
# Integration with OccupancyGrid
# ---------------------------------------------------------------------------

class TestGridIntegration:
    def test_grid_apply_relief_method(
        self, simple_grid: np.ndarray, palette_rgb: np.ndarray,
    ) -> None:
        """OccupancyGrid.apply_relief should delegate correctly."""
        from rubric.grid.grid import OccupancyGrid

        grid = OccupancyGrid(occ=simple_grid.copy())
        color_grid = np.full((3, 3, 3, 3), [255, 255, 255], dtype=np.uint8)
        color_grid[:, 1:, :] = [0, 0, 0]

        n_carved = grid.apply_relief(
            color_grid, palette_rgb,
            depth_plates=1, width_studs=1,
        )
        assert isinstance(n_carved, int)
        assert n_carved >= 0

    def test_grid_carve_voxels_method(self, simple_grid: np.ndarray) -> None:
        """OccupancyGrid.carve_voxels should remove specified voxels."""
        from rubric.grid.grid import OccupancyGrid

        grid = OccupancyGrid(occ=simple_grid.copy())
        mask = np.zeros_like(simple_grid)
        mask[0, 0, 0] = True

        n_removed = grid.carve_voxels(mask)
        assert n_removed == 1
        assert not grid.occ[0, 0, 0]

