"""Tests for rubric.render.views — orthographic view rendering.

Verifies:
- Grid view rendering produces correct masks and colors for all 6 directions
- Mesh view rendering produces non-empty results for a cube
- build_color_grid correctly maps placements to a color volume
- ViewDirection enum covers all 6 canonical views
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.render.views import (
    ALL_VIEWS,
    ViewDirection,
    ViewImage,
    build_color_grid,
    render_grid_view,
    render_grid_views,
    render_mesh_view,
    render_mesh_views,
    _view_axes,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_grid() -> np.ndarray:
    """3×3×3 fully occupied grid."""
    return np.ones((3, 3, 3), dtype=bool)


@pytest.fixture
def small_color_grid() -> np.ndarray:
    """3×3×3 color grid — red everywhere."""
    cg = np.zeros((3, 3, 3, 3), dtype=np.uint8)
    cg[..., 0] = 200  # red channel
    cg[..., 1] = 30
    cg[..., 2] = 30
    return cg


@pytest.fixture
def l_shaped_grid() -> np.ndarray:
    """4×4×4 L-shaped grid for asymmetric testing."""
    occ = np.zeros((4, 4, 4), dtype=bool)
    # Vertical bar
    occ[0, 0, :] = True
    # Horizontal bar
    occ[:, 0, 0] = True
    return occ


# ---------------------------------------------------------------------------
# ViewDirection & helpers
# ---------------------------------------------------------------------------

class TestViewDirection:
    def test_all_views_has_six(self) -> None:
        assert len(ALL_VIEWS) == 6

    def test_all_views_are_unique(self) -> None:
        assert len(set(ALL_VIEWS)) == 6

    def test_view_axes_returns_tuple(self) -> None:
        for v in ALL_VIEWS:
            u, vv, r, pos = _view_axes(v)
            assert 0 <= u <= 2
            assert 0 <= vv <= 2
            assert 0 <= r <= 2
            assert u != vv
            assert u != r
            assert vv != r
            assert isinstance(pos, bool)


# ---------------------------------------------------------------------------
# Grid view rendering
# ---------------------------------------------------------------------------

class TestRenderGridView:
    def test_full_grid_all_views_fully_visible(self, small_grid: np.ndarray) -> None:
        """A fully occupied 3×3×3 grid should be fully visible from every direction."""
        for direction in ALL_VIEWS:
            view = render_grid_view(small_grid, None, direction)
            assert isinstance(view, ViewImage)
            assert view.mask.any(), f"No visible pixels for {direction}"
            # All pixels in the view should be visible
            assert view.mask.all(), f"Not all pixels visible for {direction}"

    def test_full_grid_default_color(self, small_grid: np.ndarray) -> None:
        """Without a color grid, default gray should be used."""
        view = render_grid_view(small_grid, None, ViewDirection.POS_Z)
        visible = view.color[view.mask]
        # All visible pixels should be default gray (163, 162, 164)
        assert np.all(visible[:, 0] == 163)

    def test_full_grid_with_color(
        self, small_grid: np.ndarray, small_color_grid: np.ndarray,
    ) -> None:
        """Color grid should be reflected in the rendered view."""
        view = render_grid_view(small_grid, small_color_grid, ViewDirection.POS_Z)
        visible = view.color[view.mask]
        assert np.all(visible[:, 0] == 200)  # red channel

    def test_empty_grid_no_visibility(self) -> None:
        """An empty grid should produce no visible pixels."""
        occ = np.zeros((3, 3, 3), dtype=bool)
        view = render_grid_view(occ, None, ViewDirection.POS_Z)
        assert not view.mask.any()

    def test_single_voxel(self) -> None:
        """A single voxel should be visible from all directions."""
        occ = np.zeros((3, 3, 3), dtype=bool)
        occ[1, 1, 1] = True
        for direction in ALL_VIEWS:
            view = render_grid_view(occ, None, direction)
            assert view.mask.sum() >= 1, f"Single voxel not visible from {direction}"

    def test_view_image_shape(self, small_grid: np.ndarray) -> None:
        """View image dimensions should match the grid projection."""
        view = render_grid_view(small_grid, None, ViewDirection.POS_Z)
        # POS_Z: u=X(3), v=Y(3) → image (3, 3)
        assert view.color.shape == (3, 3, 3)
        assert view.mask.shape == (3, 3)
        assert view.depth.shape == (3, 3)

    def test_depth_values_finite_where_visible(self, small_grid: np.ndarray) -> None:
        """Depth should be finite where mask is True."""
        view = render_grid_view(small_grid, None, ViewDirection.POS_X)
        assert np.all(np.isfinite(view.depth[view.mask]))
        assert np.all(np.isinf(view.depth[~view.mask]))

    def test_l_shape_partial_visibility(self, l_shaped_grid: np.ndarray) -> None:
        """L-shaped grid should have partial visibility."""
        view = render_grid_view(l_shaped_grid, None, ViewDirection.POS_Z)
        # Not all pixels should be visible
        assert view.mask.any()
        assert not view.mask.all()


class TestRenderGridViews:
    def test_returns_all_six_views(self, small_grid: np.ndarray) -> None:
        views = render_grid_views(small_grid)
        assert len(views) == 6
        for v in ALL_VIEWS:
            assert v in views

    def test_subset_of_views(self, small_grid: np.ndarray) -> None:
        subset = [ViewDirection.POS_X, ViewDirection.POS_Z]
        views = render_grid_views(small_grid, views=subset)
        assert len(views) == 2
        assert ViewDirection.POS_X in views
        assert ViewDirection.POS_Z in views


# ---------------------------------------------------------------------------
# Mesh view rendering
# ---------------------------------------------------------------------------

class TestRenderMeshView:
    def test_cube_mesh_visible(self, cube_mesh_data) -> None:
        """A cube mesh should produce visible pixels from all directions."""
        for direction in ALL_VIEWS:
            view = render_mesh_view(
                cube_mesh_data.vertices,
                cube_mesh_data.faces,
                direction,
                resolution=(16, 16),
                bounds_min=cube_mesh_data.bounds_min,
                bounds_max=cube_mesh_data.bounds_max,
            )
            assert view.mask.any(), f"Cube not visible from {direction}"

    def test_cube_mesh_shape(self, cube_mesh_data) -> None:
        view = render_mesh_view(
            cube_mesh_data.vertices,
            cube_mesh_data.faces,
            ViewDirection.POS_Z,
            resolution=(10, 12),
            bounds_min=cube_mesh_data.bounds_min,
            bounds_max=cube_mesh_data.bounds_max,
        )
        assert view.color.shape == (10, 12, 3)
        assert view.mask.shape == (10, 12)

    def test_mesh_views_batch(self, cube_mesh_data) -> None:
        views = render_mesh_views(
            cube_mesh_data.vertices,
            cube_mesh_data.faces,
            cube_mesh_data.bounds_min,
            cube_mesh_data.bounds_max,
            resolution=8,
        )
        assert len(views) == 6
        for v in ALL_VIEWS:
            assert v in views
            assert views[v].mask.any()


# ---------------------------------------------------------------------------
# build_color_grid
# ---------------------------------------------------------------------------

class TestBuildColorGrid:
    def test_basic_color_assignment(self) -> None:
        """Placements should produce correct colors in the grid."""
        from rubric.pack.pack_1x1 import Placement

        occ = np.ones((2, 2, 3), dtype=bool)
        placements = [
            Placement("plate_1x1x1", 0, 0, 0, 0, 4),  # red
            Placement("brick_1x1x1", 1, 1, 0, 0, 15),  # white
        ]
        catalog_parts = {"plate_1x1x1": 1, "brick_1x1x1": 3}
        color_map = {4: (196, 40, 27), 15: (255, 255, 255)}

        cg = build_color_grid(occ, placements, catalog_parts, color_map)
        assert cg.shape == (2, 2, 3, 3)
        # plate at (0,0,0) should be red
        np.testing.assert_array_equal(cg[0, 0, 0], [196, 40, 27])
        # brick at (1,1,0..2) should be white
        np.testing.assert_array_equal(cg[1, 1, 0], [255, 255, 255])
        np.testing.assert_array_equal(cg[1, 1, 1], [255, 255, 255])
        np.testing.assert_array_equal(cg[1, 1, 2], [255, 255, 255])

    def test_empty_placements(self) -> None:
        occ = np.ones((2, 2, 2), dtype=bool)
        cg = build_color_grid(occ, [], {}, {})
        assert cg.shape == (2, 2, 2, 3)
        assert np.all(cg == 0)

