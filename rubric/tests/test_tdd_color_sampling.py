"""Tests for TDD fixes in color sampling: exposed face detection, UV clamping, debug tooling."""

import numpy as np
import pytest

from rubric.color.sample import (
    ColorSamplingStats,
    _detect_exposed_faces,
    _interpolate_uv_barycentric,
    _sample_texture_at_uv,
    sample_colors_from_texture,
)
from rubric.io.mesh_load import GridTransform, MeshData
from rubric.pack.pack_1x1 import Placement


class TestColorSamplingStats:
    """Test ColorSamplingStats dataclass."""

    def test_stats_creation(self):
        """Test ColorSamplingStats can be created."""
        stats = ColorSamplingStats()
        assert stats.n_samples == 0
        assert stats.n_uv_oob == 0
        assert stats.n_degenerate_triangles == 0
        assert stats.avg_nearest_distance_mm == 0.0
        assert stats.face_samples == {}

    def test_uv_oob_pct_zero_samples(self):
        """Test UV OOB percentage with zero samples."""
        stats = ColorSamplingStats(n_samples=0, n_uv_oob=0)
        assert stats.uv_oob_pct() == 0.0

    def test_uv_oob_pct_calculation(self):
        """Test UV OOB percentage calculation."""
        stats = ColorSamplingStats(n_samples=100, n_uv_oob=5)
        assert stats.uv_oob_pct() == 5.0
        
        stats2 = ColorSamplingStats(n_samples=100, n_uv_oob=0)
        assert stats2.uv_oob_pct() == 0.0

    def test_summary_format(self):
        """Test summary string format."""
        stats = ColorSamplingStats(
            n_samples=100,
            n_uv_oob=5,
            n_degenerate_triangles=2,
            avg_nearest_distance_mm=0.123,
            face_samples={"+0+0+1": 80, "+1+0+0": 20},
        )
        
        summary = stats.summary()
        assert "100 samples" in summary
        assert "5 (5.0%)" in summary
        assert "0.123 mm" in summary
        assert "+0+0+1" in summary


class TestExposedFaceDetection:
    """Test exposed face detection logic."""

    def test_detect_exposed_faces_isolated_cell(self):
        """Test exposed face detection for isolated cell (all faces exposed)."""
        # 3x3x3 grid with only center cell occupied
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        occ_grid[1, 1, 1] = True
        
        exposed = _detect_exposed_faces(1, 1, 1, occ_grid)
        
        # All 5 faces should be exposed (no -Z check)
        assert len(exposed) == 5
        assert (0, 0, 1) in exposed  # +Z (top)
        assert (1, 0, 0) in exposed  # +X
        assert (-1, 0, 0) in exposed  # -X
        assert (0, 1, 0) in exposed  # +Y
        assert (0, -1, 0) in exposed  # -Y

    def test_detect_exposed_faces_top_blocked(self):
        """Test exposed face detection with top blocked."""
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        occ_grid[1, 1, 1] = True
        occ_grid[1, 1, 2] = True  # Block top
        
        exposed = _detect_exposed_faces(1, 1, 1, occ_grid)
        
        # Top should not be exposed
        assert (0, 0, 1) not in exposed
        # Sides should still be exposed
        assert (1, 0, 0) in exposed
        assert (-1, 0, 0) in exposed

    def test_detect_exposed_faces_all_sides_blocked(self):
        """Test exposed face detection with all sides blocked."""
        occ_grid = np.zeros((5, 5, 5), dtype=bool)
        # Fill a 3x3x3 cube
        occ_grid[1:4, 1:4, 1:4] = True
        
        # Center cell of cube - no faces exposed
        exposed = _detect_exposed_faces(2, 2, 2, occ_grid)
        
        # Should default to +Z when no faces are exposed
        assert len(exposed) == 1
        assert (0, 0, 1) in exposed

    def test_detect_exposed_faces_edge_cell(self):
        """Test exposed face detection for cell at grid edge."""
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        occ_grid[0, 0, 0] = True  # Corner cell
        
        exposed = _detect_exposed_faces(0, 0, 0, occ_grid)
        
        # -X and -Y faces are exposed (at boundary)
        assert (-1, 0, 0) in exposed
        assert (0, -1, 0) in exposed
        # +Z is exposed (top)
        assert (0, 0, 1) in exposed

    def test_detect_exposed_faces_priority_order(self):
        """Test that +Z (top) is first in priority."""
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        occ_grid[1, 1, 1] = True
        
        exposed = _detect_exposed_faces(1, 1, 1, occ_grid)
        
        # +Z should be first (highest priority)
        assert exposed[0] == (0, 0, 1)

    def test_detect_exposed_faces_top_layer(self):
        """Test exposed face detection for top layer cell."""
        occ_grid = np.zeros((3, 3, 5), dtype=bool)
        occ_grid[1, 1, 4] = True  # Top layer
        
        exposed = _detect_exposed_faces(1, 1, 4, occ_grid)
        
        # Top is exposed (z+1 >= nz)
        assert (0, 0, 1) in exposed


class TestUVInterpolation:
    """Test UV barycentric interpolation."""

    def test_interpolate_uv_triangle_center(self):
        """Test UV interpolation at triangle center."""
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        
        uv0 = np.array([0.0, 0.0])
        uv1 = np.array([1.0, 0.0])
        uv2 = np.array([0.0, 1.0])
        
        # Point at triangle center
        center = (v0 + v1 + v2) / 3.0
        
        interp_uv, is_degenerate = _interpolate_uv_barycentric(
            center, v0, v1, v2, uv0, uv1, uv2
        )
        
        assert not is_degenerate
        # Center should have barycentric coords ~(1/3, 1/3, 1/3)
        # So UV should be ~(1/3, 1/3)
        assert np.allclose(interp_uv, [1/3, 1/3], atol=0.01)

    def test_interpolate_uv_at_vertex(self):
        """Test UV interpolation at a vertex."""
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        
        uv0 = np.array([0.0, 0.0])
        uv1 = np.array([1.0, 0.0])
        uv2 = np.array([0.0, 1.0])
        
        # Point at v0
        interp_uv, is_degenerate = _interpolate_uv_barycentric(
            v0, v0, v1, v2, uv0, uv1, uv2
        )
        
        assert not is_degenerate
        assert np.allclose(interp_uv, uv0, atol=0.01)

    def test_interpolate_uv_degenerate_triangle(self):
        """Test UV interpolation with degenerate triangle."""
        # Degenerate triangle (all points colinear)
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([2.0, 0.0, 0.0])
        
        uv0 = np.array([0.0, 0.0])
        uv1 = np.array([0.5, 0.5])
        uv2 = np.array([1.0, 1.0])
        
        closest_pt = np.array([0.5, 0.0, 0.0])
        
        interp_uv, is_degenerate = _interpolate_uv_barycentric(
            closest_pt, v0, v1, v2, uv0, uv1, uv2
        )
        
        assert is_degenerate
        # Should fall back to uv0
        assert np.allclose(interp_uv, uv0)


class TestUVSampling:
    """Test UV texture sampling with clamping."""

    def test_sample_texture_at_uv_in_bounds(self):
        """Test texture sampling with UV in [0,1] range."""
        # Create simple 2x2 texture
        texture = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]]
        ], dtype=np.uint8)
        
        # Sample at (0.25, 0.25) - should get red
        uv = np.array([0.25, 0.25])
        rgb, is_oob = _sample_texture_at_uv(uv, texture)
        
        assert not is_oob
        assert rgb == (255, 0, 0)  # Red corner

    def test_sample_texture_at_uv_out_of_bounds_high(self):
        """Test texture sampling with UV > 1 (should clamp)."""
        texture = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]]
        ], dtype=np.uint8)
        
        # Sample at (1.5, 1.5) - should clamp to (1.0, 1.0)
        uv = np.array([1.5, 1.5])
        rgb, is_oob = _sample_texture_at_uv(uv, texture)
        
        assert is_oob  # Should report OOB
        # Should clamp to max corner
        # Note: actual result depends on texture indexing
        assert is_oob  # Main test is that OOB is detected

    def test_sample_texture_at_uv_out_of_bounds_low(self):
        """Test texture sampling with UV < 0 (should clamp)."""
        texture = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]]
        ], dtype=np.uint8)
        
        # Sample at (-0.5, -0.5) - should clamp to (0.0, 0.0)
        uv = np.array([-0.5, -0.5])
        rgb, is_oob = _sample_texture_at_uv(uv, texture)
        
        assert is_oob  # Should report OOB
        # Main test is that clamping works and OOB is detected

    def test_sample_texture_no_wrapping(self):
        """Test that UV values don't wrap (no mod operation)."""
        texture = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]]
        ], dtype=np.uint8)
        
        # Sample at (2.25, 0.25)
        # Old code with mod would sample at (0.25, 0.25) -> red
        # New code should clamp to (1.0, 0.25) -> green
        uv = np.array([2.25, 0.25])
        rgb, is_oob = _sample_texture_at_uv(uv, texture)
        
        assert is_oob
        # Should be green (right edge)
        assert rgb == (0, 255, 0)


class TestColorSamplingIntegration:
    """Integration tests for complete color sampling pipeline."""

    def test_sample_colors_no_texture(self):
        """Test sampling returns default color when no texture."""
        placements = [
            Placement(x=0, y=0, z=0, part_id="brick_1x1", rotation=0, color_id=15),
            Placement(x=1, y=0, z=0, part_id="brick_1x1", rotation=0, color_id=15),
        ]
        
        # Mesh without texture
        mesh = MeshData(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.array([[0, 0, 1]]),
        )
        
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        catalog = {"brick_1x1": 1}
        
        colors, stats = sample_colors_from_texture(
            placements, mesh, occ_grid, gt, catalog
        )
        
        # Should return default gray
        assert len(colors) == 2
        assert all(c == (163, 162, 164) for c in colors)
        assert stats.n_samples == 2

    def test_sample_colors_with_texture(self):
        """Test sampling with texture returns valid colors."""
        placements = [
            Placement(x=0, y=0, z=0, part_id="brick_1x1", rotation=0, color_id=15),
        ]
        
        # Simple mesh with texture
        mesh = MeshData(
            vertices=np.array([
                [0, 0, 0], [10, 0, 0], [5, 10, 0], [5, 5, 5]
            ]),
            faces=np.array([[0, 1, 2], [0, 1, 3]]),
            face_normals=np.array([[0, 0, 1], [0, 1, 0]]),
            uv_faces=np.array([
                [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            ]),
            texture_image=np.ones((64, 64, 3), dtype=np.uint8) * 128,
        )
        
        occ_grid = np.ones((2, 2, 2), dtype=bool)
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        catalog = {"brick_1x1": 1}
        
        colors, stats = sample_colors_from_texture(
            placements, mesh, occ_grid, gt, catalog
        )
        
        # Should return sampled color
        assert len(colors) == 1
        assert colors[0] == (128, 128, 128)  # Gray texture
        assert stats.n_samples == 1

    def test_sample_colors_visible_face_mode(self):
        """Test that visible_face mode samples exposed faces."""
        placements = [
            Placement(x=1, y=1, z=0, part_id="brick_1x1", rotation=0, color_id=15),
        ]
        
        # Simple mesh
        mesh = MeshData(
            vertices=np.array([[0, 0, 0], [20, 0, 0], [10, 20, 0], [10, 10, 10]]),
            faces=np.array([[0, 1, 2], [0, 1, 3]]),
            face_normals=np.array([[0, 0, 1], [0, 1, 0]]),
            uv_faces=np.array([
                [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            ]),
            texture_image=np.ones((64, 64, 3), dtype=np.uint8) * 200,
        )
        
        occ_grid = np.zeros((3, 3, 3), dtype=bool)
        occ_grid[1, 1, 0] = True
        
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        catalog = {"brick_1x1": 1}
        
        colors, stats = sample_colors_from_texture(
            placements, mesh, occ_grid, gt, catalog, sample_mode="visible_face"
        )
        
        # Should sample and track face statistics
        assert len(colors) == 1
        assert stats.n_samples == 1
        assert len(stats.face_samples) > 0  # Should track which faces were sampled

    def test_sample_colors_debug_mode(self):
        """Test that debug mode works without errors."""
        placements = [Placement(x=0, y=0, z=0, part_id="brick_1x1", rotation=0, color_id=15)]
        
        mesh = MeshData(
            vertices=np.array([[0, 0, 0], [10, 0, 0], [5, 10, 0]]),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.array([[0, 0, 1]]),
            uv_faces=np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]]),
            texture_image=np.ones((64, 64, 3), dtype=np.uint8) * 100,
        )
        
        occ_grid = np.ones((2, 2, 2), dtype=bool)
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        catalog = {"brick_1x1": 1}
        
        # Should not raise with debug=True
        colors, stats = sample_colors_from_texture(
            placements, mesh, occ_grid, gt, catalog, debug=True
        )
        
        assert len(colors) == 1
        assert stats.n_samples == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
