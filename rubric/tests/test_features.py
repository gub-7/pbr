"""Tests for rubric.analysis.features — boundary detection and feature extraction.

Verifies:
- Boundary detection finds edges between different palette regions
- Thickness estimation produces reasonable values
- Connected component counting works
- Feature scoring detects degraded features
- Feature-driven resolution estimation is reasonable
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.analysis.features import (
    FeatureMap,
    FeatureScore,
    build_palette_index_image,
    compute_boundary_map,
    compute_boundary_thickness,
    compute_feature_score,
    count_boundary_components,
    estimate_min_feature_resolution,
    extract_features,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_palette() -> np.ndarray:
    """Simple 3-color palette."""
    return np.array([
        [255, 255, 255],  # 0: white
        [0, 0, 0],        # 1: black
        [200, 30, 30],    # 2: red
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Palette index image
# ---------------------------------------------------------------------------

class TestBuildPaletteIndexImage:
    def test_uniform_color(self) -> None:
        img = np.full((4, 4, 3), [255, 255, 255], dtype=np.uint8)
        palette = _make_palette()
        idx = build_palette_index_image(img, palette)
        assert idx.shape == (4, 4)
        assert np.all(idx == 0)  # all white

    def test_two_colors(self) -> None:
        img = np.full((4, 4, 3), [255, 255, 255], dtype=np.uint8)
        img[:, 2:] = [0, 0, 0]  # right half black
        palette = _make_palette()
        idx = build_palette_index_image(img, palette)
        assert np.all(idx[:, :2] == 0)
        assert np.all(idx[:, 2:] == 1)


# ---------------------------------------------------------------------------
# Boundary detection
# ---------------------------------------------------------------------------

class TestComputeBoundaryMap:
    def test_uniform_no_boundary(self) -> None:
        idx = np.zeros((4, 4), dtype=np.int32)
        boundary = compute_boundary_map(idx)
        assert not boundary.any()

    def test_vertical_line(self) -> None:
        """A vertical line between two regions should produce boundary pixels."""
        idx = np.zeros((4, 4), dtype=np.int32)
        idx[:, 2:] = 1
        boundary = compute_boundary_map(idx)
        assert boundary.any()
        # Boundary should be at the edge
        assert boundary[:, 1].any() or boundary[:, 2].any()

    def test_single_pixel_surrounded(self) -> None:
        """A single different pixel should be a boundary."""
        idx = np.zeros((5, 5), dtype=np.int32)
        idx[2, 2] = 1
        boundary = compute_boundary_map(idx)
        assert boundary[2, 2]

    def test_mask_restricts_boundary(self) -> None:
        idx = np.zeros((4, 4), dtype=np.int32)
        idx[:, 2:] = 1
        mask = np.zeros((4, 4), dtype=bool)
        mask[:2, :] = True  # only top half visible
        boundary = compute_boundary_map(idx, mask)
        # Only top half should have boundary
        assert boundary[:2, :].any()
        assert not boundary[2:, :].any()


# ---------------------------------------------------------------------------
# Boundary thickness
# ---------------------------------------------------------------------------

class TestComputeBoundaryThickness:
    def test_empty_boundary(self) -> None:
        boundary = np.zeros((4, 4), dtype=bool)
        thickness = compute_boundary_thickness(boundary)
        assert np.all(thickness == 0)

    def test_single_line_has_thickness(self) -> None:
        boundary = np.zeros((5, 5), dtype=bool)
        boundary[2, :] = True  # horizontal line
        thickness = compute_boundary_thickness(boundary)
        assert thickness[2, 2] > 0  # center pixel should have non-zero thickness


# ---------------------------------------------------------------------------
# Connected components
# ---------------------------------------------------------------------------

class TestCountBoundaryComponents:
    def test_empty_zero_components(self) -> None:
        boundary = np.zeros((4, 4), dtype=bool)
        n = count_boundary_components(boundary)
        assert n == 0

    def test_single_connected_region(self) -> None:
        boundary = np.zeros((5, 5), dtype=bool)
        boundary[1:4, 1:4] = True
        n = count_boundary_components(boundary)
        assert n == 1

    def test_two_separate_regions(self) -> None:
        boundary = np.zeros((7, 7), dtype=bool)
        boundary[1, 1] = True
        boundary[5, 5] = True
        n = count_boundary_components(boundary)
        assert n == 2


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class TestExtractFeatures:
    def test_uniform_no_features(self) -> None:
        idx = np.zeros((4, 4), dtype=np.int32)
        fm = extract_features(idx)
        assert isinstance(fm, FeatureMap)
        assert not fm.boundary.any()
        assert fm.n_components == 0
        assert fm.min_thickness == 0.0

    def test_boundary_present(self) -> None:
        idx = np.zeros((8, 8), dtype=np.int32)
        idx[:, 4:] = 1
        fm = extract_features(idx)
        assert fm.boundary.any()
        assert fm.n_components >= 1
        assert fm.mean_thickness > 0


# ---------------------------------------------------------------------------
# Feature scoring
# ---------------------------------------------------------------------------

class TestComputeFeatureScore:
    def test_identical_features_perfect_score(self) -> None:
        idx = np.zeros((8, 8), dtype=np.int32)
        idx[:, 4:] = 1
        fm_target = extract_features(idx)
        fm_output = extract_features(idx)
        score = compute_feature_score(fm_target, fm_output)
        assert isinstance(score, FeatureScore)
        assert score.passes
        assert score.coverage >= 0.85

    def test_no_features_trivially_passes(self) -> None:
        idx = np.zeros((4, 4), dtype=np.int32)
        fm_target = extract_features(idx)
        fm_output = extract_features(idx)
        score = compute_feature_score(fm_target, fm_output)
        assert score.passes
        assert score.coverage == 1.0

    def test_missing_features_fails(self) -> None:
        # Target has boundary
        idx_target = np.zeros((8, 8), dtype=np.int32)
        idx_target[:, 4:] = 1
        fm_target = extract_features(idx_target)

        # Output has no boundary
        idx_output = np.zeros((8, 8), dtype=np.int32)
        fm_output = extract_features(idx_output)

        score = compute_feature_score(fm_target, fm_output)
        assert score.coverage < 0.5


# ---------------------------------------------------------------------------
# Resolution estimation
# ---------------------------------------------------------------------------

class TestEstimateMinFeatureResolution:
    def test_no_features_returns_default(self) -> None:
        idx = np.zeros((64, 64), dtype=np.int32)
        fm = extract_features(idx)
        n_est = estimate_min_feature_resolution(fm, 64)
        assert n_est == 8  # default minimum

    def test_thin_features_require_higher_resolution(self) -> None:
        # Create a thin boundary (1 pixel wide in a 64-pixel image)
        idx = np.zeros((64, 64), dtype=np.int32)
        idx[:, 32] = 1
        fm = extract_features(idx)
        n_est = estimate_min_feature_resolution(fm, 64)
        # Should estimate high N to preserve 1-pixel feature
        assert n_est >= 16

