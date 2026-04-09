"""Tests for rubric.analysis.metrics — color, shape, and feature metrics.

Verifies:
- Color error is 0 for identical views, positive for different views
- Shape error is 0 for identical masks, 1 for disjoint masks
- Feature survival passes for identical views, may fail for degraded views
- Aggregate metrics combine per-view results correctly
- Batch Lab conversion matches single-pixel conversion
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.analysis.metrics import (
    AggregateMetrics,
    ViewMetrics,
    _batch_rgb_to_lab,
    _resize_color,
    _resize_mask,
    compute_all_metrics,
    compute_color_error,
    compute_color_error_fast,
    compute_feature_survival,
    compute_shape_error,
)
from rubric.color.quantize import _rgb_to_lab_approx
from rubric.render.views import ViewDirection, ViewImage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_view(
    h: int,
    w: int,
    color: tuple[int, int, int],
    direction: ViewDirection = ViewDirection.POS_Z,
    mask_fill: bool = True,
) -> ViewImage:
    """Create a synthetic ViewImage."""
    cimg = np.full((h, w, 3), color, dtype=np.uint8)
    mask = np.full((h, w), mask_fill, dtype=bool)
    depth = np.where(mask, 1.0, np.inf)
    return ViewImage(color=cimg, mask=mask, depth=depth, direction=direction)


def _make_palette_rgb() -> np.ndarray:
    """Simple 4-color palette for testing."""
    return np.array([
        [255, 255, 255],  # white
        [0, 0, 0],        # black
        [200, 30, 30],    # red
        [30, 30, 200],    # blue
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Color error
# ---------------------------------------------------------------------------

class TestColorError:
    def test_identical_views_zero_error(self) -> None:
        v = _make_view(4, 4, (128, 128, 128))
        assert compute_color_error(v, v) == pytest.approx(0.0, abs=0.01)

    def test_different_colors_positive_error(self) -> None:
        t = _make_view(4, 4, (255, 0, 0))
        o = _make_view(4, 4, (0, 0, 255))
        err = compute_color_error(t, o)
        assert err > 10.0  # red vs blue is very different in Lab

    def test_empty_mask_zero_error(self) -> None:
        t = _make_view(4, 4, (255, 0, 0), mask_fill=False)
        o = _make_view(4, 4, (0, 0, 255), mask_fill=False)
        assert compute_color_error(t, o) == 0.0

    def test_fast_matches_slow(self) -> None:
        t = _make_view(4, 4, (200, 100, 50))
        o = _make_view(4, 4, (100, 200, 150))
        slow = compute_color_error(t, o)
        fast = compute_color_error_fast(t, o)
        assert slow == pytest.approx(fast, abs=0.5)

    def test_white_vs_black_large_error(self) -> None:
        t = _make_view(4, 4, (255, 255, 255))
        o = _make_view(4, 4, (0, 0, 0))
        err = compute_color_error_fast(t, o)
        assert err > 90.0  # L*=100 vs L*=0


# ---------------------------------------------------------------------------
# Shape error
# ---------------------------------------------------------------------------

class TestShapeError:
    def test_identical_masks_zero_error(self) -> None:
        v = _make_view(4, 4, (128, 128, 128))
        assert compute_shape_error(v, v) == pytest.approx(0.0)

    def test_disjoint_masks_max_error(self) -> None:
        t = _make_view(4, 4, (128, 128, 128), mask_fill=True)
        # Create output with no visible pixels
        o = _make_view(4, 4, (128, 128, 128), mask_fill=False)
        err = compute_shape_error(t, o)
        assert err == pytest.approx(1.0)

    def test_both_empty_zero_error(self) -> None:
        t = _make_view(4, 4, (128, 128, 128), mask_fill=False)
        o = _make_view(4, 4, (128, 128, 128), mask_fill=False)
        assert compute_shape_error(t, o) == pytest.approx(0.0)

    def test_half_overlap(self) -> None:
        """Half of target visible, half of output visible, no overlap → error = 1.0."""
        t = _make_view(4, 4, (128, 128, 128))
        t.mask[:2, :] = True
        t.mask[2:, :] = False
        o = _make_view(4, 4, (128, 128, 128))
        o.mask[:2, :] = False
        o.mask[2:, :] = True
        err = compute_shape_error(t, o)
        assert err == pytest.approx(1.0)

    def test_partial_overlap(self) -> None:
        """3/4 overlap should give low but non-zero error."""
        t = _make_view(4, 4, (128, 128, 128))
        o = _make_view(4, 4, (128, 128, 128))
        o.mask[0, 0] = False  # remove one pixel
        err = compute_shape_error(t, o)
        assert 0.0 < err < 0.2


# ---------------------------------------------------------------------------
# Feature survival
# ---------------------------------------------------------------------------

class TestFeatureSurvival:
    def test_identical_views_pass(self) -> None:
        v = _make_view(8, 8, (128, 128, 128))
        palette = _make_palette_rgb()
        score = compute_feature_survival(v, v, palette)
        assert score.passes

    def test_uniform_color_trivially_passes(self) -> None:
        """Uniform color has no boundaries → trivially passes."""
        v = _make_view(8, 8, (255, 255, 255))
        palette = _make_palette_rgb()
        score = compute_feature_survival(v, v, palette)
        assert score.passes
        assert score.coverage == 1.0

    def test_boundary_present(self) -> None:
        """Image with a color boundary should detect features."""
        palette = _make_palette_rgb()
        img = np.full((8, 8, 3), [255, 255, 255], dtype=np.uint8)
        img[:, 4:] = [0, 0, 0]  # half black, half white
        mask = np.ones((8, 8), dtype=bool)
        depth = np.ones((8, 8), dtype=np.float64)
        t = ViewImage(color=img, mask=mask, depth=depth, direction=ViewDirection.POS_Z)
        score = compute_feature_survival(t, t, palette)
        assert score.passes
        assert score.coverage >= 0.85


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

class TestAggregateMetrics:
    def test_identical_views_aggregate(self) -> None:
        palette = _make_palette_rgb()
        v_pos_z = _make_view(4, 4, (128, 128, 128), ViewDirection.POS_Z)
        v_neg_z = _make_view(4, 4, (128, 128, 128), ViewDirection.NEG_Z)

        target = {ViewDirection.POS_Z: v_pos_z, ViewDirection.NEG_Z: v_neg_z}
        output = {ViewDirection.POS_Z: v_pos_z, ViewDirection.NEG_Z: v_neg_z}

        agg = compute_all_metrics(target, output, palette)
        assert agg.n_views == 2
        assert agg.mean_color_error == pytest.approx(0.0, abs=0.01)
        assert agg.mean_shape_error == pytest.approx(0.0)
        assert agg.all_features_pass

    def test_no_common_views_empty(self) -> None:
        palette = _make_palette_rgb()
        target = {ViewDirection.POS_Z: _make_view(4, 4, (128, 128, 128), ViewDirection.POS_Z)}
        output = {ViewDirection.NEG_Z: _make_view(4, 4, (128, 128, 128), ViewDirection.NEG_Z)}
        agg = compute_all_metrics(target, output, palette)
        assert agg.n_views == 0

    def test_to_dict(self) -> None:
        palette = _make_palette_rgb()
        v = _make_view(4, 4, (128, 128, 128), ViewDirection.POS_Z)
        agg = compute_all_metrics(
            {ViewDirection.POS_Z: v},
            {ViewDirection.POS_Z: v},
            palette,
        )
        d = agg.to_dict()
        assert "mean_color_error" in d
        assert "mean_shape_error" in d
        assert "per_view" in d


# ---------------------------------------------------------------------------
# Batch Lab conversion
# ---------------------------------------------------------------------------

class TestBatchRgbToLab:
    def test_white(self) -> None:
        pixels = np.array([[255, 255, 255]], dtype=np.float64)
        lab = _batch_rgb_to_lab(pixels)
        assert lab[0, 0] == pytest.approx(100.0, abs=1.0)

    def test_black(self) -> None:
        pixels = np.array([[0, 0, 0]], dtype=np.float64)
        lab = _batch_rgb_to_lab(pixels)
        assert lab[0, 0] == pytest.approx(0.0, abs=1.0)

    def test_matches_single_conversion(self) -> None:
        pixels = np.array([[200, 100, 50]], dtype=np.float64)
        lab_batch = _batch_rgb_to_lab(pixels)
        lab_single = _rgb_to_lab_approx(200, 100, 50)
        np.testing.assert_allclose(lab_batch[0], lab_single, atol=0.1)

    def test_multiple_pixels(self) -> None:
        pixels = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
        ], dtype=np.float64)
        lab = _batch_rgb_to_lab(pixels)
        assert lab.shape == (3, 3)
        # Red, green, blue should have different a* and b* values
        assert lab[0, 1] > 0  # red has positive a*
        assert lab[1, 1] < 0  # green has negative a*


# ---------------------------------------------------------------------------
# Resize helpers
# ---------------------------------------------------------------------------

class TestResizeHelpers:
    def test_resize_color_same_size(self) -> None:
        img = np.random.randint(0, 255, (4, 4, 3), dtype=np.uint8)
        result = _resize_color(img, (4, 4))
        np.testing.assert_array_equal(result, img)

    def test_resize_color_downsample(self) -> None:
        img = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
        result = _resize_color(img, (4, 4))
        assert result.shape == (4, 4, 3)

    def test_resize_mask_same_size(self) -> None:
        mask = np.ones((4, 4), dtype=bool)
        result = _resize_mask(mask, (4, 4))
        np.testing.assert_array_equal(result, mask)

    def test_resize_mask_downsample(self) -> None:
        mask = np.ones((8, 8), dtype=bool)
        result = _resize_mask(mask, (4, 4))
        assert result.shape == (4, 4)
        assert result.all()  # all True should remain all True

