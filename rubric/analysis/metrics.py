"""Fidelity metrics: color error, shape error, and feature survival.

Provides three complementary metrics for evaluating how well a LEGO grid
output matches a target mesh appearance:

1. **Color error** (E_color): mean perceptual ΔE between palette-quantized
   target and output views, measured in CIE Lab space.
2. **Shape error** (E_shape): silhouette mismatch (XOR / union) between
   target and output masks.
3. **Feature survival** (S_feat): boundary/edge preservation score that
   ensures thin, high-contrast structures survive discretization.

All metrics operate on ``ViewImage`` pairs (target vs output) and can be
aggregated across multiple views.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from rubric.analysis.features import (
    FeatureMap,
    FeatureScore,
    build_palette_index_image,
    compute_feature_score,
    extract_features,
)
from rubric.color.quantize import _rgb_to_lab_approx
from rubric.render.views import ViewDirection, ViewImage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ViewMetrics:
    """Metrics for a single view."""

    direction: ViewDirection
    color_error: float       # mean ΔE (CIE76) over visible pixels
    shape_error: float       # XOR / union of masks (0..1)
    feature_score: FeatureScore
    n_target_pixels: int     # number of visible target pixels
    n_output_pixels: int     # number of visible output pixels


@dataclass
class AggregateMetrics:
    """Metrics aggregated across all views."""

    per_view: dict[ViewDirection, ViewMetrics] = field(default_factory=dict)
    mean_color_error: float = 0.0
    mean_shape_error: float = 0.0
    mean_feature_coverage: float = 0.0
    mean_feature_thin_fail: float = 0.0
    mean_feature_score: float = 0.0
    all_features_pass: bool = True
    n_views: int = 0

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "mean_color_error": round(self.mean_color_error, 4),
            "mean_shape_error": round(self.mean_shape_error, 4),
            "mean_feature_coverage": round(self.mean_feature_coverage, 4),
            "mean_feature_thin_fail": round(self.mean_feature_thin_fail, 4),
            "mean_feature_score": round(self.mean_feature_score, 4),
            "all_features_pass": self.all_features_pass,
            "n_views": self.n_views,
            "per_view": {
                v.value: {
                    "color_error": round(m.color_error, 4),
                    "shape_error": round(m.shape_error, 4),
                    "feature_coverage": round(m.feature_score.coverage, 4),
                    "feature_thin_fail": round(m.feature_score.thin_fail, 4),
                    "feature_passes": m.feature_score.passes,
                }
                for v, m in self.per_view.items()
            },
        }


# ---------------------------------------------------------------------------
# Color error (palette-space ΔE)
# ---------------------------------------------------------------------------

def compute_color_error(
    target: ViewImage,
    output: ViewImage,
) -> float:
    """Compute mean perceptual color error between target and output views.

    Converts visible pixels to CIE Lab and computes Euclidean distance
    (CIE76 ΔE). Only pixels visible in **both** views are compared.

    Parameters
    ----------
    target : ViewImage
        Palette-quantized target view.
    output : ViewImage
        LEGO output view.

    Returns
    -------
    float
        Mean ΔE over shared visible pixels. Returns 0.0 if no shared pixels.
    """
    # Ensure same resolution — resize output to target if needed
    t_color, o_color, shared_mask = _align_views(target, output)

    n_shared = int(shared_mask.sum())
    if n_shared == 0:
        return 0.0

    # Extract shared pixels
    t_pixels = t_color[shared_mask]  # (N, 3) uint8
    o_pixels = o_color[shared_mask]  # (N, 3) uint8

    # Convert to Lab and compute ΔE
    total_de = 0.0
    for i in range(n_shared):
        t_lab = _rgb_to_lab_approx(int(t_pixels[i, 0]), int(t_pixels[i, 1]), int(t_pixels[i, 2]))
        o_lab = _rgb_to_lab_approx(int(o_pixels[i, 0]), int(o_pixels[i, 1]), int(o_pixels[i, 2]))
        de = np.sqrt(sum((a - b) ** 2 for a, b in zip(t_lab, o_lab)))
        total_de += de

    return total_de / n_shared


def compute_color_error_fast(
    target: ViewImage,
    output: ViewImage,
) -> float:
    """Fast vectorized color error using approximate Lab conversion.

    Uses batch RGB-to-Lab conversion for better performance on large images.

    Parameters
    ----------
    target : ViewImage
        Target view.
    output : ViewImage
        Output view.

    Returns
    -------
    float
        Mean ΔE.
    """
    t_color, o_color, shared_mask = _align_views(target, output)

    n_shared = int(shared_mask.sum())
    if n_shared == 0:
        return 0.0

    t_pixels = t_color[shared_mask].astype(np.float64)
    o_pixels = o_color[shared_mask].astype(np.float64)

    t_lab = _batch_rgb_to_lab(t_pixels)
    o_lab = _batch_rgb_to_lab(o_pixels)

    de = np.sqrt(np.sum((t_lab - o_lab) ** 2, axis=1))
    return float(np.mean(de))


# ---------------------------------------------------------------------------
# Shape error (silhouette mismatch)
# ---------------------------------------------------------------------------

def compute_shape_error(
    target: ViewImage,
    output: ViewImage,
) -> float:
    """Compute silhouette shape error between target and output.

    Metric: |XOR(target_mask, output_mask)| / |union(target_mask, output_mask)|

    Parameters
    ----------
    target : ViewImage
        Target view.
    output : ViewImage
        Output view.

    Returns
    -------
    float
        Shape error in [0, 1]. 0 = perfect match, 1 = no overlap.
        Returns 0.0 if both masks are empty.
    """
    t_mask = target.mask
    o_mask = output.mask

    # Resize if needed
    if t_mask.shape != o_mask.shape:
        o_mask = _resize_mask(o_mask, t_mask.shape)

    xor_mask = t_mask ^ o_mask
    union_mask = t_mask | o_mask

    n_union = int(union_mask.sum())
    if n_union == 0:
        return 0.0

    return float(xor_mask.sum()) / n_union


# ---------------------------------------------------------------------------
# Feature survival (delegates to features module)
# ---------------------------------------------------------------------------

def compute_feature_survival(
    target: ViewImage,
    output: ViewImage,
    palette_rgb: np.ndarray,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
) -> FeatureScore:
    """Compute feature survival score between target and output views.

    Extracts palette-space boundary features from both views and compares
    them for coverage, connectivity, and thickness preservation.

    Parameters
    ----------
    target : ViewImage
        Target view (should be palette-quantized or raw RGB).
    output : ViewImage
        LEGO output view.
    palette_rgb : np.ndarray
        (N, 3) float64 palette RGB values.
    cover_threshold : float
        Minimum coverage to pass.
    thin_threshold : float
        Maximum thin_fail to pass.

    Returns
    -------
    FeatureScore
    """
    # Build palette index images
    t_idx = build_palette_index_image(target.color, palette_rgb)
    o_idx = build_palette_index_image(output.color, palette_rgb)

    # Extract features
    t_features = extract_features(t_idx, target.mask)
    o_features = extract_features(o_idx, output.mask)

    return compute_feature_score(
        t_features, o_features,
        target.mask, output.mask,
        cover_threshold=cover_threshold,
        thin_threshold=thin_threshold,
    )


# ---------------------------------------------------------------------------
# Aggregate metrics across views
# ---------------------------------------------------------------------------

def compute_all_metrics(
    target_views: dict[ViewDirection, ViewImage],
    output_views: dict[ViewDirection, ViewImage],
    palette_rgb: np.ndarray,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
) -> AggregateMetrics:
    """Compute all three metrics for each view and aggregate.

    Parameters
    ----------
    target_views : dict
        Target views keyed by direction.
    output_views : dict
        Output views keyed by direction.
    palette_rgb : np.ndarray
        (N, 3) palette RGB values.
    cover_threshold : float
        Feature coverage threshold.
    thin_threshold : float
        Feature thin-fail threshold.

    Returns
    -------
    AggregateMetrics
    """
    common_views = set(target_views.keys()) & set(output_views.keys())
    if not common_views:
        return AggregateMetrics()

    per_view: dict[ViewDirection, ViewMetrics] = {}
    total_color = 0.0
    total_shape = 0.0
    total_coverage = 0.0
    total_thin_fail = 0.0
    total_feat_score = 0.0
    all_pass = True

    for direction in sorted(common_views, key=lambda d: d.value):
        t_view = target_views[direction]
        o_view = output_views[direction]

        color_err = compute_color_error_fast(t_view, o_view)
        shape_err = compute_shape_error(t_view, o_view)
        feat_score = compute_feature_survival(
            t_view, o_view, palette_rgb,
            cover_threshold, thin_threshold,
        )

        vm = ViewMetrics(
            direction=direction,
            color_error=color_err,
            shape_error=shape_err,
            feature_score=feat_score,
            n_target_pixels=int(t_view.mask.sum()),
            n_output_pixels=int(o_view.mask.sum()),
        )
        per_view[direction] = vm

        total_color += color_err
        total_shape += shape_err
        total_coverage += feat_score.coverage
        total_thin_fail += feat_score.thin_fail
        total_feat_score += feat_score.score
        if not feat_score.passes:
            all_pass = False

    n = len(per_view)
    return AggregateMetrics(
        per_view=per_view,
        mean_color_error=total_color / n,
        mean_shape_error=total_shape / n,
        mean_feature_coverage=total_coverage / n,
        mean_feature_thin_fail=total_thin_fail / n,
        mean_feature_score=total_feat_score / n,
        all_features_pass=all_pass,
        n_views=n,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _align_views(
    target: ViewImage,
    output: ViewImage,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align target and output views to the same resolution.

    Returns (target_color, output_color, shared_mask).
    """
    t_color = target.color
    o_color = output.color
    t_mask = target.mask
    o_mask = output.mask

    if t_color.shape[:2] != o_color.shape[:2]:
        # Resize output to match target
        o_color = _resize_color(o_color, t_color.shape[:2])
        o_mask = _resize_mask(o_mask, t_mask.shape)

    shared_mask = t_mask & o_mask
    return t_color, o_color, shared_mask


def _resize_color(
    image: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Resize a color image to target shape using nearest-neighbor."""
    src_h, src_w = image.shape[:2]
    dst_h, dst_w = target_shape

    if src_h == dst_h and src_w == dst_w:
        return image.copy()

    result = np.zeros((dst_h, dst_w, 3), dtype=image.dtype)
    for r in range(dst_h):
        for c in range(dst_w):
            sr = min(r * src_h // dst_h, src_h - 1)
            sc = min(c * src_w // dst_w, src_w - 1)
            result[r, c] = image[sr, sc]

    return result


def _resize_mask(
    mask: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Resize a boolean mask to target shape (True if any source pixel True)."""
    src_h, src_w = mask.shape
    dst_h, dst_w = target_shape

    if src_h == dst_h and src_w == dst_w:
        return mask.copy()

    result = np.zeros((dst_h, dst_w), dtype=bool)
    for r in range(dst_h):
        for c in range(dst_w):
            r0 = r * src_h // dst_h
            r1 = min((r + 1) * src_h // dst_h, src_h)
            c0 = c * src_w // dst_w
            c1 = min((c + 1) * src_w // dst_w, src_w)
            if r1 > r0 and c1 > c0:
                result[r, c] = np.any(mask[r0:r1, c0:c1])

    return result


def _batch_rgb_to_lab(pixels: np.ndarray) -> np.ndarray:
    """Vectorized approximate RGB -> CIE Lab conversion.

    Parameters
    ----------
    pixels : np.ndarray
        (N, 3) float64 RGB values in [0, 255].

    Returns
    -------
    np.ndarray
        (N, 3) float64 Lab values.
    """
    # sRGB to linear
    c = pixels / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    r, g, b = linear[:, 0], linear[:, 1], linear[:, 2]

    # Linear RGB to XYZ (D65)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # XYZ to Lab (D65 white point)
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, t ** (1.0 / 3.0), 7.787 * t + 16.0 / 116.0)

    fx = f(x / xn)
    fy = f(y / yn)
    fz = f(z / zn)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)

    return np.stack([L, a, b_val], axis=1)

