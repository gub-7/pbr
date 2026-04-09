"""Feature detection: boundary maps, thickness analysis, connectivity.

Extracts "must-survive" features from palette-quantized view images.
Features are thin, high-contrast boundaries between palette regions
(e.g., black separator lines on a Rubik's cube) that must be preserved
during discretization to the LEGO grid.

All feature detection operates in **palette index space** — we only
preserve features that exist after quantization to the LEGO palette.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

try:
    from scipy import ndimage
except ImportError:
    ndimage = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FeatureMap:
    """Feature map extracted from a palette-quantized view image.

    Attributes
    ----------
    boundary : np.ndarray
        (H, W) bool — True at pixels whose 4-neighbors differ in palette index.
    thickness : np.ndarray
        (H, W) float — distance-transform-based boundary thickness estimate.
        Non-boundary pixels are 0; boundary pixels get the distance to the
        nearest non-boundary pixel (i.e., half-width of the boundary band).
    n_components : int
        Number of connected components in the boundary map.
    min_thickness : float
        5th-percentile thickness among boundary pixels (0 if no boundary).
    mean_thickness : float
        Mean thickness among boundary pixels (0 if no boundary).
    """
    boundary: np.ndarray
    thickness: np.ndarray
    n_components: int
    min_thickness: float
    mean_thickness: float


@dataclass
class FeatureScore:
    """Quantitative score for feature survival after discretization.

    Attributes
    ----------
    coverage : float
        Fraction of target boundary pixels that have a matching boundary
        pixel in the output (0..1, higher is better).
    cc_penalty : float
        Absolute difference in connected component count between target
        and output boundary maps, normalized (0..1, lower is better).
    thin_fail : float
        Fraction of target boundary pixels that map to < 1 cell thickness
        in the output (0..1, lower is better).
    score : float
        Combined score: w1*coverage - w2*cc_penalty - w3*thin_fail.
    passes : bool
        True if coverage >= cover_threshold and thin_fail <= thin_threshold.
    """
    coverage: float
    cc_penalty: float
    thin_fail: float
    score: float
    passes: bool


# ---------------------------------------------------------------------------
# Palette index image construction
# ---------------------------------------------------------------------------

def build_palette_index_image(
    color_image: np.ndarray,
    palette_rgb: np.ndarray,
) -> np.ndarray:
    """Map each pixel in a color image to its nearest palette index.

    Parameters
    ----------
    color_image : np.ndarray
        (H, W, 3) uint8 RGB image.
    palette_rgb : np.ndarray
        (N, 3) float64 palette RGB values.

    Returns
    -------
    np.ndarray
        (H, W) int32 palette index image.
    """
    h, w = color_image.shape[:2]
    flat = color_image.reshape(-1, 3).astype(np.float64)
    # Compute distances to all palette colors: (N_pixels, N_colors)
    diffs = flat[:, np.newaxis, :] - palette_rgb[np.newaxis, :, :]
    dists = np.sum(diffs ** 2, axis=2)
    indices = np.argmin(dists, axis=1)
    return indices.reshape(h, w).astype(np.int32)


# ---------------------------------------------------------------------------
# Boundary detection
# ---------------------------------------------------------------------------

def compute_boundary_map(
    palette_index_image: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute boundary map from a palette-index image.

    A pixel is a boundary pixel if any of its 4-connected neighbors has
    a different palette index.

    Parameters
    ----------
    palette_index_image : np.ndarray
        (H, W) int32 palette indices.
    mask : np.ndarray or None
        (H, W) bool — only consider pixels where mask is True.
        If None, all pixels are considered.

    Returns
    -------
    np.ndarray
        (H, W) bool boundary map.
    """
    h, w = palette_index_image.shape
    pimg = palette_index_image

    boundary = np.zeros((h, w), dtype=bool)

    # Check 4-connected neighbors
    # Right neighbor
    boundary[:, :-1] |= pimg[:, :-1] != pimg[:, 1:]
    boundary[:, 1:] |= pimg[:, :-1] != pimg[:, 1:]
    # Bottom neighbor
    boundary[:-1, :] |= pimg[:-1, :] != pimg[1:, :]
    boundary[1:, :] |= pimg[:-1, :] != pimg[1:, :]

    if mask is not None:
        boundary &= mask

    return boundary


# ---------------------------------------------------------------------------
# Boundary thickness (via distance transform)
# ---------------------------------------------------------------------------

def compute_boundary_thickness(boundary: np.ndarray) -> np.ndarray:
    """Estimate boundary band thickness using distance transform.

    For each boundary pixel, computes the distance to the nearest
    non-boundary pixel. This gives half the local width of the
    boundary band.

    Parameters
    ----------
    boundary : np.ndarray
        (H, W) bool boundary map.

    Returns
    -------
    np.ndarray
        (H, W) float64 thickness values. Non-boundary pixels are 0.
    """
    if ndimage is None:
        logger.warning("scipy not available; returning uniform thickness")
        return boundary.astype(np.float64)

    if not np.any(boundary):
        return np.zeros_like(boundary, dtype=np.float64)

    # Distance transform of the boundary region
    # edt of the inverse gives distance from boundary pixels to nearest non-boundary
    dist = ndimage.distance_transform_edt(boundary)
    return dist


# ---------------------------------------------------------------------------
# Connected components
# ---------------------------------------------------------------------------

def count_boundary_components(boundary: np.ndarray) -> int:
    """Count 4-connected components in a boundary map.

    Parameters
    ----------
    boundary : np.ndarray
        (H, W) bool.

    Returns
    -------
    int
        Number of connected components.
    """
    if ndimage is None:
        logger.warning("scipy not available; returning -1 for component count")
        return -1

    if not np.any(boundary):
        return 0

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)  # 4-connected
    _, n_components = ndimage.label(boundary, structure=struct)
    return int(n_components)


# ---------------------------------------------------------------------------
# Feature map extraction
# ---------------------------------------------------------------------------

def extract_features(
    palette_index_image: np.ndarray,
    mask: np.ndarray | None = None,
) -> FeatureMap:
    """Extract a complete feature map from a palette-index image.

    Parameters
    ----------
    palette_index_image : np.ndarray
        (H, W) int32 palette indices.
    mask : np.ndarray or None
        (H, W) bool visibility mask.

    Returns
    -------
    FeatureMap
    """
    boundary = compute_boundary_map(palette_index_image, mask)
    thickness = compute_boundary_thickness(boundary)
    n_components = count_boundary_components(boundary)

    boundary_pixels = boundary.sum()
    if boundary_pixels > 0:
        thickness_vals = thickness[boundary]
        min_thickness = float(np.percentile(thickness_vals, 5))
        mean_thickness = float(np.mean(thickness_vals))
    else:
        min_thickness = 0.0
        mean_thickness = 0.0

    return FeatureMap(
        boundary=boundary,
        thickness=thickness,
        n_components=n_components,
        min_thickness=min_thickness,
        mean_thickness=mean_thickness,
    )


# ---------------------------------------------------------------------------
# Feature survival scoring
# ---------------------------------------------------------------------------

def compute_feature_score(
    target_features: FeatureMap,
    output_features: FeatureMap,
    target_mask: np.ndarray | None = None,
    output_mask: np.ndarray | None = None,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
    w1: float = 1.0,
    w2: float = 0.3,
    w3: float = 0.5,
) -> FeatureScore:
    """Compute feature survival score between target and output.

    The target and output may have different resolutions. If so, the target
    boundary is downsampled to match the output resolution before comparison.

    Parameters
    ----------
    target_features : FeatureMap
        Features from the palette-quantized target view.
    output_features : FeatureMap
        Features from the LEGO output view.
    target_mask, output_mask : np.ndarray or None
        Visibility masks.
    cover_threshold : float
        Minimum coverage to pass (default 0.85).
    thin_threshold : float
        Maximum thin_fail to pass (default 0.05).
    w1, w2, w3 : float
        Weights for coverage, cc_penalty, thin_fail in combined score.

    Returns
    -------
    FeatureScore
    """
    t_boundary = target_features.boundary
    o_boundary = output_features.boundary

    # If different sizes, downsample target to output resolution
    if t_boundary.shape != o_boundary.shape:
        t_boundary = _downsample_boundary(t_boundary, o_boundary.shape)

    # Coverage: fraction of target boundary pixels that overlap output boundary
    # Dilate output boundary by 1 pixel to allow slight misalignment
    o_dilated = _dilate_boundary(o_boundary, radius=1)

    t_count = int(t_boundary.sum())
    if t_count == 0:
        # No features to preserve — trivially passes
        return FeatureScore(
            coverage=1.0, cc_penalty=0.0, thin_fail=0.0,
            score=1.0, passes=True,
        )

    overlap = int((t_boundary & o_dilated).sum())
    coverage = overlap / t_count

    # Connected component penalty
    t_cc = target_features.n_components
    o_cc = output_features.n_components
    if t_cc > 0:
        cc_penalty = min(1.0, abs(t_cc - o_cc) / max(t_cc, 1))
    else:
        cc_penalty = 0.0

    # Thin-fail: fraction of target boundary pixels that are in regions
    # thinner than 1 cell in the output
    # Use output thickness: boundary pixels with thickness < 0.5 are "too thin"
    if o_boundary.shape == target_features.boundary.shape:
        o_thickness = output_features.thickness
    else:
        # Resized — use output thickness directly
        o_thickness = output_features.thickness

    # Map target boundary pixels to output thickness
    thin_count = 0
    if t_boundary.shape == o_thickness.shape:
        # Check which target boundary pixels have thin output
        target_at_output = t_boundary & (o_thickness < 0.5)
        thin_count = int(target_at_output.sum())
    else:
        # Different resolutions — estimate
        thin_count = max(0, t_count - overlap)

    thin_fail = thin_count / t_count if t_count > 0 else 0.0

    score = w1 * coverage - w2 * cc_penalty - w3 * thin_fail
    passes = coverage >= cover_threshold and thin_fail <= thin_threshold

    return FeatureScore(
        coverage=coverage,
        cc_penalty=cc_penalty,
        thin_fail=thin_fail,
        score=score,
        passes=passes,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _downsample_boundary(
    boundary: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Downsample a boundary map to a target shape using max pooling.

    A target pixel is True if any source pixel in the corresponding
    region is True.
    """
    src_h, src_w = boundary.shape
    dst_h, dst_w = target_shape

    if src_h == dst_h and src_w == dst_w:
        return boundary.copy()

    result = np.zeros((dst_h, dst_w), dtype=bool)

    for r in range(dst_h):
        for c in range(dst_w):
            r0 = r * src_h // dst_h
            r1 = min((r + 1) * src_h // dst_h, src_h)
            c0 = c * src_w // dst_w
            c1 = min((c + 1) * src_w // dst_w, src_w)
            if r1 > r0 and c1 > c0:
                result[r, c] = np.any(boundary[r0:r1, c0:c1])

    return result


def _dilate_boundary(boundary: np.ndarray, radius: int = 1) -> np.ndarray:
    """Dilate a boundary map by the given radius (4-connected)."""
    if ndimage is None:
        return boundary.copy()

    if radius <= 0:
        return boundary.copy()

    struct = ndimage.generate_binary_structure(2, 1)  # 4-connected
    return ndimage.binary_dilation(
        boundary, structure=struct, iterations=radius,
    )


def estimate_min_feature_resolution(
    feature_map: FeatureMap,
    view_pixels: int,
) -> int:
    """Estimate the minimum stud resolution to preserve features.

    Uses the 5th-percentile boundary thickness to determine the minimum
    grid resolution where the thinnest features map to at least 1 cell.

    Parameters
    ----------
    feature_map : FeatureMap
        Extracted features from a high-res target view.
    view_pixels : int
        Number of pixels along the relevant dimension in the target view.

    Returns
    -------
    int
        Estimated minimum stud count. Returns 8 if no features found.
    """
    if feature_map.min_thickness < 0.5:
        # No meaningful features or very thin — default minimum
        return 8

    # The thinnest feature occupies min_thickness pixels in the view.
    # We need at least 1 stud for that feature.
    # So: N_studs >= view_pixels / min_thickness
    # But we want the feature to be at least 1 stud wide, so:
    # min_thickness_in_studs = min_thickness * N / view_pixels >= 1
    # => N >= view_pixels / min_thickness
    n_est = max(8, int(np.ceil(view_pixels / max(1.0, feature_map.min_thickness))))
    return n_est

