"""Resolution selection: sweep candidates, evaluate metrics, pick N.

Searches candidate stud resolutions to find the best trade-off between
fidelity (shape, color, features) and build cost (part count, time).

Three selection modes:
- **N_min**: smallest N where feature survival passes and errors are acceptable
- **N_opt**: elbow / diminishing-returns optimum
- **N_max**: budget-capped maximum

The sweep can run in full (evaluate every candidate) or smart (quick
pre-pass to estimate feature-driven N, then evaluate a narrow band).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from rubric.analysis.features import (
    FeatureMap,
    build_palette_index_image,
    estimate_min_feature_resolution,
    extract_features,
)
from rubric.analysis.metrics import (
    AggregateMetrics,
    compute_all_metrics,
)
from rubric.render.views import (
    ViewDirection,
    ViewImage,
    render_grid_view,
    render_grid_views,
    render_mesh_views,
    build_color_grid,
    ALL_VIEWS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CandidateResult:
    """Evaluation result for one resolution candidate."""

    n_studs: int
    grid_dims: tuple[int, int, int]  # (nx, ny, nz)
    n_occupied: int
    n_parts: int
    metrics: AggregateMetrics
    elapsed_s: float
    passes_features: bool

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "n_studs": self.n_studs,
            "grid_dims": list(self.grid_dims),
            "n_occupied": self.n_occupied,
            "n_parts": self.n_parts,
            "elapsed_s": round(self.elapsed_s, 3),
            "passes_features": self.passes_features,
            "metrics": self.metrics.to_dict(),
        }


@dataclass
class SweepResult:
    """Result of a full resolution sweep."""

    candidates: list[CandidateResult] = field(default_factory=list)
    n_min: int | None = None  # smallest passing N
    n_opt: int | None = None  # elbow / diminishing returns
    n_max: int | None = None  # largest evaluated N
    total_elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "n_min": self.n_min,
            "n_opt": self.n_opt,
            "n_max": self.n_max,
            "total_elapsed_s": round(self.total_elapsed_s, 3),
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def save_json(self, path: str | Path) -> Path:
        """Write sweep results to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

# Default geometric progression of candidate resolutions
DEFAULT_CANDIDATES = [8, 12, 16, 24, 32, 48, 64]


def generate_candidates(
    explicit: list[int] | None = None,
    sweep_min: int = 8,
    sweep_max: int = 64,
    sweep_steps: int = 7,
    feature_estimate: int | None = None,
    max_studs: int = 200,
) -> list[int]:
    """Generate a sorted list of candidate stud resolutions.

    Parameters
    ----------
    explicit : list[int] or None
        If provided, use these exact values (after clamping).
    sweep_min, sweep_max, sweep_steps : int
        Generate log-spaced candidates between min and max.
    feature_estimate : int or None
        If provided, include this value and its neighbors.
    max_studs : int
        Hard upper limit.

    Returns
    -------
    list[int]
        Sorted, deduplicated candidate N values.
    """
    if explicit is not None:
        candidates = set(explicit)
    else:
        # Log-spaced progression
        log_vals = np.logspace(
            np.log10(sweep_min),
            np.log10(sweep_max),
            sweep_steps,
        )
        candidates = set(int(round(v)) for v in log_vals)

    # Add feature-driven estimate and neighbors
    if feature_estimate is not None:
        candidates.add(feature_estimate)
        # Add neighbors: ±20%
        candidates.add(max(sweep_min, int(feature_estimate * 0.8)))
        candidates.add(min(max_studs, int(feature_estimate * 1.2)))

    # Clamp and sort
    candidates = {max(4, min(max_studs, n)) for n in candidates}
    return sorted(candidates)


# ---------------------------------------------------------------------------
# Single candidate evaluation
# ---------------------------------------------------------------------------

def evaluate_candidate(
    n_studs: int,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_bounds_min: np.ndarray,
    mesh_bounds_max: np.ndarray,
    stud_pitch_mm: float,
    plate_height_mm: float,
    palette_rgb: np.ndarray,
    target_views: dict[ViewDirection, ViewImage],
    views: list[ViewDirection] | None = None,
    mesh_uv: Optional[np.ndarray] = None,
    texture_image: Optional[np.ndarray] = None,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
) -> CandidateResult:
    """Evaluate one resolution candidate through the full pipeline.

    Runs: scale → voxelize → pack → color → render → metrics.

    Parameters
    ----------
    n_studs : int
        Target stud resolution (longest dimension).
    mesh_vertices, mesh_faces : np.ndarray
        Original mesh geometry.
    mesh_bounds_min, mesh_bounds_max : np.ndarray
        Original mesh bounds.
    stud_pitch_mm : float
        Stud pitch in mm.
    plate_height_mm : float
        Plate height in mm.
    palette_rgb : np.ndarray
        (N, 3) palette RGB values.
    target_views : dict
        Pre-rendered target views for comparison.
    views : list or None
        Which views to evaluate.
    mesh_uv, texture_image : optional
        Texture data.
    cover_threshold, thin_threshold : float
        Feature survival thresholds.

    Returns
    -------
    CandidateResult
    """
    from rubric.io.mesh_load import MeshData, center_and_scale
    from rubric.grid.sdf_voxelizer import voxelize
    from rubric.pack.pack_1x1 import pack_1x1
    from rubric.catalog.catalog import Catalog

    if views is None:
        views = ALL_VIEWS

    t0 = time.perf_counter()

    # Build MeshData from arrays
    mesh = MeshData(
        vertices=mesh_vertices.copy(),
        faces=mesh_faces.copy(),
        face_normals=np.zeros((len(mesh_faces), 3)),  # will be recomputed
        uv=mesh_uv.copy() if mesh_uv is not None else None,
        texture_image=texture_image.copy() if texture_image is not None else None,
        bounds_min=mesh_bounds_min.copy(),
        bounds_max=mesh_bounds_max.copy(),
    )

    # Scale to target size
    scaled_mesh, scale_info = center_and_scale(
        mesh, n_studs, stud_pitch_mm, plate_height_mm,
    )

    grid_x, grid_y = scale_info["grid_dims_studs"]
    grid_z = scale_info["grid_dim_plates"]

    # Voxelize
    vox = voxelize(
        scaled_mesh,
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        grid_dims=(grid_x, grid_y, grid_z),
    )

    n_occupied = vox.n_occupied
    if n_occupied == 0:
        elapsed = time.perf_counter() - t0
        empty_metrics = AggregateMetrics()
        return CandidateResult(
            n_studs=n_studs,
            grid_dims=(grid_x, grid_y, grid_z),
            n_occupied=0,
            n_parts=0,
            metrics=empty_metrics,
            elapsed_s=elapsed,
            passes_features=False,
        )

    # Render grid views (uniform color for now — no packing needed for shape/feature metrics)
    default_color = (163, 162, 164)
    output_views = render_grid_views(
        vox.occupancy,
        color_grid=None,
        views=views,
        default_color=default_color,
    )

    # Compute metrics
    metrics = compute_all_metrics(
        target_views, output_views, palette_rgb,
        cover_threshold=cover_threshold,
        thin_threshold=thin_threshold,
    )

    # Estimate part count from occupancy (without full packing)
    # Rough estimate: n_bricks ≈ n_occupied / 3, n_plates = remainder
    n_parts_est = (n_occupied // 3) + (n_occupied % 3)

    elapsed = time.perf_counter() - t0

    return CandidateResult(
        n_studs=n_studs,
        grid_dims=(grid_x, grid_y, grid_z),
        n_occupied=n_occupied,
        n_parts=n_parts_est,
        metrics=metrics,
        elapsed_s=elapsed,
        passes_features=metrics.all_features_pass,
    )


# ---------------------------------------------------------------------------
# Resolution sweep
# ---------------------------------------------------------------------------

def sweep_resolutions(
    candidates: list[int],
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_bounds_min: np.ndarray,
    mesh_bounds_max: np.ndarray,
    stud_pitch_mm: float,
    plate_height_mm: float,
    palette_rgb: np.ndarray,
    views: list[ViewDirection] | None = None,
    mesh_uv: Optional[np.ndarray] = None,
    texture_image: Optional[np.ndarray] = None,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
    max_parts: int | None = None,
    max_runtime_s: float | None = None,
) -> SweepResult:
    """Sweep multiple resolution candidates and select best.

    Parameters
    ----------
    candidates : list[int]
        Sorted candidate N values.
    mesh_vertices, mesh_faces : np.ndarray
        Mesh geometry.
    mesh_bounds_min, mesh_bounds_max : np.ndarray
        Mesh bounds.
    stud_pitch_mm, plate_height_mm : float
        Grid spacing.
    palette_rgb : np.ndarray
        Palette colors.
    views : list or None
        Views to evaluate.
    mesh_uv, texture_image : optional
        Texture data.
    cover_threshold, thin_threshold : float
        Feature thresholds.
    max_parts : int or None
        Part count budget.
    max_runtime_s : float or None
        Total runtime budget in seconds.

    Returns
    -------
    SweepResult
    """
    if views is None:
        views = ALL_VIEWS

    t_total = time.perf_counter()

    # Pre-render target views at high resolution (use largest candidate)
    max_n = max(candidates) if candidates else 32
    target_res = min(max_n * 2, 128)  # render target at 2x for feature detection

    logger.info("Rendering target views at resolution %d", target_res)
    target_views = render_mesh_views(
        mesh_vertices, mesh_faces,
        mesh_bounds_min, mesh_bounds_max,
        resolution=target_res,
        views=views,
        mesh_uv=mesh_uv,
        texture_image=texture_image,
    )

    results: list[CandidateResult] = []

    for n in candidates:
        if max_runtime_s is not None:
            elapsed_total = time.perf_counter() - t_total
            if elapsed_total > max_runtime_s:
                logger.warning("Runtime budget exhausted at N=%d", n)
                break

        logger.info("Evaluating candidate N=%d", n)
        result = evaluate_candidate(
            n,
            mesh_vertices, mesh_faces,
            mesh_bounds_min, mesh_bounds_max,
            stud_pitch_mm, plate_height_mm,
            palette_rgb,
            target_views,
            views=views,
            mesh_uv=mesh_uv,
            texture_image=texture_image,
            cover_threshold=cover_threshold,
            thin_threshold=thin_threshold,
        )

        # Check part budget
        if max_parts is not None and result.n_parts > max_parts:
            logger.info("N=%d exceeds part budget (%d > %d)", n, result.n_parts, max_parts)
            # Still record it but mark as over budget
            results.append(result)
            break

        results.append(result)
        logger.info(
            "N=%d: shape=%.3f color=%.3f feat_pass=%s parts=%d (%.1fs)",
            n, result.metrics.mean_shape_error, result.metrics.mean_color_error,
            result.passes_features, result.n_parts, result.elapsed_s,
        )

    total_elapsed = time.perf_counter() - t_total

    # Select N_min, N_opt, N_max
    n_min = _select_n_min(results)
    n_opt = _select_n_opt(results)
    n_max = _select_n_max(results, max_parts)

    return SweepResult(
        candidates=results,
        n_min=n_min,
        n_opt=n_opt,
        n_max=n_max,
        total_elapsed_s=total_elapsed,
    )


# ---------------------------------------------------------------------------
# N selection strategies
# ---------------------------------------------------------------------------

def _select_n_min(results: list[CandidateResult]) -> int | None:
    """Select smallest N where features pass."""
    for r in results:
        if r.passes_features and r.n_occupied > 0:
            return r.n_studs
    # If none pass, return smallest with occupied voxels
    for r in results:
        if r.n_occupied > 0:
            return r.n_studs
    return None


def _select_n_opt(results: list[CandidateResult]) -> int | None:
    """Select optimal N at the elbow of diminishing returns.

    Uses the combined metric: lower shape_error + lower color_error.
    Finds the point where increasing N gives < 10% improvement.
    """
    valid = [r for r in results if r.n_occupied > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0].n_studs

    # Compute combined error for each candidate
    errors = []
    for r in valid:
        combined = r.metrics.mean_shape_error + r.metrics.mean_color_error / 100.0
        errors.append((r.n_studs, combined, r))

    # Find elbow: where improvement drops below 10%
    best_n = errors[0][0]
    prev_error = errors[0][1]

    for i in range(1, len(errors)):
        n, err, r = errors[i]
        if prev_error > 0:
            improvement = (prev_error - err) / prev_error
        else:
            improvement = 0.0

        best_n = n

        if improvement < 0.10 and r.passes_features:
            # Diminishing returns — use previous or current
            break

        prev_error = err

    return best_n


def _select_n_max(
    results: list[CandidateResult],
    max_parts: int | None = None,
) -> int | None:
    """Select largest N within budget."""
    valid = [r for r in results if r.n_occupied > 0]
    if not valid:
        return None

    if max_parts is not None:
        within_budget = [r for r in valid if r.n_parts <= max_parts]
        if within_budget:
            return within_budget[-1].n_studs

    return valid[-1].n_studs


# ---------------------------------------------------------------------------
# Smart auto-resolution (quick pre-pass)
# ---------------------------------------------------------------------------

def auto_select_resolution(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_bounds_min: np.ndarray,
    mesh_bounds_max: np.ndarray,
    stud_pitch_mm: float,
    plate_height_mm: float,
    palette_rgb: np.ndarray,
    target: str = "opt",
    views: list[ViewDirection] | None = None,
    mesh_uv: Optional[np.ndarray] = None,
    texture_image: Optional[np.ndarray] = None,
    max_studs: int = 200,
    max_parts: int | None = None,
    cover_threshold: float = 0.85,
    thin_threshold: float = 0.05,
) -> tuple[int, SweepResult]:
    """Automatically select the best resolution.

    Performs a quick pre-pass to estimate feature-driven N, then evaluates
    a small set of candidates around it.

    Parameters
    ----------
    target : str
        Selection mode: "min", "opt", or "max".
    (other params as in sweep_resolutions)

    Returns
    -------
    (selected_n, sweep_result)
    """
    if views is None:
        views = ALL_VIEWS

    # Quick pre-pass: render at moderate resolution, estimate feature-driven N
    prepass_res = 64
    target_views = render_mesh_views(
        mesh_vertices, mesh_faces,
        mesh_bounds_min, mesh_bounds_max,
        resolution=prepass_res,
        views=views,
        mesh_uv=mesh_uv,
        texture_image=texture_image,
    )

    # Estimate feature-driven minimum N from each view
    feature_n_estimates = []
    for direction, view in target_views.items():
        if not np.any(view.mask):
            continue
        p_idx = build_palette_index_image(view.color, palette_rgb)
        fm = extract_features(p_idx, view.mask)
        n_est = estimate_min_feature_resolution(fm, prepass_res)
        feature_n_estimates.append(n_est)

    feature_est = max(feature_n_estimates) if feature_n_estimates else None

    # Generate candidates around the estimate
    candidates = generate_candidates(
        feature_estimate=feature_est,
        max_studs=max_studs,
    )

    # Run sweep
    sweep = sweep_resolutions(
        candidates,
        mesh_vertices, mesh_faces,
        mesh_bounds_min, mesh_bounds_max,
        stud_pitch_mm, plate_height_mm,
        palette_rgb,
        views=views,
        mesh_uv=mesh_uv,
        texture_image=texture_image,
        cover_threshold=cover_threshold,
        thin_threshold=thin_threshold,
        max_parts=max_parts,
    )

    # Select based on target mode
    if target == "min":
        selected = sweep.n_min
    elif target == "max":
        selected = sweep.n_max
    else:
        selected = sweep.n_opt

    if selected is None:
        selected = 32  # fallback

    return selected, sweep

