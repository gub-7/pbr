"""Feature-rich multiresolution voxel representation.

**Phase 1 (TDD Tasks 1.7-1.8)**: Implements FeatureVoxelGrid with:
- Signed distance field (SDF)
- Boundary detection
- Surface normals (from SDF gradient)
- Curvature (from SDF Laplacian)
- Thickness (structural depth)
- Connected components
- Symmetry detection
- Build accessibility
- Voxel importance weights

From TDD §6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.ndimage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FeatureVoxelGrid:
    """Feature-rich voxel representation at a single resolution level.

    From TDD §6.2.
    """
    # Core occupancy
    occupancy: np.ndarray          # bool [X, Y, Z]

    # Signed distance field (negative inside, positive outside)
    sdf: np.ndarray                # float32 [X, Y, Z]

    # Boundary / visible surface
    boundary_mask: np.ndarray      # bool [X, Y, Z] — True for surface voxels

    # Surface normals (estimated from SDF gradient)
    surface_normals: np.ndarray    # float32 [X, Y, Z, 3] — unit normal at boundary

    # Curvature / cornerness proxy
    curvature: np.ndarray          # float32 [X, Y, Z] — mean curvature magnitude

    # Thickness / structural depth from exterior
    thickness: np.ndarray          # int32 [X, Y, Z] — min distance to exterior

    # Connected component labels
    component_labels: np.ndarray   # int32 [X, Y, Z]
    n_components: int

    # Symmetry confidence per voxel
    symmetry_score: np.ndarray     # float32 [X, Y, Z]

    # Build accessibility (can a hand reach this voxel from above/sides?)
    accessibility: np.ndarray      # float32 [X, Y, Z] — 0=trapped, 1=fully accessible

    # Voxel importance weight (for objective function)
    weight: np.ndarray             # float32 [X, Y, Z]

    # Grid metadata
    shape: tuple[int, int, int]
    stud_pitch_mm: float
    plate_height_mm: float
    level: int                     # resolution level (0=finest)


# ---------------------------------------------------------------------------
# SDF Computation (TDD §6.4.1)
# ---------------------------------------------------------------------------

def compute_sdf(occupancy: np.ndarray) -> np.ndarray:
    """Compute signed distance field from binary occupancy.

    Algorithm from TDD §6.4.1:
    - Negative inside the object
    - Positive outside
    - Zero at the boundary

    Uses Euclidean distance transform.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]

    Returns
    -------
    np.ndarray
        Signed distance field [X, Y, Z], float32
    """
    # Distance from each occupied voxel to nearest unoccupied
    dist_inside = scipy.ndimage.distance_transform_edt(occupancy)
    
    # Distance from each unoccupied voxel to nearest occupied
    dist_outside = scipy.ndimage.distance_transform_edt(~occupancy)
    
    # SDF: negative inside, positive outside
    sdf = dist_outside.astype(np.float32) - dist_inside.astype(np.float32)
    
    return sdf


# ---------------------------------------------------------------------------
# Boundary Detection (TDD §6.4.2)
# ---------------------------------------------------------------------------

def compute_boundary_mask(occupancy: np.ndarray) -> np.ndarray:
    """Identify surface/boundary voxels.

    A voxel is a boundary voxel if it is occupied and has at least one
    6-connected unoccupied neighbor.

    Algorithm from TDD §6.4.2.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]

    Returns
    -------
    np.ndarray
        Boundary mask [X, Y, Z], bool
    """
    # Erode by 1 voxel (6-connected)
    structure = np.array([
        [[0, 0, 0],
         [0, 1, 0],
         [0, 0, 0]],
        [[0, 1, 0],
         [1, 1, 1],
         [0, 1, 0]],
        [[0, 0, 0],
         [0, 1, 0],
         [0, 0, 0]]
    ], dtype=bool)
    
    eroded = scipy.ndimage.binary_erosion(occupancy, structure=structure)
    
    # Boundary = occupied AND NOT eroded
    return occupancy & ~eroded


# ---------------------------------------------------------------------------
# Surface Normals (TDD §6.4.3)
# ---------------------------------------------------------------------------

def compute_surface_normals(sdf: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """Estimate surface normals from SDF gradient at boundary voxels.

    Algorithm from TDD §6.4.3:
    n(x) = ∇d(x) / ||∇d(x)||

    Parameters
    ----------
    sdf : np.ndarray
        Signed distance field [X, Y, Z]
    boundary_mask : np.ndarray
        Boundary voxel mask [X, Y, Z]

    Returns
    -------
    np.ndarray
        Surface normals [X, Y, Z, 3], float32
    """
    # Compute gradient using central differences
    gx = np.gradient(sdf, axis=0)
    gy = np.gradient(sdf, axis=1)
    gz = np.gradient(sdf, axis=2)

    normals = np.stack([gx, gy, gz], axis=-1)  # [X, Y, Z, 3]

    # Normalize at boundary voxels
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normals = normals / norms

    # Zero out non-boundary voxels
    normals[~boundary_mask] = 0.0
    
    return normals.astype(np.float32)


# ---------------------------------------------------------------------------
# Curvature (TDD §6.4.4)
# ---------------------------------------------------------------------------

def compute_curvature(sdf: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """Approximate mean curvature from SDF Laplacian at boundary.

    Algorithm from TDD §6.4.4:
    H ≈ ∇²d / 2  (at the zero level set where ||∇d|| ≈ 1)

    Parameters
    ----------
    sdf : np.ndarray
        Signed distance field [X, Y, Z]
    boundary_mask : np.ndarray
        Boundary voxel mask [X, Y, Z]

    Returns
    -------
    np.ndarray
        Curvature magnitude [X, Y, Z], float32
    """
    # Laplacian = sum of second derivatives
    laplacian = scipy.ndimage.laplace(sdf)

    # Curvature magnitude (meaningful only at boundary)
    curvature = np.abs(laplacian).astype(np.float32)
    curvature[~boundary_mask] = 0.0
    
    return curvature


# ---------------------------------------------------------------------------
# Thickness (TDD §6.4.5)
# ---------------------------------------------------------------------------

def compute_thickness(occupancy: np.ndarray) -> np.ndarray:
    """Distance from each occupied voxel to nearest exterior.

    Algorithm from TDD §6.4.5.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]

    Returns
    -------
    np.ndarray
        Thickness [X, Y, Z], int32
    """
    dist = scipy.ndimage.distance_transform_edt(occupancy)
    return dist.astype(np.int32)


# ---------------------------------------------------------------------------
# Symmetry Detection (TDD §6.4.6)
# ---------------------------------------------------------------------------

def detect_symmetry(occupancy: np.ndarray) -> tuple[np.ndarray, float]:
    """Detect dominant bilateral symmetry plane.

    Algorithm from TDD §6.4.6:
    1. PCA on occupied voxel coordinates
    2. Test each principal axis as symmetry plane
    3. Reflect all voxels, count matches
    4. Return best plane + confidence

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]

    Returns
    -------
    tuple[np.ndarray, float]
        (plane_normal, confidence)
        - plane_normal: unit normal of best symmetry plane [3]
        - confidence: 0.0–1.0 symmetry confidence
    """
    # Get occupied voxel coordinates
    coords = np.argwhere(occupancy).astype(np.float64)  # [N, 3]
    
    if len(coords) == 0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    
    centroid = coords.mean(axis=0)
    centered = coords - centroid

    # PCA: eigenvectors of covariance matrix
    cov = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Test each principal axis as a potential symmetry plane
    best_confidence = 0.0
    best_normal = eigenvectors[:, 0]

    for i in range(3):
        normal = eigenvectors[:, i]
        # Reflect all voxels across the plane through centroid
        reflected = centered - 2 * np.outer(centered @ normal, normal)
        reflected_coords = np.round(reflected + centroid).astype(int)

        # Count how many reflected voxels are also occupied
        n_matched = 0
        for rc in reflected_coords:
            if (0 <= rc[0] < occupancy.shape[0] and
                0 <= rc[1] < occupancy.shape[1] and
                0 <= rc[2] < occupancy.shape[2] and
                occupancy[rc[0], rc[1], rc[2]]):
                n_matched += 1

        confidence = n_matched / len(coords)
        if confidence > best_confidence:
            best_confidence = confidence
            best_normal = normal

    return best_normal, best_confidence


def compute_per_voxel_symmetry(
    occupancy: np.ndarray,
    symmetry_plane_normal: np.ndarray,
    symmetry_confidence: float,
) -> np.ndarray:
    """Compute per-voxel symmetry score.

    Voxels near the symmetry plane and on symmetric features get high scores.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]
    symmetry_plane_normal : np.ndarray
        Symmetry plane normal [3]
    symmetry_confidence : float
        Global symmetry confidence

    Returns
    -------
    np.ndarray
        Per-voxel symmetry score [X, Y, Z], float32
    """
    if symmetry_confidence < 0.3:
        # Low global symmetry, all voxels get 0
        return np.zeros(occupancy.shape, dtype=np.float32)
    
    # Get occupied voxel coordinates
    coords = np.argwhere(occupancy).astype(np.float64)
    centroid = coords.mean(axis=0) if len(coords) > 0 else np.array([0.0, 0.0, 0.0])
    
    # Compute distance to symmetry plane for each voxel
    symmetry_score = np.zeros(occupancy.shape, dtype=np.float32)
    
    for coord in coords:
        # Distance to plane through centroid with normal symmetry_plane_normal
        dist_to_plane = abs(np.dot(coord - centroid, symmetry_plane_normal))
        
        # Score: high near plane (dist < 2), decays with distance
        score = symmetry_confidence * np.exp(-dist_to_plane / 5.0)
        symmetry_score[tuple(coord.astype(int))] = score
    
    return symmetry_score


# ---------------------------------------------------------------------------
# Accessibility (TDD §6.4.7)
# ---------------------------------------------------------------------------

def compute_accessibility(occupancy: np.ndarray) -> np.ndarray:
    """Compute build accessibility score for each voxel.

    A voxel is accessible if there exists a clear path from outside
    the model to that voxel's neighborhood, primarily from above (z+)
    or from the sides.

    Algorithm from TDD §6.4.7.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]

    Returns
    -------
    np.ndarray
        Accessibility [X, Y, Z], float32 (0=trapped, 1=fully accessible)
    """
    X, Y, Z = occupancy.shape
    accessibility = np.zeros_like(occupancy, dtype=np.float32)

    for x in range(X):
        for y in range(Y):
            if not occupancy[x, y, :].any():
                continue
            # For each occupied column, check accessibility from above
            for z in range(Z - 1, -1, -1):
                if not occupancy[x, y, z]:
                    continue
                # Count clear directions (above, 4 sides)
                clear_dirs = 0
                # Above
                if z == Z - 1 or not occupancy[x, y, z + 1]:
                    clear_dirs += 2  # above is most important
                # Sides
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < X and 0 <= ny < Y) or not occupancy[nx, ny, z]:
                        clear_dirs += 1
                accessibility[x, y, z] = clear_dirs / 6.0

    return accessibility


# ---------------------------------------------------------------------------
# Voxel Importance Weights (TDD §6.4.8)
# ---------------------------------------------------------------------------

def compute_voxel_weights(
    grid: FeatureVoxelGrid,
    lambda_boundary: float = 3.0,
    lambda_curvature: float = 2.0,
    lambda_saliency: float = 1.5,
) -> np.ndarray:
    """Compute per-voxel importance weight for the objective function.

    Algorithm from TDD §6.4.8:
    w(v) = 1 + λ_b · 1[v ∈ ∂V] + λ_κ · κ(v) + λ_s · σ(v)

    Parameters
    ----------
    grid : FeatureVoxelGrid
        Feature grid with all computed features
    lambda_boundary : float
        Boundary weight multiplier
    lambda_curvature : float
        Curvature weight multiplier
    lambda_saliency : float
        Symmetry/saliency weight multiplier

    Returns
    -------
    np.ndarray
        Voxel weights [X, Y, Z], float32
    """
    w = np.ones_like(grid.occupancy, dtype=np.float32)
    w += lambda_boundary * grid.boundary_mask.astype(np.float32)

    # Normalize curvature to [0, 1]
    kmax = grid.curvature.max()
    if kmax > 0:
        w += lambda_curvature * (grid.curvature / kmax)

    w += lambda_saliency * grid.symmetry_score

    return w


# ---------------------------------------------------------------------------
# Main Feature Grid Construction
# ---------------------------------------------------------------------------

def compute_feature_grid(
    occupancy: np.ndarray,
    stud_pitch_mm: float = 8.0,
    plate_height_mm: float = 3.2,
    level: int = 0,
) -> FeatureVoxelGrid:
    """Compute all feature fields from binary occupancy.

    This is the main entry point for feature grid construction.

    Algorithm from TDD §6.8.

    Parameters
    ----------
    occupancy : np.ndarray
        Binary occupancy grid [X, Y, Z]
    stud_pitch_mm : float
        Physical stud pitch in mm
    plate_height_mm : float
        Physical plate height in mm
    level : int
        Resolution level (0=finest)

    Returns
    -------
    FeatureVoxelGrid
        Complete feature grid with all computed features
    """
    logger.info(f"Computing feature grid at level {level}, shape {occupancy.shape}")
    
    # SDF
    logger.debug("  Computing SDF...")
    sdf = compute_sdf(occupancy)

    # Boundary
    logger.debug("  Computing boundary...")
    boundary_mask = compute_boundary_mask(occupancy)

    # Surface normals from SDF gradient
    logger.debug("  Computing surface normals...")
    surface_normals = compute_surface_normals(sdf, boundary_mask)

    # Curvature from SDF Laplacian
    logger.debug("  Computing curvature...")
    curvature = compute_curvature(sdf, boundary_mask)

    # Thickness (distance to exterior)
    logger.debug("  Computing thickness...")
    thickness = compute_thickness(occupancy)

    # Connected components
    logger.debug("  Computing connected components...")
    component_labels, n_components = scipy.ndimage.label(occupancy)

    # Symmetry
    logger.debug("  Detecting symmetry...")
    symmetry_plane, symmetry_confidence = detect_symmetry(occupancy)
    symmetry_score = compute_per_voxel_symmetry(occupancy, symmetry_plane, symmetry_confidence)
    logger.debug(f"  Symmetry confidence: {symmetry_confidence:.3f}")

    # Accessibility
    logger.debug("  Computing accessibility...")
    accessibility = compute_accessibility(occupancy)

    # Build temporary grid for weight computation
    temp_grid = FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=sdf,
        boundary_mask=boundary_mask,
        surface_normals=surface_normals,
        curvature=curvature,
        thickness=thickness,
        component_labels=component_labels,
        n_components=n_components,
        symmetry_score=symmetry_score,
        accessibility=accessibility,
        weight=np.ones_like(occupancy, dtype=np.float32),  # placeholder
        shape=occupancy.shape,
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        level=level,
    )

    # Importance weight
    logger.debug("  Computing voxel weights...")
    weight = compute_voxel_weights(temp_grid)

    logger.info(f"Feature grid complete: {n_components} components, "
                f"{boundary_mask.sum()} boundary voxels")

    return FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=sdf,
        boundary_mask=boundary_mask,
        surface_normals=surface_normals,
        curvature=curvature,
        thickness=thickness,
        component_labels=component_labels,
        n_components=n_components,
        symmetry_score=symmetry_score,
        accessibility=accessibility,
        weight=weight,
        shape=occupancy.shape,
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        level=level,
    )

