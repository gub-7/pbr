"""Multiresolution voxel hierarchy.

**Phase 1 (TDD Task 1.9)**: Implements coarse-to-fine voxel hierarchy
for scale search and macro-part placement.

From TDD §6.5.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.ndimage

from rubric.grid.feature_grid import FeatureVoxelGrid, compute_feature_grid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class VoxelHierarchy:
    """Coarse-to-fine voxel hierarchy.

    From TDD §6.3.
    """
    levels: list[FeatureVoxelGrid]  # level 0 = finest, level L = coarsest
    n_levels: int

    @property
    def finest(self) -> FeatureVoxelGrid:
        """Get the finest resolution level."""
        return self.levels[0]

    @property
    def coarsest(self) -> FeatureVoxelGrid:
        """Get the coarsest resolution level."""
        return self.levels[-1]
    
    def get_level(self, level: int) -> FeatureVoxelGrid:
        """Get a specific resolution level.

        Parameters
        ----------
        level : int
            Level index (0=finest, n_levels-1=coarsest)

        Returns
        -------
        FeatureVoxelGrid
            Feature grid at requested level
        """
        if not (0 <= level < self.n_levels):
            raise ValueError(f"Level {level} out of range [0, {self.n_levels-1}]")
        return self.levels[level]


# ---------------------------------------------------------------------------
# Hierarchy Construction
# ---------------------------------------------------------------------------

def build_voxel_hierarchy(
    finest_grid: FeatureVoxelGrid,
    n_levels: int = 3,
) -> VoxelHierarchy:
    """Build coarse-to-fine hierarchy by 2× downsampling.

    Algorithm from TDD §6.5:
    1. Start with finest grid (level 0)
    2. For each coarser level:
       a. Downsample occupancy by 2× using majority vote
       b. Recompute all features at coarse level
    3. Return hierarchy with all levels

    Parameters
    ----------
    finest_grid : FeatureVoxelGrid
        Finest resolution grid (level 0)
    n_levels : int
        Number of levels in hierarchy (including finest)

    Returns
    -------
    VoxelHierarchy
        Complete hierarchy from fine to coarse
    """
    logger.info(f"Building voxel hierarchy with {n_levels} levels")
    logger.info(f"  Finest grid shape: {finest_grid.shape}")
    
    levels = [finest_grid]

    for level in range(1, n_levels):
        prev = levels[-1]
        
        # Check if we can downsample further
        if min(prev.shape) < 4:
            logger.warning(f"Cannot downsample further at level {level}, stopping")
            break
        
        # Downsample occupancy by 2× using majority vote
        logger.debug(f"  Level {level}: downsampling from {prev.shape}...")
        coarse_occ = downsample_occupancy_2x(prev.occupancy)
        logger.debug(f"    Downsampled to {coarse_occ.shape}")
        
        # Recompute all features at coarse level
        coarse_grid = compute_feature_grid(
            coarse_occ,
            prev.stud_pitch_mm * 2,  # Physical scale doubles
            prev.plate_height_mm * 2,
            level,
        )
        levels.append(coarse_grid)
    
    actual_n_levels = len(levels)
    logger.info(f"Hierarchy built with {actual_n_levels} levels")
    for i, level_grid in enumerate(levels):
        logger.debug(f"  Level {i}: shape {level_grid.shape}, "
                     f"{level_grid.occupancy.sum()} occupied voxels")
    
    return VoxelHierarchy(levels=levels, n_levels=actual_n_levels)


def downsample_occupancy_2x(occupancy: np.ndarray) -> np.ndarray:
    """Downsample occupancy by 2× using majority vote.

    Algorithm:
    1. Group voxels into 2×2×2 blocks
    2. Each coarse voxel = 1 if majority of fine voxels are occupied
    3. Handle odd dimensions by padding

    Parameters
    ----------
    occupancy : np.ndarray
        Fine occupancy grid [X, Y, Z], bool

    Returns
    -------
    np.ndarray
        Coarse occupancy grid [X//2, Y//2, Z//2], bool
    """
    X, Y, Z = occupancy.shape

    # Pad to even dimensions
    pad_x = X % 2
    pad_y = Y % 2
    pad_z = Z % 2

    if pad_x or pad_y or pad_z:
        padded = np.pad(
            occupancy,
            ((0, pad_x), (0, pad_y), (0, pad_z)),
            mode='constant',
            constant_values=False,
        )
    else:
        padded = occupancy

    # Reshape to group into 2×2×2 blocks
    # New shape: (X//2, 2, Y//2, 2, Z//2, 2)
    PX, PY, PZ = padded.shape
    reshaped = padded.reshape(PX//2, 2, PY//2, 2, PZ//2, 2)

    # Sum over the block dimensions (1, 3, 5)
    # Result shape: (X//2, Y//2, Z//2)
    block_sums = reshaped.sum(axis=(1, 3, 5))

    # Majority vote: > 4 means majority of 8 voxels are occupied
    coarse_occ = block_sums > 4

    return coarse_occ


def upsample_occupancy_2x(occupancy: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Upsample occupancy by 2× using nearest-neighbor interpolation.

    This is useful for propagating coarse-level decisions back to fine level.

    Parameters
    ----------
    occupancy : np.ndarray
        Coarse occupancy grid [X, Y, Z], bool
    target_shape : tuple[int, int, int]
        Target fine shape

    Returns
    -------
    np.ndarray
        Fine occupancy grid [target_shape], bool
    """
    # Use nearest-neighbor interpolation (order=0)
    zoom_factors = (
        target_shape[0] / occupancy.shape[0],
        target_shape[1] / occupancy.shape[1],
        target_shape[2] / occupancy.shape[2],
    )
    
    upsampled = scipy.ndimage.zoom(
        occupancy.astype(np.float32),
        zoom_factors,
        order=0,  # Nearest-neighbor
    )
    
    # Ensure exact target shape (zoom can sometimes be off by 1)
    if upsampled.shape != target_shape:
        # Crop or pad to match
        upsampled_fixed = np.zeros(target_shape, dtype=np.float32)
        slices = tuple(slice(0, min(upsampled.shape[i], target_shape[i])) for i in range(3))
        upsampled_fixed[slices] = upsampled[slices]
        upsampled = upsampled_fixed
    
    return upsampled > 0.5


# ---------------------------------------------------------------------------
# Hierarchy Analysis
# ---------------------------------------------------------------------------

def compute_hierarchy_statistics(hierarchy: VoxelHierarchy) -> dict:
    """Compute statistics for each level of the hierarchy.

    Useful for debugging and analysis.

    Parameters
    ----------
    hierarchy : VoxelHierarchy
        Voxel hierarchy

    Returns
    -------
    dict
        Statistics for each level
    """
    stats = {}
    
    for level in range(hierarchy.n_levels):
        grid = hierarchy.get_level(level)
        
        stats[level] = {
            "shape": grid.shape,
            "n_voxels": int(np.prod(grid.shape)),
            "n_occupied": int(grid.occupancy.sum()),
            "occupancy_ratio": float(grid.occupancy.sum() / np.prod(grid.shape)),
            "n_boundary": int(grid.boundary_mask.sum()),
            "n_components": grid.n_components,
            "stud_pitch_mm": grid.stud_pitch_mm,
            "plate_height_mm": grid.plate_height_mm,
            "mean_thickness": float(grid.thickness[grid.occupancy].mean()) if grid.occupancy.any() else 0.0,
            "max_thickness": int(grid.thickness.max()),
            "mean_curvature": float(grid.curvature[grid.boundary_mask].mean()) if grid.boundary_mask.any() else 0.0,
            "mean_accessibility": float(grid.accessibility[grid.occupancy].mean()) if grid.occupancy.any() else 0.0,
        }
    
    return stats


def print_hierarchy_statistics(hierarchy: VoxelHierarchy):
    """Print hierarchy statistics to logger.

    Parameters
    ----------
    hierarchy : VoxelHierarchy
        Voxel hierarchy
    """
    stats = compute_hierarchy_statistics(hierarchy)
    
    logger.info("=" * 60)
    logger.info("Voxel Hierarchy Statistics")
    logger.info("=" * 60)
    
    for level in range(hierarchy.n_levels):
        s = stats[level]
        logger.info(f"Level {level}:")
        logger.info(f"  Shape: {s['shape']}")
        logger.info(f"  Occupied: {s['n_occupied']:,} / {s['n_voxels']:,} "
                    f"({s['occupancy_ratio']:.1%})")
        logger.info(f"  Boundary: {s['n_boundary']:,} voxels")
        logger.info(f"  Components: {s['n_components']}")
        logger.info(f"  Physical scale: {s['stud_pitch_mm']:.1f} mm/stud, "
                    f"{s['plate_height_mm']:.1f} mm/plate")
        logger.info(f"  Mean thickness: {s['mean_thickness']:.1f} voxels")
        logger.info(f"  Max thickness: {s['max_thickness']} voxels")
        logger.info(f"  Mean curvature: {s['mean_curvature']:.3f}")
        logger.info(f"  Mean accessibility: {s['mean_accessibility']:.3f}")
        logger.info("")
    
    logger.info("=" * 60)

