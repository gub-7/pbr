"""Phase 1.5: Intelligent Hollowing

This phase removes interior voxels to minimize part count while preserving:
1. External geometry (all visible surfaces)
2. Structural integrity (buildability)
3. User-specified minimum shell thickness

The hollowing happens BEFORE Phase 1 packing, operating directly on the
occupancy grid. This is optimal because:
- Simple boolean array operations (fast)
- All downstream phases see fewer voxels (automatic optimization)
- External geometry is automatically preserved (only interior removed)

Algorithm:
1. Use binary erosion to identify shell (external) vs interior voxels
2. Optionally keep structural support columns in interior
3. Remove remaining interior voxels
4. Return hollowed occupancy grid
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion

logger = logging.getLogger(__name__)


@dataclass
class HollowingResult:
    """Result from Phase 1.5 hollowing.

    Attributes
    ----------
    hollowed_occupancy : np.ndarray
        Modified occupancy grid with interior removed
    n_voxels_before : int
        Voxel count before hollowing
    n_voxels_after : int
        Voxel count after hollowing
    n_shell_voxels : int
        Number of shell (external) voxels
    n_interior_removed : int
        Number of interior voxels removed
    reduction_pct : float
        Percentage of voxels removed
    elapsed_sec : float
        Time taken for hollowing
    """

    hollowed_occupancy: np.ndarray
    n_voxels_before: int
    n_voxels_after: int
    n_shell_voxels: int
    n_interior_removed: int
    reduction_pct: float
    elapsed_sec: float

    def log_summary(self) -> None:
        """Log a summary of hollowing results."""
        logger.info("─" * 80)
        logger.info("Phase 1.5: Intelligent Hollowing")
        logger.info("─" * 80)
        logger.info("  Voxels before:     %d", self.n_voxels_before)
        logger.info("  Shell voxels:      %d", self.n_shell_voxels)
        logger.info("  Interior removed:  %d", self.n_interior_removed)
        logger.info("  Voxels after:      %d", self.n_voxels_after)
        logger.info("  Reduction:         %.1f%%", self.reduction_pct)
        logger.info("  Time:              %.2fs", self.elapsed_sec)
        logger.info("─" * 80)


def _identify_shell_and_interior(
    occupancy: np.ndarray,
    shell_thickness: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify surface shell vs interior voxels using binary erosion.

    The shell consists of all voxels within shell_thickness of any surface.
    Interior voxels are those deeper inside the model.

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of target shape (nx, ny, nz)
    shell_thickness : int
        Thickness of shell in voxels (default: 2)

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (shell_mask, interior_mask) - Boolean arrays for shell and interior voxels
    """
    n_total = int(occupancy.sum())

    if n_total == 0:
        logger.warning("Empty occupancy grid - nothing to hollow")
        return occupancy.copy(), np.zeros_like(occupancy, dtype=bool)

    # Use binary erosion to find interior core
    # Erosion removes surface layers iteratively
    struct = np.ones((3, 3, 3), dtype=bool)
    interior = occupancy.copy()

    logger.debug(f"Before erosion: {int(interior.sum())} voxels")

    for i in range(shell_thickness):
        interior = binary_erosion(interior, structure=struct, border_value=0)
        remaining = int(interior.sum())
        logger.debug(f"After erosion {i+1}/{shell_thickness}: {remaining} voxels")

        # Early exit if erosion eliminated all interior
        if remaining == 0:
            logger.debug("Erosion eliminated all interior - model is too thin to hollow")
            break

    # Shell = everything in occupancy that's not in interior
    shell = occupancy & ~interior

    n_shell = int(shell.sum())
    n_interior = int(interior.sum())

    logger.debug(
        f"Shell identification: {n_shell} shell + {n_interior} interior = {n_total} total"
    )

    # Sanity check
    if n_shell + n_interior != n_total:
        logger.error(
            f"Shell identification error: {n_shell} + {n_interior} = "
            f"{n_shell + n_interior} != {n_total}"
        )
        logger.error("Falling back to all-shell mode (no hollowing)")
        return occupancy.copy(), np.zeros_like(occupancy, dtype=bool)

    return shell, interior


def _add_structural_supports(
    shell: np.ndarray,
    interior: np.ndarray,
    column_spacing: int = 4,
    min_height: int = 6,
) -> np.ndarray:
    """Add vertical support columns to interior for structural integrity.

    This prevents the model from collapsing by maintaining load-bearing
    columns throughout the hollowed interior.

    Parameters
    ----------
    shell : np.ndarray
        Boolean array of shell voxels
    interior : np.ndarray
        Boolean array of interior voxels
    column_spacing : int
        Place support columns every N studs (default: 4)
    min_height : int
        Only add supports if interior height >= this (default: 6 plates)

    Returns
    -------
    np.ndarray
        Boolean array of interior voxels to keep as structural support
    """
    nx, ny, nz = interior.shape
    supports = np.zeros_like(interior, dtype=bool)

    # Find interior extent in Z direction
    z_occupied = interior.any(axis=(0, 1))
    if not z_occupied.any():
        logger.debug("No interior voxels - skipping structural supports")
        return supports

    z_min = np.argmax(z_occupied)
    z_max = len(z_occupied) - np.argmax(z_occupied[::-1]) - 1
    interior_height = z_max - z_min + 1

    if interior_height < min_height:
        logger.debug(
            f"Interior height ({interior_height}) < min_height ({min_height}) - "
            "skipping structural supports"
        )
        return supports

    # Place vertical columns on a grid
    n_columns = 0
    for x in range(0, nx, column_spacing):
        for y in range(0, ny, column_spacing):
            # Check if this column position has interior voxels
            if interior[x, y, :].any():
                # Add full vertical column through interior
                supports[x, y, :] = interior[x, y, :]
                n_columns += 1

    n_support_voxels = int(supports.sum())
    logger.debug(
        f"Added {n_columns} structural support columns ({n_support_voxels} voxels)"
    )

    return supports


def phase1_5_hollowing(
    occupancy: np.ndarray,
    shell_thickness: int = 2,
    enable_structural_supports: bool = True,
    support_column_spacing: int = 4,
    support_min_height: int = 6,
) -> HollowingResult:
    """Phase 1.5: Remove interior voxels while preserving external geometry.

    This phase operates on the occupancy grid before Phase 1 packing,
    removing interior voxels to minimize part count while maintaining:
    - All external surfaces (visible geometry)
    - Structural integrity (optional support columns)
    - Minimum shell thickness

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of shape (nx, ny, nz) where True = occupied voxel
    shell_thickness : int
        Minimum thickness of external shell in voxels (default: 2)
        Higher values = thicker shell = more structural strength
    enable_structural_supports : bool
        Add vertical support columns in interior (default: True)
    support_column_spacing : int
        Place support columns every N studs (default: 4)
    support_min_height : int
        Only add supports if interior height >= this plates (default: 6)

    Returns
    -------
    HollowingResult
        Result containing hollowed occupancy grid and statistics
    """
    start_time = time.perf_counter()

    n_before = int(occupancy.sum())
    logger.info(f"Phase 1.5: Hollowing {n_before} voxels (shell_thickness={shell_thickness})")

    # Step 1: Identify shell and interior
    shell, interior = _identify_shell_and_interior(occupancy, shell_thickness)

    n_shell = int(shell.sum())
    n_interior = int(interior.sum())

    # Step 2: Add structural supports if enabled
    supports = np.zeros_like(occupancy, dtype=bool)
    if enable_structural_supports and n_interior > 0:
        supports = _add_structural_supports(
            shell=shell,
            interior=interior,
            column_spacing=support_column_spacing,
            min_height=support_min_height,
        )

    # Step 3: Combine shell + supports = final occupancy
    hollowed = shell | supports

    n_after = int(hollowed.sum())
    n_removed = n_before - n_after
    reduction_pct = (n_removed / n_before * 100) if n_before > 0 else 0.0

    elapsed = time.perf_counter() - start_time

    result = HollowingResult(
        hollowed_occupancy=hollowed,
        n_voxels_before=n_before,
        n_voxels_after=n_after,
        n_shell_voxels=n_shell,
        n_interior_removed=n_removed,
        reduction_pct=reduction_pct,
        elapsed_sec=elapsed,
    )

    result.log_summary()

    return result

