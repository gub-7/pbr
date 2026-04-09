"""Occupancy grid with slicing, statistics, connectivity, and support checking.

The grid stores boolean occupancy in (x, y, z) where:
- x, y are in stud units
- z is in plate units

Provides debug slicing, symmetry metrics, connected component analysis,
buildability (support) verification, and relief carving support.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

try:
    from scipy import ndimage
except ImportError:
    ndimage = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass
class GridStats:
    """Statistics computed from the occupancy grid."""

    grid_dims: tuple[int, int, int]
    n_occupied: int
    n_total: int
    occupancy_pct: float
    n_connected_components: int
    n_supported: int
    n_unsupported: int
    support_pct: float
    symmetry_x: float  # 0..1, 1 = perfect symmetry about X midplane
    symmetry_y: float  # 0..1, 1 = perfect symmetry about Y midplane


@dataclass
class OccupancyGrid:
    """Boolean occupancy grid with analysis utilities.

    Parameters
    ----------
    occ : np.ndarray
        Boolean array of shape (nx, ny, nz).
    """

    occ: np.ndarray  # bool (nx, ny, nz)
    _stats: GridStats | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.occ.ndim != 3:
            raise ValueError(f"Expected 3D array, got {self.occ.ndim}D")
        self.occ = np.asarray(self.occ, dtype=bool)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.occ.shape  # type: ignore[return-value]

    @property
    def nx(self) -> int:
        return self.occ.shape[0]

    @property
    def ny(self) -> int:
        return self.occ.shape[1]

    @property
    def nz(self) -> int:
        return self.occ.shape[2]

    @property
    def n_occupied(self) -> int:
        return int(self.occ.sum())

    # ------------------------------------------------------------------
    # Slicing (for debug output)
    # ------------------------------------------------------------------

    def slice_xy(self, z: int) -> np.ndarray:
        """Return XY slice at given plate height z."""
        return self.occ[:, :, z].copy()

    def slice_xz(self, y: int) -> np.ndarray:
        """Return XZ slice at given stud y."""
        return self.occ[:, y, :].copy()

    def slice_yz(self, x: int) -> np.ndarray:
        """Return YZ slice at given stud x."""
        return self.occ[x, :, :].copy()

    def debug_slices(self) -> dict[str, np.ndarray]:
        """Return a dict of named debug slices at 10%, 50%, 90% positions."""
        slices = {}
        for pct_name, pct in [("10", 0.1), ("50", 0.5), ("90", 0.9)]:
            z = min(self.nz - 1, max(0, int(self.nz * pct)))
            slices[f"xy_z{pct_name}"] = self.slice_xy(z)

        y_mid = self.ny // 2
        x_mid = self.nx // 2
        slices["xz_ymid"] = self.slice_xz(y_mid)
        slices["yz_xmid"] = self.slice_yz(x_mid)
        return slices

    # ------------------------------------------------------------------
    # Connectivity
    # ------------------------------------------------------------------

    def connected_components(self) -> int:
        """Count 6-connected components in the occupancy grid."""
        if ndimage is None:
            logger.warning("scipy not available; skipping connectivity analysis")
            return -1
        struct = ndimage.generate_binary_structure(3, 1)  # 6-connected
        _, n_components = ndimage.label(self.occ, structure=struct)
        return int(n_components)

    # ------------------------------------------------------------------
    # Symmetry
    # ------------------------------------------------------------------

    def _symmetry_score(self, axis: int) -> float:
        """Compute symmetry score about the midplane of the given axis.

        Returns 0..1 where 1 = perfect mirror symmetry.
        """
        n = self.occ.shape[axis]
        if n < 2:
            return 1.0

        # Flip along axis
        flipped = np.flip(self.occ, axis=axis)

        # Compute overlap
        both = self.occ & flipped
        either = self.occ | flipped
        n_either = int(either.sum())
        if n_either == 0:
            return 1.0
        return float(both.sum()) / n_either

    # ------------------------------------------------------------------
    # Support / buildability
    # ------------------------------------------------------------------

    def check_support(self) -> tuple[int, int]:
        """Check how many occupied voxels are supported.

        A voxel is supported if:
        - z == 0 (ground), OR
        - occ[x, y, z-1] is True (something directly below)

        Returns (n_supported, n_unsupported).
        """
        n_supported = 0
        n_unsupported = 0

        # Ground layer: all occupied are supported
        ground = self.occ[:, :, 0]
        n_supported += int(ground.sum())

        # Upper layers
        for z in range(1, self.nz):
            layer = self.occ[:, :, z]
            below = self.occ[:, :, z - 1]
            supported = layer & below
            unsupported = layer & ~below
            n_supported += int(supported.sum())
            n_unsupported += int(unsupported.sum())

        return n_supported, n_unsupported

    def find_unsupported(self) -> np.ndarray:
        """Return boolean grid of unsupported voxels."""
        unsupported = np.zeros_like(self.occ)
        for z in range(1, self.nz):
            layer = self.occ[:, :, z]
            below = self.occ[:, :, z - 1]
            unsupported[:, :, z] = layer & ~below
        return unsupported

    def add_support_columns(self) -> int:
        """Fill support columns downward for any unsupported voxels.

        For each unsupported voxel at (x, y, z), fill occ[x, y, 0:z] = True.

        Returns the number of voxels added.
        """
        added = 0
        unsupported = self.find_unsupported()

        # Process top-down to handle cascading support
        for z in range(self.nz - 1, 0, -1):
            xs, ys = np.where(unsupported[:, :, z])
            for x, y in zip(xs, ys):
                # Fill column below
                for zz in range(z - 1, -1, -1):
                    if self.occ[x, y, zz]:
                        break
                    self.occ[x, y, zz] = True
                    added += 1

        self._stats = None  # invalidate cached stats
        return added

    # ------------------------------------------------------------------
    # Relief carving
    # ------------------------------------------------------------------

    def carve_voxels(self, mask: np.ndarray) -> int:
        """Remove voxels indicated by a boolean mask.

        Parameters
        ----------
        mask : np.ndarray
            (nx, ny, nz) bool — True where voxels should be removed.

        Returns
        -------
        int
            Number of voxels actually removed (were occupied and now aren't).
        """
        if mask.shape != self.occ.shape:
            raise ValueError(
                f"Mask shape {mask.shape} doesn't match grid shape {self.occ.shape}"
            )
        to_remove = self.occ & mask
        n_removed = int(to_remove.sum())
        self.occ[to_remove] = False
        self._stats = None  # invalidate cached stats
        return n_removed

    def apply_relief(
        self,
        color_grid: np.ndarray | None,
        palette_rgb: np.ndarray,
        depth_plates: int = 1,
        width_studs: int = 1,
        views: list | None = None,
        default_color: tuple[int, int, int] = (163, 162, 164),
    ) -> int:
        """Apply relief carving to the grid at palette boundaries.

        Delegates to ``rubric.analysis.relief.apply_relief`` and updates
        the internal occupancy array.

        Parameters
        ----------
        color_grid : np.ndarray or None
            (nx, ny, nz, 3) uint8 per-voxel colors.
        palette_rgb : np.ndarray
            (N, 3) float64 palette RGB values.
        depth_plates : int
            Carving depth in plates (default 1).
        width_studs : int
            Band width in studs (default 1).
        views : list or None
            Which view directions to process.
        default_color : tuple
            Fallback color for rendering.

        Returns
        -------
        int
            Number of voxels carved.
        """
        from rubric.analysis.relief import apply_relief as _apply_relief

        result = _apply_relief(
            self.occ,
            color_grid=color_grid,
            palette_rgb=palette_rgb,
            depth_plates=depth_plates,
            width_studs=width_studs,
            views=views,
            default_color=default_color,
        )

        self.occ = result.carved_grid
        self._stats = None  # invalidate cached stats
        return result.n_carved

    # ------------------------------------------------------------------
    # Full statistics
    # ------------------------------------------------------------------

    def compute_stats(self) -> GridStats:
        """Compute and cache all grid statistics."""
        if self._stats is not None:
            return self._stats

        n_occ = self.n_occupied
        n_total = self.occ.size
        n_components = self.connected_components()
        n_sup, n_unsup = self.check_support()
        sym_x = self._symmetry_score(0)
        sym_y = self._symmetry_score(1)

        self._stats = GridStats(
            grid_dims=self.shape,
            n_occupied=n_occ,
            n_total=n_total,
            occupancy_pct=100.0 * n_occ / n_total if n_total > 0 else 0.0,
            n_connected_components=n_components,
            n_supported=n_sup,
            n_unsupported=n_unsup,
            support_pct=100.0 * n_sup / n_occ if n_occ > 0 else 0.0,
            symmetry_x=sym_x,
            symmetry_y=sym_y,
        )
        return self._stats

    def summary(self) -> str:
        """Human-readable summary string."""
        s = self.compute_stats()
        lines = [
            f"Grid: {s.grid_dims[0]} x {s.grid_dims[1]} studs x {s.grid_dims[2]} plates",
            f"Occupied: {s.n_occupied:,} / {s.n_total:,} ({s.occupancy_pct:.1f}%)",
            f"Connected components: {s.n_connected_components}",
            f"Supported: {s.n_supported:,} ({s.support_pct:.1f}%)",
            f"Unsupported: {s.n_unsupported:,}",
            f"Symmetry X: {s.symmetry_x:.3f}",
            f"Symmetry Y: {s.symmetry_y:.3f}",
        ]
        return "\n".join(lines)

