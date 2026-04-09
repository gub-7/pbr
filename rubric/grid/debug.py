"""Debug artifact generation: slices, stats dumps, and visualizations.

Produces PNG slice images and a JSON stats file for pipeline debugging.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from rubric.grid.grid import OccupancyGrid, GridStats

logger = logging.getLogger(__name__)


def save_slice_image(
    slice_data: np.ndarray,
    path: Path,
    title: str = "",
) -> None:
    """Save a 2D boolean slice as a PNG image."""
    if not HAS_MPL:
        logger.warning("matplotlib not available; skipping slice image: %s", path)
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(
        slice_data.T,  # transpose so x=horizontal, y/z=vertical
        origin="lower",
        cmap="Greys",
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("axis 0")
    ax.set_ylabel("axis 1")
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


def dump_debug_slices(
    grid: OccupancyGrid,
    output_dir: str | Path,
) -> list[Path]:
    """Generate and save debug slice images.

    Produces:
    - XY slices at 10%, 50%, 90% of Z
    - XZ slice at Y midpoint
    - YZ slice at X midpoint

    Parameters
    ----------
    grid : OccupancyGrid
        The occupancy grid to slice.
    output_dir : str or Path
        Directory to write slice images.

    Returns
    -------
    list[Path]
        Paths to the generated images.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    slices = grid.debug_slices()
    paths: list[Path] = []

    for name, data in slices.items():
        path = output_dir / f"slice_{name}.png"
        save_slice_image(data, path, title=name)
        paths.append(path)
        logger.debug("Saved slice: %s", path)

    logger.info("Saved %d debug slices to %s", len(paths), output_dir)
    return paths


def dump_stats_json(
    stats: GridStats,
    output_path: str | Path,
    extra: dict | None = None,
) -> Path:
    """Write grid statistics to a JSON file.

    Parameters
    ----------
    stats : GridStats
        Computed grid statistics.
    output_path : str or Path
        Path to write the JSON file.
    extra : dict, optional
        Additional metadata to include.

    Returns
    -------
    Path
        Path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "grid_dims": list(stats.grid_dims),
        "n_occupied": stats.n_occupied,
        "n_total": stats.n_total,
        "occupancy_pct": round(stats.occupancy_pct, 2),
        "n_connected_components": stats.n_connected_components,
        "n_supported": stats.n_supported,
        "n_unsupported": stats.n_unsupported,
        "support_pct": round(stats.support_pct, 2),
        "symmetry_x": round(stats.symmetry_x, 4),
        "symmetry_y": round(stats.symmetry_y, 4),
    }

    if extra:
        data["extra"] = extra

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.info("Stats dumped to %s", output_path)
    return output_path


def dump_voxel_grid_slices(
    grid: np.ndarray,
    output_dir: str | Path,
    prefix: str = "grid",
) -> list[Path]:
    """Generate and save debug slices for any voxel grid.

    Useful for visualizing surface, outside, or other debug grids
    from the floodfill voxelizer.

    Parameters
    ----------
    grid : np.ndarray
        (nx, ny, nz) boolean array
    output_dir : str or Path
        Directory to write slice images
    prefix : str
        Filename prefix (default: "grid")

    Returns
    -------
    list[Path]
        Paths to the generated images
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nx, ny, nz = grid.shape
    paths: list[Path] = []

    # XY slices at 10%, 50%, 90% of Z
    for pct_name, pct in [("10", 0.1), ("50", 0.5), ("90", 0.9)]:
        z = min(nz - 1, max(0, int(nz * pct)))
        slice_data = grid[:, :, z]
        path = output_dir / f"{prefix}_xy_z{pct_name}.png"
        save_slice_image(slice_data, path, title=f"{prefix} XY at Z={z}")
        paths.append(path)

    # XZ slice at Y midpoint
    y_mid = ny // 2
    slice_data = grid[:, y_mid, :]
    path = output_dir / f"{prefix}_xz_ymid.png"
    save_slice_image(slice_data, path, title=f"{prefix} XZ at Y={y_mid}")
    paths.append(path)

    # YZ slice at X midpoint
    x_mid = nx // 2
    slice_data = grid[x_mid, :, :]
    path = output_dir / f"{prefix}_yz_xmid.png"
    save_slice_image(slice_data, path, title=f"{prefix} YZ at X={x_mid}")
    paths.append(path)

    logger.info("Saved %d %s slices to %s", len(paths), prefix, output_dir)
    return paths

