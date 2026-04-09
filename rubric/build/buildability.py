"""Buildability policy and analysis for LEGO models.

This module implements a buildability system that ensures models are:
- Connected (single component or user-tunable)
- Supported (no floating parts, with brick/plate-aware cantilever rules)
- Faithful to overhangs/voids/side detail (no forced heightfield columns)

The system provides:
1. BuildPolicy - configurable policy for what "buildable" means
2. BuildabilityReport - analysis results
3. analyze_buildability - checks if a model meets policy requirements
4. repair_model - attempts to fix violations with minimal geometry distortion

Key design principles:
- Build-order aware: parts are checked bottom-to-top, simulating real construction
- Recursive stability: a part is only stable if its support is itself stable
- Chebyshev cantilever distance: structural strength is max distance in any axis

Repair strategies:
- **Lateral merge** (geometry-preserving): replace groups of adjacent 1×1 parts
  with wider catalog parts (2×2 plates, 1×4 bricks, etc.) to create structural
  connections between floating and grounded columns.  No voxels are added or
  removed — only part boundaries change.
- **Anchor columns** (fallback): add 1×1 plate columns below unsupported parts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

try:
    from scipy import ndimage
except ImportError:
    ndimage = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildPolicy:
    """Policy defining buildability requirements.

    Parameters
    ----------
    support_mode : Literal["none", "columns"]
        How to handle unsupported voxels:
        - "none": no pillar-to-ground scaffolding (default)
        - "columns": add support columns to ground for all unsupported voxels
    require_connected : bool
        Whether model must be a single connected component (default: True)
    max_components : int
        Maximum allowed connected components (default: 1)
    min_supported_stud_fraction : float
        Minimum fraction of footprint studs that must be supported (default: 0.25)
    allow_cantilever : bool
        Whether to allow cantilevers within limits (default: True)
    cantilever_max_studs_plate : int
        Maximum cantilever distance for plates in studs (default: 2)
    cantilever_max_studs_brick : int
        Maximum cantilever distance for bricks in studs (default: 1)
    allow_repairs : bool
        Whether to attempt automatic repairs (default: True)
    max_repair_parts : int
        Maximum number of parts to add during repair (default: 300)
    """

    support_mode: Literal["none", "columns"] = "none"
    require_connected: bool = True
    max_components: int = 1
    min_supported_stud_fraction: float = 0.25
    allow_cantilever: bool = True
    cantilever_max_studs_plate: int = 2
    cantilever_max_studs_brick: int = 1
    allow_repairs: bool = True
    max_repair_parts: int = 300

    @classmethod
    def relaxed(cls) -> BuildPolicy:
        """Relaxed policy for artistic models.

        - Allows multiple components
        - Low support requirements
        - Generous cantilever limits
        """
        return cls(
            support_mode="none",
            require_connected=False,
            max_components=10,
            min_supported_stud_fraction=0.15,
            allow_cantilever=True,
            cantilever_max_studs_plate=3,
            cantilever_max_studs_brick=2,
            allow_repairs=True,
            max_repair_parts=150,
        )

    @classmethod
    def balanced(cls) -> BuildPolicy:
        """Balanced policy (default).

        - Single connected component
        - Reasonable support and cantilever limits
        - Repairs enabled
        """
        return cls()

    @classmethod
    def strict(cls) -> BuildPolicy:
        """Strict policy for structural models.

        - Single connected component
        - High support requirements
        - Minimal cantilever allowance
        """
        return cls(
            support_mode="none",
            require_connected=True,
            max_components=1,
            min_supported_stud_fraction=0.40,
            allow_cantilever=True,
            cantilever_max_studs_plate=1,
            cantilever_max_studs_brick=1,
            allow_repairs=True,
            max_repair_parts=500,
        )


@dataclass
class BuildabilityReport:
    """Results of buildability analysis.

    Attributes
    ----------
    n_components : int
        Number of connected components found
    unsupported_parts : list[int]
        Indices of placements that violate support requirements
    unsupported_voxels : int
        Total number of unsupported voxels
    min_supported_fraction : float
        Minimum support fraction found across all parts
    cantilever_violations : list[int]
        Indices of placements that violate cantilever limits
    bridges_added : int
        Number of bridge parts added during repair
    anchors_added : int
        Number of anchor parts added during repair
    lateral_merges : int
        Number of lateral merge operations performed during repair
    """

    n_components: int = 0
    unsupported_parts: list[int] = field(default_factory=list)
    unsupported_voxels: int = 0
    min_supported_fraction: float = 1.0
    cantilever_violations: list[int] = field(default_factory=list)
    bridges_added: int = 0
    anchors_added: int = 0
    lateral_merges: int = 0

    @property
    def is_buildable(self) -> bool:
        """Whether model passes all buildability checks."""
        return (
            len(self.unsupported_parts) == 0
            and len(self.cantilever_violations) == 0
        )

    def summary(self) -> str:
        """Human-readable summary of buildability analysis."""
        lines = [
            "Buildability Report:",
            f"  Components: {self.n_components}",
            f"  Unsupported parts: {len(self.unsupported_parts)}",
            f"  Unsupported voxels: {self.unsupported_voxels}",
            f"  Min support fraction: {self.min_supported_fraction:.3f}",
            f"  Cantilever violations: {len(self.cantilever_violations)}",
        ]

        if self.lateral_merges > 0:
            lines.append(f"  Lateral merges: {self.lateral_merges}")

        if self.bridges_added > 0 or self.anchors_added > 0:
            lines.append(
                f"  Repairs: {self.bridges_added} bridges, {self.anchors_added} anchors"
            )

        lines.append(f"  Status: {'PASS' if self.is_buildable else 'FAIL'}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Occupancy helpers
# ---------------------------------------------------------------------------


def build_placed_occ(
    placements: list,
    catalog,
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Reconstruct occupancy grid from placements.

    Parameters
    ----------
    placements : list[Placement]
        List of placed parts
    catalog : Catalog
        Part catalog for looking up dimensions
    shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz)

    Returns
    -------
    np.ndarray
        Boolean occupancy grid reconstructed from placements
    """
    occ = np.zeros(shape, dtype=bool)
    for placement in placements:
        _stamp_part(placement, catalog, occ, value=True)
    return occ


def _stamp_part(
    placement,
    catalog,
    occ: np.ndarray,
    *,
    value: bool = True,
) -> None:
    """Set (or clear) the voxels occupied by *placement* in *occ*.

    Parameters
    ----------
    placement : Placement
        The part placement
    catalog : Catalog
        Part catalog for dimension lookup
    occ : np.ndarray
        Boolean occupancy grid (modified in-place)
    value : bool
        True to mark occupied, False to clear
    """
    part = catalog.get_part(placement.part_id)
    w, h = part.size_studs
    height = part.height_plates

    if placement.rotation in (90, 270):
        w, h = h, w

    x, y, z = placement.x, placement.y, placement.z
    nx, ny, nz = occ.shape

    x_end = min(x + w, nx)
    y_end = min(y + h, ny)
    z_end = min(z + height, nz)

    occ[x:x_end, y:y_end, z:z_end] = value


def _count_connected_components(occ: np.ndarray) -> int:
    """Count 6-connected components in occupancy grid.

    Parameters
    ----------
    occ : np.ndarray
        Boolean occupancy grid

    Returns
    -------
    int
        Number of connected components (-1 if scipy unavailable)
    """
    if ndimage is None:
        logger.warning("scipy not available; skipping connectivity analysis")
        return -1

    struct = ndimage.generate_binary_structure(3, 1)  # 6-connected
    _, n_components = ndimage.label(occ, structure=struct)
    return int(n_components)


# ---------------------------------------------------------------------------
# Support checking — Chebyshev distance, scipy-accelerated
# ---------------------------------------------------------------------------


def _max_chebyshev_distance(support_mask: np.ndarray) -> float:
    """Return the max Chebyshev distance from any unsupported stud to the
    nearest supported stud in *support_mask*.

    Uses ``scipy.ndimage.distance_transform_cdt`` with chessboard metric
    when available (O(n) performance).  Falls back to a manual O(n²) loop.

    Parameters
    ----------
    support_mask : np.ndarray
        2-D boolean array where True = supported stud

    Returns
    -------
    float
        Maximum Chebyshev distance (0.0 if fully supported, inf if empty)
    """
    if support_mask.all():
        return 0.0
    if not support_mask.any():
        return float("inf")

    # Fast path: scipy distance transform with chessboard metric
    if ndimage is not None:
        distances = ndimage.distance_transform_cdt(
            ~support_mask, metric="chessboard"
        )
        return float(distances.max())

    # Fallback: manual Chebyshev calculation
    max_dist = 0.0
    rows, cols = support_mask.shape
    for dx in range(rows):
        for dy in range(cols):
            if not support_mask[dx, dy]:
                min_dist = float("inf")
                for sx in range(rows):
                    for sy in range(cols):
                        if support_mask[sx, sy]:
                            dist = max(abs(dx - sx), abs(dy - sy))
                            min_dist = min(min_dist, dist)
                max_dist = max(max_dist, min_dist)
    return max_dist


def _check_part_support(
    placement,
    catalog,
    stable_occ: np.ndarray,
    policy: BuildPolicy,
) -> tuple[bool, float, float]:
    """Check if a single part has adequate support from stable parts below.

    Uses Chebyshev distance (max of |dx|, |dy|) for cantilever measurement,
    which correctly models the structural reach of a LEGO connection.

    Parameters
    ----------
    placement : Placement
        The part to check
    catalog : Catalog
        Part catalog
    stable_occ : np.ndarray
        Occupancy grid containing **only** parts already confirmed stable.
    policy : BuildPolicy
        Buildability policy

    Returns
    -------
    tuple[bool, float, float]
        (is_supported, support_fraction, max_cantilever_dist)
    """
    part = catalog.get_part(placement.part_id)
    w, h = part.size_studs
    height = part.height_plates

    if placement.rotation in (90, 270):
        w, h = h, w

    x, y, z = placement.x, placement.y, placement.z

    # Ground level is always supported
    if z == 0:
        return True, 1.0, 0.0

    # Get the footprint support mask from the stable occupancy grid
    nx, ny, nz = stable_occ.shape
    x_end = min(x + w, nx)
    y_end = min(y + h, ny)

    below = stable_occ[x:x_end, y:y_end, z - 1]

    # Count supported studs — use actual (clamped) footprint, not
    # theoretical size, so parts at grid edges are not penalised.
    footprint_size = (x_end - x) * (y_end - y)
    supported_studs = int(below.sum())
    support_fraction = supported_studs / footprint_size if footprint_size > 0 else 0.0

    # Fully supported — fast path
    if support_fraction >= policy.min_supported_stud_fraction:
        return True, support_fraction, 0.0

    # No cantilever allowed — fail immediately
    if not policy.allow_cantilever:
        return False, support_fraction, float("inf")

    # No support at all — infinite cantilever
    if supported_studs == 0:
        return False, 0.0, float("inf")

    # Compute max cantilever using Chebyshev distance
    max_cantilever = _max_chebyshev_distance(below)

    # Determine cantilever limit based on part type
    is_plate = height == 1
    cantilever_limit = (
        policy.cantilever_max_studs_plate
        if is_plate
        else policy.cantilever_max_studs_brick
    )

    is_supported = max_cantilever <= cantilever_limit
    return is_supported, support_fraction, max_cantilever


# ---------------------------------------------------------------------------
# Build-order-aware analysis with recursive stability
# ---------------------------------------------------------------------------


def analyze_buildability(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy | None = None,
) -> BuildabilityReport:
    """Analyze buildability of a placed model.

    The analysis simulates the physical build process:

    1. Sort placements by z-coordinate (bottom-up) to simulate build order.
    2. Maintain a *stable occupancy* grid that only contains parts whose
       support has been recursively verified.
    3. For each part (in build order), check support against stable_occ:
       - If stable: add to stable_occ so it can support parts above.
       - If unstable: record violation; do NOT add to stable_occ so parts
         above cannot inherit false stability.

    This ensures cascading instability is detected: a part sitting on an
    unstable part is itself flagged as unstable.

    Parameters
    ----------
    placements : list[Placement]
        List of placed parts
    catalog : Catalog
        Part catalog
    grid_shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz)
    policy : BuildPolicy, optional
        Buildability policy (default: balanced)

    Returns
    -------
    BuildabilityReport
        Analysis results
    """
    if policy is None:
        policy = BuildPolicy.balanced()

    if len(placements) == 0:
        return BuildabilityReport(n_components=0)

    # Full occupancy for connectivity analysis
    full_occ = build_placed_occ(placements, catalog, grid_shape)
    n_components = _count_connected_components(full_occ)

    # Sort by z (bottom-up build order), preserving original indices
    indexed = list(enumerate(placements))
    indexed.sort(key=lambda pair: (pair[1].z, pair[0]))

    # Stable occupancy: only parts confirmed structurally sound
    stable_occ = np.zeros(grid_shape, dtype=bool)

    unsupported_parts: list[int] = []
    cantilever_violations: list[int] = []
    min_support_fraction = 1.0
    unsupported_voxels = 0

    for original_idx, placement in indexed:
        is_supported, support_frac, cantilever_dist = _check_part_support(
            placement, catalog, stable_occ, policy
        )

        min_support_fraction = min(min_support_fraction, support_frac)

        if is_supported:
            # Part is stable — add to stable occupancy so it can support
            # parts above it.
            _stamp_part(placement, catalog, stable_occ, value=True)
        else:
            # Part is NOT stable — record violation.
            # Do NOT add to stable_occ so parts above cannot inherit
            # false stability (recursive stability propagation).
            part = catalog.get_part(placement.part_id)
            pw, ph = part.size_studs
            if placement.rotation in (90, 270):
                pw, ph = ph, pw
            part_voxels = pw * ph * part.height_plates

            is_plate = part.height_plates == 1
            cant_limit = (
                policy.cantilever_max_studs_plate
                if is_plate
                else policy.cantilever_max_studs_brick
            )

            if cantilever_dist > cant_limit:
                cantilever_violations.append(original_idx)
            else:
                unsupported_parts.append(original_idx)

            unsupported_voxels += part_voxels

    return BuildabilityReport(
        n_components=n_components,
        unsupported_parts=unsupported_parts,
        unsupported_voxels=unsupported_voxels,
        min_supported_fraction=min_support_fraction,
        cantilever_violations=cantilever_violations,
    )


# ---------------------------------------------------------------------------
# Repair helpers
# ---------------------------------------------------------------------------


def _find_anchor_part(catalog) -> str | None:
    """Find the best plate part for anchor repairs (prefer 1×1 plate).

    Parameters
    ----------
    catalog : Catalog
        Part catalog

    Returns
    -------
    str | None
        Part ID of the anchor part, or None if no suitable part found
    """
    plate_part_id = None
    for part_id in catalog.part_ids:
        part = catalog.get_part(part_id)
        if part.height_plates == 1:
            plate_part_id = part_id
            if part.size_studs == (1, 1):
                return part_id  # Prefer 1×1
    return plate_part_id


def _build_stable_occ(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy,
) -> np.ndarray:
    """Build occupancy grid containing only structurally stable parts.

    Processes parts bottom-to-top.  A part is stable if it is on the ground
    or has adequate support from already-confirmed stable parts.

    Parameters
    ----------
    placements : list[Placement]
        All placements
    catalog : Catalog
        Part catalog
    grid_shape : tuple[int, int, int]
        Grid dimensions
    policy : BuildPolicy
        Buildability policy

    Returns
    -------
    np.ndarray
        Boolean occupancy grid with only stable parts
    """
    stable_occ = np.zeros(grid_shape, dtype=bool)

    indexed = list(enumerate(placements))
    indexed.sort(key=lambda pair: (pair[1].z, pair[0]))

    for _, placement in indexed:
        is_supported, _, _ = _check_part_support(
            placement, catalog, stable_occ, policy
        )
        if is_supported:
            _stamp_part(placement, catalog, stable_occ, value=True)

    return stable_occ


# ---------------------------------------------------------------------------
# Lateral merge repair — geometry-preserving structural connections
# ---------------------------------------------------------------------------


def _find_merge_parts(catalog) -> list:
    """Find catalog parts suitable for lateral merging.

    Returns parts wider than 1×1 (excluding slopes), sorted by footprint
    area ascending so the smallest (easiest to match) merges are tried first.

    Parameters
    ----------
    catalog : Catalog
        Part catalog

    Returns
    -------
    list[PartDef]
        Merge candidate parts, sorted by footprint area ascending
    """
    merge_parts = []
    for part_id in catalog.part_ids:
        part = catalog.get_part(part_id)
        # Skip 1×1 parts (nothing to merge into)
        if part.size_studs == (1, 1):
            continue
        # Skip slopes (can't use for flat structural merges)
        if part.type == "slope":
            continue
        # Only bricks and plates
        if part.type not in ("brick", "plate"):
            continue
        merge_parts.append(part)
    # Sort by footprint area ascending (smallest first = easiest to find)
    merge_parts.sort(key=lambda p: p.width * p.depth)
    return merge_parts


def _build_base_index(placements: list, catalog) -> dict[tuple[int, int, int], int]:
    """Map (x, y, z_base) → placement_index for 1×1 parts.

    Only indexes 1×1 bricks and plates — larger parts and slopes are excluded
    since they are not candidates for lateral merge replacement.

    Parameters
    ----------
    placements : list[Placement]
        Current placement list
    catalog : Catalog
        Part catalog

    Returns
    -------
    dict[tuple[int, int, int], int]
        Mapping from (x, y, z_base) to placement index
    """
    index: dict[tuple[int, int, int], int] = {}
    for i, p in enumerate(placements):
        if p is None:
            continue
        part = catalog.get_part(p.part_id)
        # Only index 1×1 parts
        if part.size_studs != (1, 1):
            continue
        key = (p.x, p.y, p.z)
        index[key] = i
    return index


def _build_owner_grid(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    """Build volumetric owner grid: owner[x, y, z] = placement_index.

    Maps every occupied voxel to the index of the placement that owns it.
    Unoccupied voxels have value -1.

    Parameters
    ----------
    placements : list[Placement]
        Current placement list
    catalog : Catalog
        Part catalog
    grid_shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz)

    Returns
    -------
    np.ndarray
        int32 array of shape grid_shape, -1 for empty voxels
    """
    nx, ny, nz = grid_shape
    owner = np.full(grid_shape, -1, dtype=np.int32)
    for i, p in enumerate(placements):
        if p is None:
            continue
        part = catalog.get_part(p.part_id)
        w, d = part.size_studs
        if p.rotation in (90, 270):
            w, d = d, w
        h = part.height_plates
        x_end = min(p.x + w, nx)
        y_end = min(p.y + d, ny)
        z_end = min(p.z + h, nz)
        owner[p.x:x_end, p.y:y_end, p.z:z_end] = i
    return owner


def _identify_stable_placements(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy,
) -> tuple[set[int], np.ndarray]:
    """Identify which placements are structurally stable.

    Processes parts bottom-to-top.  A part is stable if it sits on the ground
    or has adequate support from already-confirmed stable parts below.

    Parameters
    ----------
    placements : list[Placement]
        Current placement list
    catalog : Catalog
        Part catalog
    grid_shape : tuple[int, int, int]
        Grid dimensions
    policy : BuildPolicy
        Buildability policy

    Returns
    -------
    tuple[set[int], np.ndarray]
        (stable_indices, stable_occ) where stable_indices is the set of
        placement indices that are stable, and stable_occ is the occupancy
        grid containing only stable parts.
    """
    stable_occ = np.zeros(grid_shape, dtype=bool)
    stable_indices: set[int] = set()

    indexed = list(enumerate(placements))
    indexed.sort(key=lambda pair: (pair[1].z, pair[0]))

    for original_idx, placement in indexed:
        is_supported, _, _ = _check_part_support(
            placement, catalog, stable_occ, policy
        )
        if is_supported:
            _stamp_part(placement, catalog, stable_occ, value=True)
            stable_indices.add(original_idx)

    return stable_indices, stable_occ

def _repair_by_lateral_merge(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy,
    target_occ: np.ndarray | None = None,
    max_merges: int = 2000,
) -> tuple[list, int]:
    """Tier 1 repair: bridge floating columns to stable ones by replacing
    groups of adjacent 1x1 parts with wider catalog parts.

    This is **geometry-preserving** — the same voxels remain occupied, only
    part boundaries change.  Any non-slope catalog part wider than 1x1 is a
    candidate (plates, bricks, any size).

    Algorithm overview
    ------------------
    For each pass:

    1. Identify stable vs unstable placements (bottom-up recursive stability).
    2. Build a volumetric owner grid (``owner[x,y,z] -> placement_index``).
    3. Collect *bridge targets* — every (x, y, z) voxel belonging to an
       unstable 1x1 part.  Sort them by proximity to the nearest stable
       column (closest first), then by z ascending.  Processing the
       easiest-to-reach columns first maximises cascading: each newly
       stabilised column becomes an anchor for its neighbours.
    4. For each bridge target try every merge-capable catalog part at every
       valid offset / rotation.  A merge is valid when:
       - every voxel in the merge part's 3-D volume is owned by a 1x1 part,
       - at least one owner is **stable** (the anchor),
       - at least one owner is **unstable** (the beneficiary),
       - no owner has already been consumed by a prior merge this pass.
    5. On a successful merge, **optimistically propagate stability**: mark
       the merged region (and the full column above it) as stable in
       ``stable_occ`` so that later merges in the *same* pass can use it as
       an anchor.  This dramatically increases merge yield compared to
       waiting for the next pass.
    6. After all merges in a pass, rebuild the placement list (remove
       consumed parts, add merge parts + residual 1x1 plates for z-levels
       not covered by the merge part) and repeat.

    Parameters
    ----------
    placements : list[Placement]
        Current placement list.
    catalog : Catalog
        Part catalog — only parts already in the catalog are used.
    grid_shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz).
    policy : BuildPolicy
        Buildability policy.
    target_occ : np.ndarray, optional
        Target occupancy (unused — merges are geometry-preserving).
    max_merges : int
        Maximum total merge operations across all passes.

    Returns
    -------
    tuple[list, int]
        (new_placements, total_merges_performed)
    """
    from rubric.pack.pack_1x1 import Placement

    merge_parts = _find_merge_parts(catalog)
    if not merge_parts:
        logger.debug("No merge-capable parts in catalog; skipping lateral merge")
        return placements, 0

    has_1x1_plate = "plate_1x1x1" in set(catalog.part_ids)

    working = list(placements)
    total_merges = 0
    max_passes = 15
    nx, ny, nz = grid_shape

    for pass_num in range(max_passes):
        # ── 1. Find violations ───────────────────────────────────────
        report = analyze_buildability(working, catalog, grid_shape, policy)
        violations = report.unsupported_parts + report.cantilever_violations
        if not violations:
            break

        # ── 2. Build spatial indexes ─────────────────────────────────
        stable_set, stable_occ = _identify_stable_placements(
            working, catalog, grid_shape, policy
        )
        owner_grid = _build_owner_grid(working, catalog, grid_shape)

        # ── 3. Build column-level stability map ──────────────────────
        stable_cols: set[tuple[int, int]] = set()
        for idx in stable_set:
            p = working[idx]
            stable_cols.add((p.x, p.y))

        # ── 4. Collect bridge targets and sort by proximity ──────────
        # For each violation that is a 1x1 part, emit one target per
        # z-level the part covers.
        targets: list[tuple[int, int, int, int]] = []  # (dist, z, vidx, z_level)

        for vidx in violations:
            vp = working[vidx]
            vpart = catalog.get_part(vp.part_id)
            if vpart.size_studs != (1, 1):
                continue

            # Manhattan distance to nearest stable column
            min_dist = nx + ny  # upper bound
            for sc in stable_cols:
                d = abs(vp.x - sc[0]) + abs(vp.y - sc[1])
                if d < min_dist:
                    min_dist = d
                    if d == 1:
                        break  # Can't get closer

            for z_level in range(vp.z, min(vp.z + vpart.height_plates, nz)):
                targets.append((min_dist, z_level, vidx, z_level))

        # Sort: closest to stable first, then lowest z first
        targets.sort(key=lambda t: (t[0], t[1], t[2]))

        # ── 5. Try merges at each target ─────────────────────────────
        consumed: set[int] = set()
        new_parts: list = []
        merges_this_pass = 0
        # Track which (vidx, z_level) combos we already tried/merged
        merged_targets: set[tuple[int, int]] = set()

        for (_dist, _z, vidx, z_target) in targets:
            if vidx in consumed:
                continue
            if (vidx, z_target) in merged_targets:
                continue
            if total_merges + merges_this_pass >= max_merges:
                break

            vp = working[vidx]
            merged = False

            # Try each merge part (sorted smallest footprint first)
            for mpart in merge_parts:
                if merged:
                    break

                mh = mpart.height_plates

                for rotation in mpart.rotations:
                    if merged:
                        break
                    mw, md = mpart.size_studs
                    if rotation in (90, 270):
                        mw, md = md, mw

                    # Try every offset that places the violation within
                    # the merge part's footprint.
                    for ox in range(mw):
                        if merged:
                            break
                        for oy in range(md):
                            if merged:
                                break
                            mx = vp.x - ox
                            my = vp.y - oy
                            # Align z so z_target falls within the
                            # merge part's height.
                            for oz in range(mh):
                                if merged:
                                    break
                                mz = z_target - oz
                                if mz < 0 or mz + mh > nz:
                                    continue
                                if mx < 0 or my < 0:
                                    continue
                                if mx + mw > nx or my + md > ny:
                                    continue

                                # ── 3-D volume check via owner grid ──
                                vol = owner_grid[
                                    mx : mx + mw,
                                    my : my + md,
                                    mz : mz + mh,
                                ]

                                # Every voxel must be owned by some part
                                if (vol < 0).any():
                                    continue

                                unique_owners = set(int(v) for v in vol.flat)

                                # None already consumed
                                if unique_owners & consumed:
                                    continue

                                # All owners must be 1x1 parts
                                all_1x1 = True
                                has_stable = False
                                has_unstable = False
                                for pidx in unique_owners:
                                    pp = working[pidx]
                                    ppart = catalog.get_part(pp.part_id)
                                    if ppart.size_studs != (1, 1):
                                        all_1x1 = False
                                        break
                                    if pidx in stable_set:
                                        has_stable = True
                                    else:
                                        has_unstable = True

                                if not all_1x1:
                                    continue
                                if not has_stable or not has_unstable:
                                    continue

                                # ── Pre-check: would the merged part
                                # pass the support check?  Merges that
                                # create parts failing support/cantilever
                                # destabilise previously-stable columns
                                # and cascade into unnecessary Tier 3
                                # anchor columns.
                                if mz > 0:
                                    pre_below = stable_occ[
                                        mx : min(mx + mw, nx),
                                        my : min(my + md, ny),
                                        mz - 1,
                                    ]
                                    pre_foot = pre_below.shape[0] * pre_below.shape[1]
                                    pre_sup = int(pre_below.sum())
                                    pre_frac = (
                                        pre_sup / pre_foot if pre_foot > 0 else 0.0
                                    )
                                    if pre_frac < policy.min_supported_stud_fraction:
                                        if (
                                            not policy.allow_cantilever
                                            or pre_sup == 0
                                        ):
                                            continue
                                        pre_cant = _max_chebyshev_distance(
                                            pre_below
                                        )
                                        _is_plate = mh == 1
                                        _cant_lim = (
                                            policy.cantilever_max_studs_plate
                                            if _is_plate
                                            else policy.cantilever_max_studs_brick
                                        )
                                        if pre_cant > _cant_lim:
                                            continue

                                # ── Valid merge — execute ────────────
                                consumed.update(unique_owners)

                                # Pick colour from the stable anchor
                                color = vp.color_id
                                for pidx in unique_owners:
                                    if pidx in stable_set:
                                        color = working[pidx].color_id
                                        break

                                # Add the merge part
                                new_parts.append(
                                    Placement(
                                        part_id=mpart.id,
                                        x=mx,
                                        y=my,
                                        z=mz,
                                        rotation=rotation,
                                        color_id=color,
                                    )
                                )

                                # Decompose consumed parts: add 1x1
                                # plates for z-levels NOT covered by
                                # the merge part.
                                if has_1x1_plate:
                                    for pidx in unique_owners:
                                        pp = working[pidx]
                                        ppart = catalog.get_part(pp.part_id)
                                        ph = ppart.height_plates
                                        for zz in range(pp.z, pp.z + ph):
                                            if mz <= zz < mz + mh:
                                                continue  # covered
                                            new_parts.append(
                                                Placement(
                                                    part_id="plate_1x1x1",
                                                    x=pp.x,
                                                    y=pp.y,
                                                    z=zz,
                                                    rotation=0,
                                                    color_id=pp.color_id,
                                                )
                                            )

                                merges_this_pass += 1
                                merged = True

                                # ── Optimistic stability propagation ─
                                # Mark the merged region as stable so
                                # later merges in this pass can anchor
                                # to it.
                                x_end = min(mx + mw, nx)
                                y_end = min(my + md, ny)
                                z_end = min(mz + mh, nz)
                                stable_occ[mx:x_end, my:y_end, mz:z_end] = True

                                # Also propagate upward: if we just
                                # stabilised a region, parts sitting
                                # directly above it are now supported.
                                # Walk up each column in the footprint
                                # and mark occupied voxels as stable as
                                # long as there is continuous support.
                                for cx in range(mx, x_end):
                                    for cy in range(my, y_end):
                                        for cz in range(z_end, nz):
                                            oi = owner_grid[cx, cy, cz]
                                            if oi < 0:
                                                break  # gap — stop
                                            # Mark this voxel stable
                                            stable_occ[cx, cy, cz] = True
                                            stable_set.add(oi)

                                # Mark all owners in the merge as stable
                                stable_set.update(unique_owners)

            merged_targets.add((vidx, z_target))

        if merges_this_pass == 0:
            break

        # ── Rebuild placement list ───────────────────────────────────
        new_working = [p for i, p in enumerate(working) if i not in consumed]
        new_working.extend(new_parts)
        working = new_working
        total_merges += merges_this_pass

        logger.info(
            "Lateral merge pass %d: %d merges (%d violations at start)",
            pass_num + 1,
            merges_this_pass,
            len(violations),
        )

    return working, total_merges


# ---------------------------------------------------------------------------
# Tier 2 repair — minimum-path bridging
# ---------------------------------------------------------------------------


def _repair_by_bridging(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy,
    target_occ: np.ndarray | None = None,
    max_bridges: int = 500,
) -> tuple[list, int]:
    """Tier 2 repair: add minimal bridge parts to connect floating columns
    to nearby stable columns.

    Unlike Tier 1 (lateral merge) which only rearranges existing parts,
    Tier 2 **adds** new parts — but only the minimum needed to create a
    structural path.  This is much less invasive than Tier 3 (full anchor
    columns to ground).

    Algorithm
    ---------
    For each remaining unstable column:

    1. BFS in the XY plane to find the nearest stable column.
    2. Along the shortest path, at the lowest z-level of the unstable
       column, fill any empty intermediate cells with 1x1 plate columns
       from the ground (or nearest stable z below) up to the bridge level.
    3. After filling, run Tier 1 lateral merge again to structurally
       connect the new columns to their neighbours via wider parts.

    Parameters
    ----------
    placements : list[Placement]
        Current placement list.
    catalog : Catalog
        Part catalog.
    grid_shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz).
    policy : BuildPolicy
        Buildability policy.
    target_occ : np.ndarray, optional
        Target occupancy grid.
    max_bridges : int
        Maximum bridge parts to add.

    Returns
    -------
    tuple[list, int]
        (new_placements, total_bridge_parts_added)
    """
    from collections import deque

    from rubric.pack.pack_1x1 import Placement

    merge_parts = _find_merge_parts(catalog)
    if not merge_parts:
        return placements, 0

    # Need 1x1 plates for bridge columns
    has_1x1_plate = "plate_1x1x1" in set(catalog.part_ids)
    if not has_1x1_plate:
        return placements, 0

    working = list(placements)
    total_added = 0
    nx, ny, nz = grid_shape
    max_bridge_dist = 4  # Don't bridge if stable column is > 4 cells away

    for pass_num in range(3):
        report = analyze_buildability(working, catalog, grid_shape, policy)
        violations = report.unsupported_parts + report.cantilever_violations
        if not violations:
            break

        stable_set, _stable_occ = _identify_stable_placements(
            working, catalog, grid_shape, policy
        )
        placed_occ = build_placed_occ(working, catalog, grid_shape)

        # Build column maps
        stable_cols: set[tuple[int, int]] = set()
        for idx in stable_set:
            p = working[idx]
            stable_cols.add((p.x, p.y))

        unstable_cols: dict[tuple[int, int], int] = {}  # col -> min z
        for vidx in violations:
            p = working[vidx]
            col = (p.x, p.y)
            if col not in unstable_cols or p.z < unstable_cols[col]:
                unstable_cols[col] = p.z

        # Occupied columns (have any part)
        occupied_cols: set[tuple[int, int]] = set()
        for p in working:
            if p is not None:
                occupied_cols.add((p.x, p.y))

        added_this_pass = 0

        # Sort unstable columns by min distance to stable (closest first)
        def _min_stable_dist(col: tuple[int, int]) -> int:
            best = nx + ny
            for sc in stable_cols:
                d = abs(col[0] - sc[0]) + abs(col[1] - sc[1])
                if d < best:
                    best = d
            return best

        for ucol in sorted(unstable_cols.keys(), key=_min_stable_dist):
            if total_added + added_this_pass >= max_bridges:
                break

            ux, uy = ucol
            uz_min = unstable_cols[ucol]

            # BFS to find nearest stable column
            visited: dict[tuple[int, int], tuple[int, int] | None] = {ucol: None}
            queue: deque[tuple[int, int]] = deque([ucol])
            found_stable: tuple[int, int] | None = None

            while queue and found_stable is None:
                cx, cy = queue.popleft()
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nbx, nby = cx + dx, cy + dy
                    if nbx < 0 or nby < 0 or nbx >= nx or nby >= ny:
                        continue
                    nb = (nbx, nby)
                    if nb in visited:
                        continue
                    # Distance check
                    dist = abs(nbx - ux) + abs(nby - uy)
                    if dist > max_bridge_dist:
                        continue
                    visited[nb] = (cx, cy)
                    if nb in stable_cols:
                        found_stable = nb
                        break
                    queue.append(nb)

            if found_stable is None:
                continue

            # Reconstruct path from unstable to stable
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = found_stable
            while cur is not None:
                path.append(cur)
                cur = visited[cur]
            path.reverse()  # unstable -> ... -> stable

            if len(path) <= 2:
                # Adjacent — Tier 1 should have handled this, skip
                continue

            # Fill intermediate cells with 1x1 plate columns
            # Bridge z-level: the lowest z of the unstable column
            bridge_z = uz_min
            for step_col in path[1:-1]:  # Skip endpoints
                bx, by = step_col
                if (bx, by) in occupied_cols:
                    continue  # Already has parts, no need to add

                # Add plates from ground (z=0) up to bridge_z
                for bz in range(0, bridge_z + 1):
                    if bz >= nz:
                        break
                    if placed_occ[bx, by, bz]:
                        continue  # Already occupied
                    if total_added + added_this_pass >= max_bridges:
                        break

                    bridge_part = Placement(
                        part_id="plate_1x1x1",
                        x=bx,
                        y=by,
                        z=bz,
                        rotation=0,
                        color_id=(
                            working[violations[0]].color_id if violations else 15
                        ),
                    )
                    working.append(bridge_part)
                    _stamp_part(bridge_part, catalog, placed_occ, value=True)
                    added_this_pass += 1
                    occupied_cols.add((bx, by))

        total_added += added_this_pass

        if added_this_pass == 0:
            break

        logger.info(
            "Bridge pass %d: added %d bridge parts (%d violations at start)",
            pass_num + 1,
            added_this_pass,
            len(violations),
        )

        # After adding bridge columns, run Tier 1 lateral merge to
        # structurally connect them to their neighbours.
        working, extra_merges = _repair_by_lateral_merge(
            working,
            catalog,
            grid_shape,
            policy,
            target_occ,
            max_merges=500,
        )
        if extra_merges > 0:
            logger.info(
                "Post-bridge lateral merge: %d additional merges", extra_merges
            )

    return working, total_added


# ---------------------------------------------------------------------------
# Repair: Tier 1 (lateral merge) + Tier 2 (bridge) + Tier 3 (anchors)
# ---------------------------------------------------------------------------


def repair_model(
    placements: list,
    catalog,
    grid_shape: tuple[int, int, int],
    policy: BuildPolicy | None = None,
    target_occ: np.ndarray | None = None,
) -> tuple[list, BuildabilityReport]:
    """Attempt to repair buildability violations.

    The repair proceeds in three tiers, from least to most invasive:

    **Tier 1 — Lateral merge (geometry-preserving)**

    Replace groups of adjacent 1x1 parts with wider catalog parts to create
    structural connections between floating and grounded columns.  This does
    not add or remove any voxels — only part boundaries change.

    **Tier 2 — Minimum-path bridging (minimal geometry addition)**

    For remaining violations, find the shortest path in XY from each
    unstable column to the nearest stable column.  Fill empty intermediate
    cells with 1x1 plate columns to create stepping stones, then run
    Tier 1 again to structurally connect them.

    **Tier 3 — Anchor columns (fallback, adds geometry)**

    For any remaining violations, add columns of 1x1 plates from the
    unsupported part down to the ground or nearest stable layer.

    Parameters
    ----------
    placements : list[Placement]
        Original placements.
    catalog : Catalog
        Part catalog.
    grid_shape : tuple[int, int, int]
        Grid dimensions.
    policy : BuildPolicy, optional
        Buildability policy.
    target_occ : np.ndarray, optional
        Target occupancy (to avoid adding parts outside desired region).

    Returns
    -------
    tuple[list, BuildabilityReport]
        (repaired_placements, final_report)
    """
    if policy is None:
        policy = BuildPolicy.balanced()

    if not policy.allow_repairs:
        report = analyze_buildability(placements, catalog, grid_shape, policy)
        return placements, report

    from rubric.pack.pack_1x1 import Placement

    # ── Tier 1: Lateral merge (geometry-preserving) ──────────────────
    repaired, total_lateral_merges = _repair_by_lateral_merge(
        placements,
        catalog,
        grid_shape,
        policy,
        target_occ,
        max_merges=max(policy.max_repair_parts * 5, 2000),
    )

    if total_lateral_merges > 0:
        logger.info(
            "Tier 1 lateral merge: %d merges performed", total_lateral_merges
        )

    # Check if Tier 1 was sufficient
    mid_report = analyze_buildability(repaired, catalog, grid_shape, policy)
    if mid_report.is_buildable:
        mid_report.lateral_merges = total_lateral_merges
        logger.info("Tier 1 fully resolved all violations")
        return repaired, mid_report

    # ── Tier 2: Minimum-path bridging (DISABLED) ────────────────────
    # Tier 2 adds standalone 1x1 plate columns in empty space between
    # unstable and stable columns, hoping Tier 1 will merge them.  In
    # practice the available catalog parts are rarely the right size to
    # bridge the gap, so the columns remain as visible scaffolding that
    # was never present in the original model.  Disabled until the
    # algorithm can guarantee structural connection before adding parts.
    total_bridge_parts = 0

    # ── Connectivity relaxation ──────────────────────────────────────
    # Before Tier 3 anchor columns, check which violations are
    # connected to the stable structure through a chain of occupied
    # voxels (6-connectivity: +/-x, +/-y, +/-z).
    #
    # Hanging structures (e.g. an elephant trunk, tail) are physically
    # connected to the body but flagged as unsupported because the
    # bottom-up analysis only checks support from below (z-1).  These
    # parts ARE buildable -- they can be attached from above during
    # construction -- and should NOT receive anchor columns.
    #
    # Only truly *disconnected* violations (isolated from any stable
    # part) proceed to Tier 3.
    from collections import deque as _deque

    def _flood_fill_reachable(grid_shape_ff, placed_ff, stable_ff):
        """BFS from stable+occupied voxels through all occupied voxels."""
        gx, gy, gz = grid_shape_ff
        reach = np.zeros(grid_shape_ff, dtype=bool)
        seeds = np.argwhere(stable_ff & placed_ff)
        q: _deque[tuple[int, int, int]] = _deque()
        for s in seeds:
            sx, sy, sz = int(s[0]), int(s[1]), int(s[2])
            reach[sx, sy, sz] = True
            q.append((sx, sy, sz))
        dirs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                (0, -1, 0), (0, 0, 1), (0, 0, -1))
        while q:
            cx, cy, cz = q.popleft()
            for dx, dy, dz in dirs:
                ex, ey, ez = cx + dx, cy + dy, cz + dz
                if (
                    0 <= ex < gx
                    and 0 <= ey < gy
                    and 0 <= ez < gz
                    and placed_ff[ex, ey, ez]
                    and not reach[ex, ey, ez]
                ):
                    reach[ex, ey, ez] = True
                    q.append((ex, ey, ez))
        return reach

    def _is_part_reachable(placement_r, catalog_r, reachable_r, grid_shape_r):
        """True if every voxel of *placement_r* is in *reachable_r*."""
        pr = catalog_r.get_part(placement_r.part_id)
        pw, pd = pr.size_studs
        if placement_r.rotation in (90, 270):
            pw, pd = pd, pw
        ph = pr.height_plates
        gx, gy, gz = grid_shape_r
        for ddx in range(pw):
            for ddy in range(pd):
                for ddz in range(ph):
                    px = placement_r.x + ddx
                    py = placement_r.y + ddy
                    pz = placement_r.z + ddz
                    if (
                        px < gx
                        and py < gy
                        and pz < gz
                        and not reachable_r[px, py, pz]
                    ):
                        return False
        return True

    _conn_report = analyze_buildability(repaired, catalog, grid_shape, policy)
    _conn_violations = (
        _conn_report.unsupported_parts + _conn_report.cantilever_violations
    )

    _has_disconnected = False

    if _conn_violations:
        _placed_c = build_placed_occ(repaired, catalog, grid_shape)
        _stable_c = _build_stable_occ(repaired, catalog, grid_shape, policy)
        _reachable = _flood_fill_reachable(grid_shape, _placed_c, _stable_c)

        _connected_count = 0
        for _vidx in _conn_violations:
            if _is_part_reachable(repaired[_vidx], catalog, _reachable,
                                  grid_shape):
                _connected_count += 1
            else:
                _has_disconnected = True

        if _connected_count > 0:
            logger.info(
                "Connectivity relaxation: %d of %d violations are connected "
                "to stable structure (skipping Tier 3 for these)",
                _connected_count,
                len(_conn_violations),
            )

    if not _conn_violations:
        # No violations at all
        _conn_report.lateral_merges = total_lateral_merges
        _conn_report.bridges_added = total_bridge_parts
        return repaired, _conn_report

    if not _has_disconnected:
        # All violations are connected to stable structure -- skip Tier 3
        logger.info(
            "All %d remaining violations are connected to stable "
            "structure; no Tier 3 anchors needed",
            len(_conn_violations),
        )
        _conn_report.lateral_merges = total_lateral_merges
        _conn_report.bridges_added = total_bridge_parts
        return repaired, _conn_report

    # ── Tier 3: Anchor columns (disconnected violations only) ────────
    total_anchors_added = 0
    max_passes = 3

    plate_part_id = _find_anchor_part(catalog)
    if plate_part_id is None:
        logger.warning("No plate parts available for anchor repairs")
        report = analyze_buildability(repaired, catalog, grid_shape, policy)
        report.lateral_merges = total_lateral_merges
        report.bridges_added = total_bridge_parts
        return repaired, report

    anchor_part = catalog.get_part(plate_part_id)
    aw, ah = anchor_part.size_studs
    anchor_h = anchor_part.height_plates

    for pass_num in range(max_passes):
        report = analyze_buildability(repaired, catalog, grid_shape, policy)
        violations = report.unsupported_parts + report.cantilever_violations
        if not violations:
            break

        # Recompute connectivity each pass (anchors from prior passes
        # may have connected previously-disconnected regions).
        _placed_t3 = build_placed_occ(repaired, catalog, grid_shape)
        _stable_t3 = _build_stable_occ(repaired, catalog, grid_shape, policy)
        _reach_t3 = _flood_fill_reachable(grid_shape, _placed_t3, _stable_t3)

        disc_violations = [
            idx for idx in violations
            if not _is_part_reachable(
                repaired[idx], catalog, _reach_t3, grid_shape
            )
        ]

        if not disc_violations:
            logger.info(
                "Tier 3 pass %d: all %d violations are connected; "
                "stopping anchor placement",
                pass_num + 1,
                len(violations),
            )
            break

        logger.info(
            "Tier 3 anchor pass %d: %d disconnected of %d total violations",
            pass_num + 1,
            len(disc_violations),
            len(violations),
        )

        placed_occ = _placed_t3
        stable_occ = _stable_t3

        anchors_this_pass = 0

        for idx in disc_violations:
            if total_anchors_added >= policy.max_repair_parts:
                break

            placement = repaired[idx]
            x, y, z = placement.x, placement.y, placement.z

            if z == 0:
                continue

            # Walk down to find stable support
            anchor_z_start = z - 1
            while anchor_z_start > 0:
                if stable_occ[x : x + aw, y : y + ah, anchor_z_start - 1].any():
                    break
                anchor_z_start -= 1

            for az in range(anchor_z_start, z, anchor_h):
                if total_anchors_added >= policy.max_repair_parts:
                    break
                if (
                    x + aw > grid_shape[0]
                    or y + ah > grid_shape[1]
                    or az + anchor_h > grid_shape[2]
                ):
                    break
                if placed_occ[x : x + aw, y : y + ah, az : az + anchor_h].any():
                    continue

                if target_occ is not None:
                    column_has_target = target_occ[x : x + aw, y : y + ah, :].any()
                    if not column_has_target:
                        continue

                anchor = Placement(
                    part_id=plate_part_id,
                    x=x,
                    y=y,
                    z=az,
                    rotation=0,
                    color_id=placement.color_id,
                )
                repaired.append(anchor)
                _stamp_part(anchor, catalog, placed_occ, value=True)
                _stamp_part(anchor, catalog, stable_occ, value=True)
                total_anchors_added += 1
                anchors_this_pass += 1

        logger.info(
            "Tier 3 anchor pass %d: added %d anchors",
            pass_num + 1,
            anchors_this_pass,
        )

        if anchors_this_pass == 0:
            break

    # ── Final report ─────────────────────────────────────────────────
    final_report = analyze_buildability(repaired, catalog, grid_shape, policy)
    final_report.anchors_added = total_anchors_added
    final_report.bridges_added = total_bridge_parts
    final_report.lateral_merges = total_lateral_merges

    logger.info(
        "Repair complete: %d lateral merges, %d bridge parts, %d anchors; "
        "%d unsupported + %d cantilever violations remain",
        total_lateral_merges,
        total_bridge_parts,
        total_anchors_added,
        len(final_report.unsupported_parts),
        len(final_report.cantilever_violations),
    )

    return repaired, final_report
