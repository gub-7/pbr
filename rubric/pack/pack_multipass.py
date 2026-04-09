"""Multi-pass packer — 6-phase pipeline.

This module implements the complete rewrite of the multi-pass packing system
with the core innovation of moving color analysis before geometric optimization.

Phase Summary:
1. Ground Truth: 1×1 baseline (perfect geometry)
2. Color & Split: Sample colors, split bricks at color boundaries
3. Overhang Support: Detect voids, add minimal support network
4. Slope Placement: Math-driven surface normal matching
5. Consolidation: Color-aware piece merging
6. Buildability: Final verification (existing system)

Key Design Principles:
- 1×1 first, optimize second
- Color is geometry (color boundaries are structural constraints)
- Overhangs are real (faithfully reproduce voids)
- Slopes are mathematical (surface normal computation)
- Consolidation respects color
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rubric.catalog.catalog import Catalog
from rubric.pack.pack_1x1 import Placement
from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


@dataclass
class MultipassConfig:
    """Configuration for the multi-pass pipeline.

    Parameters
    ----------
    enable_phase1_5_hollowing : bool
        Enable Phase 1.5 (intelligent hollowing for part count reduction)
    enable_phase2_color : bool
        Enable Phase 2 (color sampling and brick-to-plate splitting)
    enable_phase3_overhang : bool
        Enable Phase 3 (overhang detection and support network)
    enable_phase4_slopes : bool
        Enable Phase 4 (slope placement)
    enable_phase5_consolidation : bool
        Enable Phase 5 (color-aware piece consolidation)

    Phase 1.5: Hollowing
    --------------------
    hollow_shell_thickness : int
        Minimum thickness of external shell in voxels (default: 2)
        Higher values = thicker shell = more structural strength
    hollow_enable_supports : bool
        Add vertical support columns in interior (default: True)
    hollow_support_spacing : int
        Place support columns every N studs (default: 4)
    hollow_support_min_height : int
        Only add supports if interior height >= this plates (default: 6)

    Phase 2: Color splitting
    ------------------------
    color_split_delta_e : float
        ΔE threshold to trigger brick→plate split (default: 25.0)
    color_sample_mode : str
        Color sampling strategy: "visible_face" | "centroid" | "multi_face"
    max_plate_ratio : float
        Safety: max fraction of parts that can be plates (0.0-1.0)

    Phase 3: Overhang support
    --------------------------
    void_detection_method : str
        Method for detecting voids: "raytrace" | "sdf_sign" | "occupancy_diff"
    min_void_height_plates : int
        Ignore voids smaller than this (in plates)
    support_color_id : int
        LDraw color code for support parts (default: 71 = Light Bluish Gray)
    support_max_span_studs : int
        Max unsupported horizontal span in studs
    support_column_spacing : int
        Place support columns every N studs
    support_wall_thickness : int
        Min support wall thickness in studs

    Phase 4: Slopes
    ---------------
    slope_angle_tolerance_deg : float
        Angle matching tolerance in degrees
    slope_min_surface_angle_deg : float
        Ignore surfaces flatter than this (degrees from vertical)
    slope_max_surface_angle_deg : float
        Ignore surfaces steeper than this (degrees from vertical)
    slope_extend_beyond_grid : bool
        Allow slopes to add geometry beyond voxel grid

    Phase 5: Consolidation
    ----------------------
    consolidation_strategy : str
        Strategy: "greedy_largest" | "layer_sweep"
    consolidation_min_gain : int
        Only consolidate if replacing ≥N parts

    General
    -------
    default_color : int
        Default LDraw color code (default: 15 = white)
    verbose : bool
        Enable verbose logging
    """

    # Phase toggles
    enable_phase1_5_hollowing: bool = False  # Opt-in for backward compatibility
    enable_phase2_color: bool = True
    enable_phase3_overhang: bool = True
    enable_phase4_slopes: bool = True
    enable_phase5_consolidation: bool = True

    # Phase 1.5: Hollowing
    hollow_shell_thickness: int = 2
    hollow_enable_supports: bool = True
    hollow_support_spacing: int = 4
    hollow_support_min_height: int = 6

    # Phase 2: Color splitting
    color_split_delta_e: float = 25.0
    color_sample_mode: str = "visible_face"  # "visible_face" | "centroid" | "multi_face"
    max_plate_ratio: float = 0.85

    # Phase 3: Overhang support
    void_detection_method: str = "raytrace"  # "raytrace" | "sdf_sign" | "occupancy_diff"
    min_void_height_plates: int = 3
    support_color_id: int = 71  # LDraw Light Bluish Gray
    support_max_span_studs: int = 6
    support_column_spacing: int = 4
    support_wall_thickness: int = 1

    # Phase 4: Slopes
    slope_angle_tolerance_deg: float = 12.0
    slope_min_surface_angle_deg: float = 15.0
    slope_max_surface_angle_deg: float = 75.0
    slope_extend_beyond_grid: bool = True

    # Phase 5: Consolidation
    consolidation_strategy: str = "greedy_largest"  # "greedy_largest" | "layer_sweep"
    consolidation_min_gain: int = 2

    # General
    default_color: int = 15
    verbose: bool = False


@dataclass
class PhaseResult:
    """Result from a single pipeline phase.

    Parameters
    ----------
    phase_name : str
        Name of the phase (e.g., "Phase 1: Ground Truth")
    placements : list[Placement]
        Current placements after this phase
    n_parts : int
        Total number of parts
    n_bricks : int
        Number of brick parts
    n_plates : int
        Number of plate parts
    n_slopes : int
        Number of slope parts
    n_support : int
        Number of support parts
    coverage_pct : float
        Percentage of target voxels covered
    elapsed_sec : float
        Time taken for this phase in seconds
    details : dict[str, Any]
        Phase-specific metrics and details
    """

    phase_name: str
    placements: list[Placement]
    n_parts: int
    n_bricks: int
    n_plates: int
    n_slopes: int
    n_support: int
    coverage_pct: float
    elapsed_sec: float
    details: dict[str, Any] = field(default_factory=dict)

    def log_summary(self) -> None:
        """Log a summary of this phase's results."""
        logger.info(
            "%s complete: %d parts (%d bricks, %d plates, %d slopes, %d support) "
            "— %.1f%% coverage — %.2fs",
            self.phase_name,
            self.n_parts,
            self.n_bricks,
            self.n_plates,
            self.n_slopes,
            self.n_support,
            self.coverage_pct,
            self.elapsed_sec,
        )


# ---------------------------------------------------------------------------
# Phase 1: Ground Truth Geometry (1×1 Baseline)
# ---------------------------------------------------------------------------


def phase1_ground_truth(
    occupancy: np.ndarray,
    catalog: Catalog,
    config: MultipassConfig,
) -> tuple[PlacementGrid, PhaseResult]:
    """Phase 1: Produce geometrically perfect model using only 1×1 bricks and plates.

    This phase produces the quality baseline that all subsequent phases refine.
    The algorithm is identical to pack_1x1():
    - For each (x, y) column, find contiguous vertical runs of occupied voxels
    - Greedily convert each run: as many 3-plate bricks as possible, remainder as plates
    - All parts get color_id = config.default_color (placeholder)

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of shape (nx, ny, nz) where True = occupied voxel
    catalog : Catalog
        Part catalog (must contain brick_1x1x1 and/or plate_1x1x1)
    config : MultipassConfig
        Pipeline configuration

    Returns
    -------
    tuple[PlacementGrid, PhaseResult]
        - PlacementGrid with all 1×1 parts placed
        - PhaseResult with metrics and timing

    Raises
    ------
    ValueError
        If catalog doesn't contain required 1×1 parts
    """
    start_time = time.perf_counter()

    occ = np.asarray(occupancy, dtype=bool)
    nx, ny, nz = occ.shape

    # Create empty placement grid
    grid = PlacementGrid.from_shape((nx, ny, nz))

    # Resolve part definitions from catalog
    has_brick = "brick_1x1x1" in catalog.part_ids
    has_plate = "plate_1x1x1" in catalog.part_ids

    if has_brick:
        brick_def = catalog.get_part("brick_1x1x1")
        brick_h = brick_def.height_plates  # should be 3
    else:
        brick_h = 0

    if has_plate:
        plate_def = catalog.get_part("plate_1x1x1")
        plate_h = plate_def.height_plates  # should be 1
    else:
        plate_h = 0

    if not has_brick and not has_plate:
        raise ValueError("Catalog must contain at least brick_1x1x1 or plate_1x1x1")

    n_bricks = 0
    n_plates = 0
    n_occupied = int(occ.sum())

    if config.verbose:
        logger.info(
            "Phase 1: Packing %d × %d × %d grid (%d occupied voxels)",
            nx,
            ny,
            nz,
            n_occupied,
        )

    # Pack each column
    for x in range(nx):
        for y in range(ny):
            column = occ[x, y, :]
            runs = _find_runs(column)

            for start_z, length in runs:
                z = start_z
                remaining = length

                # Greedily place bricks (3 plates tall) first
                if has_brick and brick_h > 0:
                    while remaining >= brick_h:
                        placement = Placement(
                            part_id="brick_1x1x1",
                            x=x,
                            y=y,
                            z=z,
                            rotation=0,
                            color_id=config.default_color,
                        )
                        grid.place(placement, catalog)
                        n_bricks += 1
                        z += brick_h
                        remaining -= brick_h

                # Fill remainder with plates (1 plate tall)
                if has_plate and plate_h > 0:
                    while remaining >= plate_h:
                        placement = Placement(
                            part_id="plate_1x1x1",
                            x=x,
                            y=y,
                            z=z,
                            rotation=0,
                            color_id=config.default_color,
                        )
                        grid.place(placement, catalog)
                        n_plates += 1
                        z += plate_h
                        remaining -= plate_h

                if remaining > 0:
                    # This shouldn't happen with plate_h=1, but log it
                    logger.warning(
                        "Column (%d, %d): %d plates unplaceable at z=%d", x, y, remaining, z
                    )

    n_total = n_bricks + n_plates

    # Calculate coverage
    covered = n_bricks * brick_h + n_plates * plate_h
    coverage_pct = 100.0 * covered / n_occupied if n_occupied > 0 else 0.0

    elapsed = time.perf_counter() - start_time

    result = PhaseResult(
        phase_name="Phase 1: Ground Truth",
        placements=grid.to_placement_list(),
        n_parts=n_total,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=0,
        n_support=0,
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "n_occupied_voxels": n_occupied,
            "n_covered_voxels": covered,
            "grid_shape": (nx, ny, nz),
        },
    )

    if config.verbose:
        result.log_summary()

    return grid, result


def _find_runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Find contiguous runs of True in a 1D boolean array.

    Parameters
    ----------
    column : np.ndarray
        1D boolean array

    Returns
    -------
    list[tuple[int, int]]
        List of (start_z, length) tuples for each contiguous run
    """
    runs: list[tuple[int, int]] = []
    n = len(column)
    i = 0
    while i < n:
        if column[i]:
            start = i
            while i < n and column[i]:
                i += 1
            runs.append((start, i - start))
        else:
            i += 1
    return runs


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator (Phase 1 only for now)
# ---------------------------------------------------------------------------


@dataclass
class MultipassResult:
    """Complete result from the multi-pass pipeline.

    Parameters
    ----------
    final_placements : list[Placement]
        Final list of placements after all phases
    phase_results : list[PhaseResult]
        Results from each phase
    total_elapsed_sec : float
        Total time for all phases
    config : MultipassConfig
        Configuration used
    """

    final_placements: list[Placement]
    phase_results: list[PhaseResult]
    total_elapsed_sec: float
    config: MultipassConfig

    def log_summary(self) -> None:
        """Log a summary of the complete pipeline."""
        logger.info("=" * 80)
        logger.info("Multi-Pass Pipeline Summary")
        logger.info("=" * 80)
        for result in self.phase_results:
            result.log_summary()
        logger.info("=" * 80)
        logger.info("Total time: %.2fs", self.total_elapsed_sec)
        logger.info("Final part count: %d", len(self.final_placements))
        logger.info("=" * 80)


def pack_multipass(
    occupancy: np.ndarray,
    catalog: Catalog,
    mesh: MeshData = None,
    grid_transform: GridTransform = None,
    palette: Palette = None,
    build_policy: BuildPolicy = None,
    config: MultipassConfig | None = None,
) -> MultipassResult:
    """Run the complete multi-pass pipeline.

    Implements all 6 phases:
    1. Ground Truth: 1×1 baseline (perfect geometry)
    2. Color & Split: Sample colors, split bricks at color boundaries
    3. Overhang Support: Detect voids, add minimal support network
    4. Slope Placement: Math-driven surface normal matching
    5. Consolidation: Color-aware piece merging
    6. Buildability: Final verification and repair

    Parameters
    ----------
    occupancy : np.ndarray
        Boolean array of shape (nx, ny, nz) where True = occupied voxel
    catalog : Catalog
        Part catalog
    mesh : MeshData | None
        Input mesh with texture (required for Phase 2+)
    grid_transform : GridTransform | None
        Grid-to-world coordinate transform (required for Phase 2+)
    palette : Palette | None
        Color palette for quantization (required for Phase 2+)
    build_policy : BuildPolicy | None
        Buildability policy for Phase 6. If None, uses BuildPolicy.balanced()
    config : MultipassConfig | None
        Pipeline configuration. If None, uses default config.

    Returns
    -------
    MultipassResult
        Complete pipeline result with all phase results and final placements
    """
    from rubric.build.buildability import BuildPolicy
    from rubric.color.quantize import Palette
    from rubric.io.mesh_load import GridTransform, MeshData
    from rubric.pack.phase2_color import phase2_color_and_split
    from rubric.pack.phase3_overhang import phase3_overhang_support
    from rubric.pack.phase4_slopes import phase4_slope_placement
    from rubric.pack.phase6_buildability import phase6_buildability

    if config is None:
        config = MultipassConfig()

    if build_policy is None:
        build_policy = BuildPolicy.balanced()

    start_time = time.perf_counter()
    phase_results: list[PhaseResult] = []

    logger.info("Starting Multi-Pass Pipeline")
    if config.verbose:
        logger.info("Config: %s", config)

    # Phase 1.5: Intelligent Hollowing (optional, pre-Phase 1)
    if config.enable_phase1_5_hollowing:
        from rubric.pack.phase1_5_hollowing import phase1_5_hollowing

        hollowing_result = phase1_5_hollowing(
            occupancy=occupancy,
            shell_thickness=config.hollow_shell_thickness,
            enable_structural_supports=config.hollow_enable_supports,
            support_column_spacing=config.hollow_support_spacing,
            support_min_height=config.hollow_support_min_height,
        )
        # Use hollowed occupancy for all downstream phases
        occupancy = hollowing_result.hollowed_occupancy
    else:
        logger.debug("Phase 1.5 (Hollowing) disabled by config")

    # Phase 1: Ground Truth (1×1 baseline)
    grid, phase1_result = phase1_ground_truth(occupancy, catalog, config)
    phase_results.append(phase1_result)

    # Phase 2: Color & Split
    if config.enable_phase2_color:
        if mesh is None or grid_transform is None or palette is None:
            logger.warning(
                "Phase 2 enabled but mesh/grid_transform/palette not provided — skipping Phase 2"
            )
        else:
            phase2_result = phase2_color_and_split(
                grid=grid,
                mesh=mesh,
                grid_transform=grid_transform,
                catalog=catalog,
                palette=palette,
                config=config,
            )
            phase_results.append(phase2_result)
    else:
        logger.info("Phase 2 (Color & Split) disabled by config")

    # Phase 3: Overhang Support
    if config.enable_phase3_overhang:
        phase3_result = phase3_overhang_support(
            grid=grid,
            occupancy=occupancy,
            catalog=catalog,
            config=config,
        )
        phase_results.append(phase3_result)
    else:
        logger.info("Phase 3 (Overhang Support) disabled by config")

    # Phase 4: Slope Placement
    if config.enable_phase4_slopes:
        if mesh is None or grid_transform is None:
            logger.warning(
                "Phase 4 enabled but mesh/grid_transform not provided — skipping Phase 4"
            )
        else:
            phase4_result = phase4_slope_placement(
                grid=grid,
                mesh=mesh,
                grid_transform=grid_transform,
                catalog=catalog,
                config=config,
            )
            phase_results.append(phase4_result)
    else:
        logger.info("Phase 4 (Slope Placement) disabled by config")

    # Phase 5: Consolidation
    if config.enable_phase5_consolidation:
        from rubric.pack.phase5_consolidation import phase5_consolidation

        phase5_result = phase5_consolidation(
            grid=grid,
            catalog=catalog,
            config=config,
        )
        phase_results.append(phase5_result)
    else:
        logger.info("Phase 5 (Consolidation) disabled by config")

    # Phase 6: Buildability Verification
    final_placements, phase6_result = phase6_buildability(
        grid=grid,
        catalog=catalog,
        policy=build_policy,
        config=config,
        target_occ=occupancy,
    )
    phase_results.append(phase6_result)

    total_elapsed = time.perf_counter() - start_time

    result = MultipassResult(
        final_placements=final_placements,
        phase_results=phase_results,
        total_elapsed_sec=total_elapsed,
        config=config,
    )

    if config.verbose:
        result.log_summary()

    return result

