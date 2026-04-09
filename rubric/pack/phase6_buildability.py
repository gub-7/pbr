"""Phase 6: Buildability Verification.

This phase is the final step in the multi-pass V2 pipeline. It verifies that
the model produced by Phases 1-5 is physically buildable and attempts to
repair any violations.

Key Features:
- Uses the existing BuildPolicy + analyze_buildability() + repair_model() system
- No changes to existing buildability code — this is a thin wrapper
- Ensures all parts are supported and connected
- Repairs violations when allowed by policy

Integration:
- Takes PlacementGrid output from Phase 5
- Converts to placement list
- Runs existing buildability analysis
- Optionally repairs violations
- Returns verified placements + buildability report
"""

from __future__ import annotations

import logging
import time

import numpy as np

from rubric.build.buildability import (
    BuildPolicy,
    BuildabilityReport,
    analyze_buildability,
    repair_model,
)
from rubric.catalog.catalog import Catalog
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig, PhaseResult
from rubric.pack.placement_grid import PlacementGrid

logger = logging.getLogger(__name__)


def phase6_buildability(
    grid: PlacementGrid,
    catalog: Catalog,
    policy: BuildPolicy,
    config: MultipassConfig,
    target_occ: np.ndarray | None = None,
) -> tuple[list[Placement], PhaseResult]:
    """Phase 6: Final buildability verification and repair.

    This phase takes the output from Phase 5 (consolidated placements) and:
    1. Runs buildability analysis to check for violations
    2. Attempts to repair violations if policy allows
    3. Returns verified placements and a detailed report

    The phase uses the existing buildability system unchanged. It is a thin
    wrapper that integrates the system into the multi-pass V2 pipeline.

    Parameters
    ----------
    grid : PlacementGrid
        Placement grid from Phase 5 with consolidated parts
    catalog : Catalog
        Part catalog for looking up dimensions
    policy : BuildPolicy
        Buildability policy defining requirements and repair behavior
    config : MultipassConfig
        Pipeline configuration (for verbose logging)
    target_occ : np.ndarray, optional
        Target occupancy grid to avoid adding parts outside desired region.
        If None, repairs can place parts anywhere within grid bounds.

    Returns
    -------
    tuple[list[Placement], PhaseResult]
        - Final verified/repaired placements
        - PhaseResult with metrics and buildability report

    Notes
    -----
    The buildability system checks:
    - **Connectivity**: Model must be a single connected component (or within policy limits)
    - **Support**: Each part must have adequate support below (ground or other parts)
    - **Cantilever**: Unsupported spans must be within policy limits

    Repair strategies (when policy.allow_repairs is True):
    - **Anchor plates**: Add plates below unsupported parts
    - **Bridges**: Connect disconnected components (basic implementation)

    Examples
    --------
    >>> from rubric.build.buildability import BuildPolicy
    >>> policy = BuildPolicy.balanced()
    >>> placements, result = phase6_buildability(grid, catalog, policy, config)
    >>> print(result.details['buildability_report'].summary())
    Buildability Report:
      Components: 1
      Unsupported parts: 0
      Status: PASS
    """
    start_time = time.perf_counter()

    if config.verbose:
        logger.info("=" * 80)
        logger.info("Phase 6: Buildability Verification")
        logger.info("=" * 80)
        logger.info("Policy: %s", policy)

    # Convert PlacementGrid to placement list
    placements_before = grid.to_placement_list()
    n_parts_before = len(placements_before)

    if config.verbose:
        logger.info("Analyzing %d parts for buildability...", n_parts_before)

    # Run buildability analysis
    initial_report = analyze_buildability(
        placements=placements_before,
        catalog=catalog,
        grid_shape=grid.shape,
        policy=policy,
    )

    if config.verbose:
        logger.info("Initial analysis:")
        logger.info("  Components: %d", initial_report.n_components)
        logger.info("  Unsupported parts: %d", len(initial_report.unsupported_parts))
        logger.info("  Cantilever violations: %d", len(initial_report.cantilever_violations))
        logger.info("  Unsupported voxels: %d", initial_report.unsupported_voxels)
        logger.info("  Min support fraction: %.3f", initial_report.min_supported_fraction)

    # Determine if repair is needed
    needs_repair = not initial_report.is_buildable

    if needs_repair and policy.allow_repairs:
        if config.verbose:
            logger.info("Model is not buildable — attempting repairs...")

        # Attempt repair
        repaired_placements, final_report = repair_model(
            placements=placements_before,
            catalog=catalog,
            grid_shape=grid.shape,
            policy=policy,
            target_occ=target_occ,
        )

        n_parts_after = len(repaired_placements)
        n_parts_added = n_parts_after - n_parts_before

        if config.verbose:
            logger.info("Repair complete:")
            logger.info("  Parts added: %d", n_parts_added)
            logger.info("  Anchors added: %d", final_report.anchors_added)
            logger.info("  Bridges added: %d", final_report.bridges_added)
            logger.info("  Final unsupported parts: %d", len(final_report.unsupported_parts))
            logger.info("  Final cantilever violations: %d", len(final_report.cantilever_violations))

        placements_final = repaired_placements
        buildability_report = final_report

    elif needs_repair and not policy.allow_repairs:
        if config.verbose:
            logger.warning("Model is not buildable but repairs are disabled by policy")

        placements_final = placements_before
        buildability_report = initial_report

    else:
        if config.verbose:
            logger.info("Model is buildable — no repairs needed")

        placements_final = placements_before
        buildability_report = initial_report

    # Count part types in final placements
    n_bricks = 0
    n_plates = 0
    n_slopes = 0
    n_support = 0

    for p in placements_final:
        part = catalog.get_part(p.part_id)
        height = part.height_plates

        # Classify by type
        if "slope" in p.part_id.lower() or part.type == "slope":
            n_slopes += 1
        elif p.color_id == config.support_color_id:
            # Support parts (identified by color)
            n_support += 1
        elif height == 1:
            n_plates += 1
        else:
            n_bricks += 1

    n_total = len(placements_final)

    # Calculate coverage (from target occupancy if provided)
    if target_occ is not None:
        from rubric.build.buildability import build_placed_occ

        final_occ = build_placed_occ(placements_final, catalog, grid.shape)
        covered_voxels = int((final_occ & target_occ).sum())
        target_voxels = int(target_occ.sum())
        coverage_pct = 100.0 * covered_voxels / target_voxels if target_voxels > 0 else 0.0
    else:
        # No target provided — use 100% as placeholder
        coverage_pct = 100.0

    elapsed = time.perf_counter() - start_time

    # Build phase result
    result = PhaseResult(
        phase_name="Phase 6: Buildability",
        placements=placements_final,
        n_parts=n_total,
        n_bricks=n_bricks,
        n_plates=n_plates,
        n_slopes=n_slopes,
        n_support=n_support,
        coverage_pct=coverage_pct,
        elapsed_sec=elapsed,
        details={
            "buildability_report": buildability_report,
            "n_parts_before": n_parts_before,
            "n_parts_added": n_total - n_parts_before,
            "is_buildable": buildability_report.is_buildable,
            "n_components": buildability_report.n_components,
            "unsupported_parts": len(buildability_report.unsupported_parts),
            "cantilever_violations": len(buildability_report.cantilever_violations),
            "unsupported_voxels": buildability_report.unsupported_voxels,
            "min_supported_fraction": buildability_report.min_supported_fraction,
            "anchors_added": buildability_report.anchors_added,
            "bridges_added": buildability_report.bridges_added,
            "repairs_attempted": needs_repair and policy.allow_repairs,
        },
    )

    if config.verbose:
        logger.info("=" * 80)
        result.log_summary()
        logger.info("Buildability: %s", "PASS ✓" if buildability_report.is_buildable else "FAIL ✗")
        logger.info("=" * 80)

    return placements_final, result

