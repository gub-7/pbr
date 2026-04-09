"""Assign build order, visualization modes, and camera angles to steps.

Each :class:`BuildStep` produced by :mod:`decompose` is wrapped in an
:class:`OrderedStep` that carries:

* a sequential step number,
* a :class:`VizMode` controlling how the render is composed,
* the indices of previously-placed steps that provide visual context,
* one or two camera azimuth angles for dual-angle rendering.
"""

from __future__ import annotations

import enum
import logging
import math
from dataclasses import dataclass, field

from rubric.catalog.catalog import Catalog
from rubric.instructions.decompose import (
    BuildStep,
    _build_stud_graph,
    _get_rotated_dims,
    _placement_voxels,
)
from rubric.instructions.visibility import select_best_angles
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# Once 70 % of parts are placed, switch to FULL_HIGHLIGHT mode.
FULL_MODEL_THRESHOLD = 0.70


class VizMode(enum.Enum):
    """How a step should be rendered."""
    ISOLATED = "isolated"
    WITH_CONTEXT = "with_context"
    FULL_HIGHLIGHT = "full_highlight"


@dataclass
class OrderedStep:
    """A build step enriched with ordering and visualisation metadata."""
    step_number: int
    build_step: BuildStep
    viz_mode: VizMode
    context_step_indices: list[int]
    camera_azimuth: float
    camera_angles: list[float] = field(default_factory=list)
    use_dual_angles: bool = True


# ------------------------------------------------------------------
# Camera-angle heuristic
# ------------------------------------------------------------------

def _compute_camera_angle(
    step_placements: list[Placement],
    all_placements: list[Placement],
    previous_azimuth: float | None,
) -> float:
    """Pick a camera azimuth that faces the new pieces.

    * Direction from model centroid to step centroid gives a natural
      "look-at" angle.
    * If the vertical offset is large, rotate 90 ° for a better view.
    * Smooth transitions: if the previous azimuth is close, keep it or
      interpolate to avoid jarring camera jumps.
    """
    if not step_placements:
        return previous_azimuth if previous_azimuth is not None else 45.0

    sx = sum(p.x for p in step_placements) / len(step_placements)
    sy = sum(p.y for p in step_placements) / len(step_placements)
    sz = sum(p.z for p in step_placements) / len(step_placements)

    ax = sum(p.x for p in all_placements) / max(len(all_placements), 1)
    ay = sum(p.y for p in all_placements) / max(len(all_placements), 1)
    az_ = sum(p.z for p in all_placements) / max(len(all_placements), 1)

    dx = sx - ax
    dy = sy - ay
    dz = sz - az_

    if abs(dx) < 0.01 and abs(dy) < 0.01:
        optimal = previous_azimuth if previous_azimuth is not None else 45.0
    else:
        optimal = math.degrees(math.atan2(dy, dx)) % 360.0
        if abs(dz) > 2.0:
            optimal = (optimal + 90.0) % 360.0

    if previous_azimuth is not None:
        diff = (optimal - previous_azimuth + 180.0) % 360.0 - 180.0
        if abs(diff) < 30.0:
            return previous_azimuth
        if abs(diff) < 60.0:
            return (previous_azimuth + diff * 0.7) % 360.0

    return optimal


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

def assign_order_and_viz(
    steps: list[BuildStep],
    placements: list[Placement],
    catalog: Catalog,
) -> list[OrderedStep]:
    """Assign sequential order, viz mode, and camera angles to *steps*.

    Uses both voxel adjacency (for context-step identification) and
    **stud connectivity** (primary "connected" signal for viz-mode
    selection).
    """
    if not steps:
        return []

    total_parts = sum(len(s.placement_indices) for s in steps)

    # ---- Pre-compute voxel sets for context identification ------------
    step_voxels: list[set[tuple[int, int, int]]] = []
    step_neighbors: list[set[tuple[int, int, int]]] = []

    for s in steps:
        voxels: set[tuple[int, int, int]] = set()
        for p in s.placements:
            voxels |= _placement_voxels(p, catalog)
        step_voxels.append(voxels)

        nbrs: set[tuple[int, int, int]] = set()
        for (x, y, z) in voxels:
            for ddx, ddy, ddz in ((1, 0, 0), (-1, 0, 0),
                                   (0, 1, 0), (0, -1, 0),
                                   (0, 0, 1), (0, 0, -1)):
                nb = (x + ddx, y + ddy, z + ddz)
                if nb not in voxels:
                    nbrs.add(nb)
        step_neighbors.append(nbrs)

    # ---- Build stud graph for primary connectivity check --------------
    S = _build_stud_graph(placements, catalog)

    # ---- Walk through steps in order ----------------------------------
    ordered: list[OrderedStep] = []
    placed_step_indices: list[int] = []
    placed_voxels: set[tuple[int, int, int]] = set()
    placed_placement_indices: set[int] = set()   # for stud-graph lookups
    parts_placed = 0
    previous_azimuth: float | None = None
    all_placed_placements: list[Placement] = []

    for si, step in enumerate(steps):
        fraction = parts_placed / total_parts if total_parts else 0.0

        # -- Determine connectivity (stud-primary, voxel-secondary) -----
        is_connected_stud = False
        is_connected_voxel = False
        context_indices: list[int] = []

        if placed_step_indices:
            # Primary: stud connectivity to any previously-placed piece.
            for idx in step.placement_indices:
                if is_connected_stud:
                    break
                for neigh in S.neighbors(idx):
                    if neigh in placed_placement_indices:
                        is_connected_stud = True
                        break

            # Secondary: voxel adjacency for context step identification
            # (which specific previous steps to render as context).
            overlap = step_neighbors[si] & placed_voxels
            if overlap:
                is_connected_voxel = True
                for psi in placed_step_indices:
                    if step_neighbors[si] & step_voxels[psi]:
                        context_indices.append(psi)

        is_connected = is_connected_stud or is_connected_voxel

        # -- Assign viz mode --------------------------------------------
        if si == 0:
            viz_mode = VizMode.ISOLATED
        elif fraction >= FULL_MODEL_THRESHOLD:
            viz_mode = VizMode.FULL_HIGHLIGHT
            context_indices = list(placed_step_indices)
        elif is_connected:
            viz_mode = VizMode.WITH_CONTEXT
        else:
            viz_mode = VizMode.ISOLATED

        # -- Camera angles ----------------------------------------------
        camera_azimuth = _compute_camera_angle(
            step.placements, all_placed_placements or step.placements,
            previous_azimuth,
        )

        # Always compute two angles for dual-angle rendering.
        camera_angles: list[float] = []
        try:
            context_placements: list[Placement] = []
            for ci in context_indices:
                context_placements.extend(steps[ci].placements)
            angles = select_best_angles(
                step.placements,
                context_placements,
                catalog,
                num_angles=2,
                min_separation=90.0,
            )
            if len(angles) >= 2:
                camera_angles = list(angles[:2])
                camera_azimuth = camera_angles[0]
        except Exception:
            logger.debug(
                "Visibility analysis failed for step %d, using fallback.",
                si + 1,
            )

        if len(camera_angles) < 2:
            camera_angles = [
                camera_azimuth,
                (camera_azimuth + 120.0) % 360.0,
            ]

        use_dual_angles = True

        # -- Build OrderedStep ------------------------------------------
        ordered.append(OrderedStep(
            step_number=si + 1,
            build_step=step,
            viz_mode=viz_mode,
            context_step_indices=context_indices,
            camera_azimuth=camera_azimuth,
            camera_angles=camera_angles,
            use_dual_angles=use_dual_angles,
        ))

        # -- Update tracking state --------------------------------------
        parts_placed += len(step.placement_indices)
        placed_step_indices.append(si)
        placed_voxels |= step_voxels[si]
        placed_placement_indices.update(step.placement_indices)
        previous_azimuth = camera_azimuth
        all_placed_placements.extend(step.placements)

    return ordered

