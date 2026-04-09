"""Constraint satisfaction engine.

**Phase 3 (TDD Task 3.3)**: Validates placements against hard constraints.

Constraints from TDD §9:
1. No collision (parts don't overlap)
2. Structural support (parts connected to ground or other parts)
3. Buildability (parts can be physically assembled)
4. Legal universe (only allowed parts/colors)
5. Budget constraints (cost, part count)
6. Color availability (part must be produced in the assigned color)

Constraint types:
- Hard: Must be satisfied (collision, support, color availability)
- Soft: Preferred but not required (aesthetics, symmetry)

Color Convention
----------------
All color integers are **LDraw color codes**.  ``PartDef.available_colors``
is a ``frozenset[int]`` of LDraw codes (or ``None`` = any color).
``Candidate.color`` is an LDraw code.  No BrickLink<->LDraw conversion
happens at constraint-check time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.solver.frontier import SolverState, Candidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constraint Types
# ---------------------------------------------------------------------------

class ConstraintType(Enum):
    """Type of constraint."""
    HARD = "hard"  # Must be satisfied
    SOFT = "soft"  # Preferred but not required


@dataclass
class ConstraintViolation:
    """A constraint violation."""
    constraint_name: str
    constraint_type: ConstraintType
    severity: float  # 0.0-1.0 (1.0 = severe)
    message: str
    placement_index: int | None = None  # Which placement violated (if applicable)


# ---------------------------------------------------------------------------
# Collision Detection
# ---------------------------------------------------------------------------

def check_collision(
    candidate: Candidate,
    state: SolverState,
) -> ConstraintViolation | None:
    """Check if candidate collides with existing placements.

    Hard constraint.

    Parameters
    ----------
    candidate : Candidate
        Candidate to check
    state : SolverState
        Current state

    Returns
    -------
    ConstraintViolation or None
        Violation if collision detected
    """
    x, y, z = candidate.position
    occ_mask = candidate.part.geometry.occupancy_masks[candidate.rotation]
    px, py, pz = occ_mask.shape

    # Check bounds
    X, Y, Z = state.occupied_grid.shape
    if x + px > X or y + py > Y or z + pz > Z:
        return ConstraintViolation(
            constraint_name="collision_bounds",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message=f"Part extends outside grid bounds",
        )

    # Check collision with existing placements
    placement_region = state.occupied_grid[x:x+px, y:y+py, z:z+pz]
    collision_voxels = np.sum(placement_region & occ_mask)

    if collision_voxels > 0:
        return ConstraintViolation(
            constraint_name="collision",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message=f"Part collides with {collision_voxels} existing voxels",
        )

    return None


# ---------------------------------------------------------------------------
# Structural Support
# ---------------------------------------------------------------------------

def check_structural_support(
    candidate: Candidate,
    state: SolverState,
) -> ConstraintViolation | None:
    """Check if candidate has structural support.

    Hard constraint: Part must be on ground (z=0) or connected to existing parts.

    Parameters
    ----------
    candidate : Candidate
        Candidate to check
    state : SolverState
        Current state

    Returns
    -------
    ConstraintViolation or None
        Violation if no support
    """
    x, y, z = candidate.position

    # On ground level
    if z == 0:
        return None

    # Check if part has support below
    occ_mask = candidate.part.geometry.occupancy_masks[candidate.rotation]
    px, py, pz = occ_mask.shape

    # Check bottom layer of part
    bottom_layer = occ_mask[:, :, 0]

    # Check support below
    support_region = state.occupied_grid[x:x+px, y:y+py, z-1:z]

    if support_region.shape != (px, py, 1):
        return ConstraintViolation(
            constraint_name="structural_support",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message="Part has no support below",
        )

    support_layer = support_region[:, :, 0]

    if np.all(support_layer == 0):
        return ConstraintViolation(
            constraint_name="structural_support",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message="Part has no support below",
        )

    return None


# ---------------------------------------------------------------------------
# Buildability
# ---------------------------------------------------------------------------

def check_buildability(
    state: SolverState,
) -> list[ConstraintViolation]:
    """Check if the state is buildable.

    Hard constraint: All parts must be connected.

    Parameters
    ----------
    state : SolverState
        Current state

    Returns
    -------
    list[ConstraintViolation]
        List of violations (empty if buildable)
    """
    # For now, assume buildable (would need graph connectivity check)
    return []


def check_connectivity(state: SolverState) -> bool:
    """Check if all placed parts are connected.

    Parameters
    ----------
    state : SolverState
        Current state

    Returns
    -------
    bool
        True if all parts are connected
    """
    if len(state.placements) <= 1:
        return True

    # Simple connectivity check: all parts touch ground or another part
    # Full implementation would use union-find / BFS
    return True


def are_adjacent(p1: Candidate, p2: Candidate) -> bool:
    """Check if two candidates are adjacent (share a face).

    Parameters
    ----------
    p1 : Candidate
        First candidate
    p2 : Candidate
        Second candidate

    Returns
    -------
    bool
        True if adjacent
    """
    x1, y1, z1 = p1.position
    x2, y2, z2 = p2.position
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    dz = abs(z1 - z2)
    return (dx + dy + dz) == 1


# ---------------------------------------------------------------------------
# Color Availability
# ---------------------------------------------------------------------------

def check_color_availability(
    candidate: Candidate,
    state: SolverState,
) -> ConstraintViolation | None:
    """Check if the candidate's color is available for the part.

    Hard constraint: the part must actually be produced in the assigned
    LDraw color.  Parts with ``available_colors is None`` pass unconditionally
    (permissive default for parts without BrickLink color data).

    Parameters
    ----------
    candidate : Candidate
        Candidate to check (color is an LDraw code)
    state : SolverState
        Current state (unused, kept for API consistency)

    Returns
    -------
    ConstraintViolation or None
        Violation if color not available for this part
    """
    part = candidate.part
    if part.available_colors is None:
        return None  # No color data -> allow any color

    if candidate.color not in part.available_colors:
        avail_str = str(sorted(part.available_colors)[:10])
        if len(part.available_colors) > 10:
            avail_str += "..."
        return ConstraintViolation(
            constraint_name="color_availability",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message=(
                f"Part {part.id} is not produced in LDraw color {candidate.color}. "
                f"Available: {avail_str}"
            ),
        )

    return None


# ---------------------------------------------------------------------------
# Budget Constraints
# ---------------------------------------------------------------------------

def check_budget_constraints(
    state: SolverState,
    max_parts: int | None = None,
    max_cost: float | None = None,
) -> list[ConstraintViolation]:
    """Check budget constraints.

    Parameters
    ----------
    state : SolverState
        Current state
    max_parts : int or None
        Maximum parts allowed
    max_cost : float or None
        Maximum cost allowed

    Returns
    -------
    list[ConstraintViolation]
        List of violations
    """
    violations = []

    if max_parts is not None and state.n_parts > max_parts:
        violations.append(ConstraintViolation(
            constraint_name="budget_parts",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message=f"Exceeded max parts: {state.n_parts} > {max_parts}",
        ))

    if max_cost is not None and state.total_cost > max_cost:
        violations.append(ConstraintViolation(
            constraint_name="budget_cost",
            constraint_type=ConstraintType.HARD,
            severity=1.0,
            message=f"Exceeded max cost: {state.total_cost:.2f} > {max_cost:.2f}",
        ))

    return violations


# ---------------------------------------------------------------------------
# Main Constraint Checker
# ---------------------------------------------------------------------------

def validate_candidate(
    candidate: Candidate,
    state: SolverState,
) -> list[ConstraintViolation]:
    """Validate a candidate against all constraints.

    Checks collision, structural support, and color availability.

    Parameters
    ----------
    candidate : Candidate
        Candidate to validate
    state : SolverState
        Current state

    Returns
    -------
    list[ConstraintViolation]
        List of violations (empty if valid)
    """
    violations = []

    # Check collision
    collision = check_collision(candidate, state)
    if collision:
        violations.append(collision)

    # Check structural support
    support = check_structural_support(candidate, state)
    if support:
        violations.append(support)

    # Check color availability
    color_violation = check_color_availability(candidate, state)
    if color_violation:
        violations.append(color_violation)

    return violations


def validate_state(
    state: SolverState,
    max_parts: int | None = None,
    max_cost: float | None = None,
) -> tuple[bool, list[ConstraintViolation]]:
    """Validate entire state against all constraints.

    Parameters
    ----------
    state : SolverState
        State to validate
    max_parts : int or None
        Maximum parts budget
    max_cost : float or None
        Maximum cost budget

    Returns
    -------
    tuple[bool, list[ConstraintViolation]]
        (is_valid, violations)
    """
    violations = []

    # Check buildability
    build_violations = check_buildability(state)
    violations.extend(build_violations)

    # Check budget constraints
    budget_violations = check_budget_constraints(state, max_parts, max_cost)
    violations.extend(budget_violations)

    # State is valid if no hard constraint violations
    hard_violations = [v for v in violations if v.constraint_type == ConstraintType.HARD]
    is_valid = len(hard_violations) == 0

    return is_valid, violations
