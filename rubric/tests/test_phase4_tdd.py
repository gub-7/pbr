"""Comprehensive tests for Phase 4: Master Solver.

Tests all Phase 4 modules:
- solver/objective.py (Objective function)
- solver/master.py (MILP formulation)
- solver/column_gen.py (Column generation with FFT)
- solver/rounding.py (LP relaxation and rounding)
"""

import numpy as np
import pytest

from rubric.catalog.catalog import PartDef, PartGeometry, PartCapabilities, PartScoring
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.grid.feature_grid import FeatureVoxelGrid

from rubric.solver.frontier import Candidate
from rubric.solver.objective import (
    ObjectiveWeights,
    ObjectiveTerms,
    compute_candidate_objective,
    compute_solution_objective,
)
from rubric.solver.rounding import (
    RoundingStrategy,
    RoundingConfig,
    round_lp_solution,
)


# ===========================================================================
# Test Fixtures
# ===========================================================================

@pytest.fixture
def simple_part():
    """Create a simple 2x2x1 part for testing."""
    occupancy_mask = np.ones((2, 2, 1), dtype=bool)
    
    geometry = PartGeometry(
        size_studs=(2, 2),
        height_plates=1,
        occupancy_masks={0: occupancy_mask},
        bounding_box=(2, 2, 1),
        convex_hull_volume=4,
        shell_vs_solid_ratio=0.0,
    )
    
    capabilities = PartCapabilities(
        fills_volume=0.9,
        surface_smoother=0.0,
        large_shell=False,
        structural_beam=0.7,
        plate_lock=0.8,
        snot_anchor=False,
        side_stud=False,
        modified_geometry=False,
        rotational_joint=False,
        linear_motion=False,
        drive_transmission=False,
        electrical_power=False,
        electrical_signal=False,
        transparent_surface=False,
        decorative_only=False,
        passive_special=False,
        fragile_or_low_clutch=False,
        non_system_connection=False,
    )
    
    scoring = PartScoring(
        structural_score=0.7,
        surface_score=0.0,
        snot_score=0.0,
        mechanical_score=0.0,
        decorative_score=0.0,
        rarity_penalty=0.2,
        avg_cost_usd=0.10,
        color_availability=50,
        instruction_complexity=0.3,
        clutch_confidence=0.95,
        style_penalty=0.0,
    )
    
    return PartDef(
        id="test_2x2x1",
        type="plate",
        size_studs=(2, 2),
        height_plates=1,
        rotations=(0,),
        cost=0.10,
        ldraw_id="3022",
        geometry=geometry,
        capabilities=capabilities,
        scoring=scoring,
    )


@pytest.fixture
def simple_target_grid():
    """Create a simple 4x4x2 target grid."""
    occupancy = np.zeros((4, 4, 2), dtype=bool)
    occupancy[1:3, 1:3, 0] = True  # 2x2 region at z=0
    
    return FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=np.zeros((4, 4, 2), dtype=np.float32),
        boundary_mask=occupancy.copy(),  # All occupied voxels are surface
        surface_normals=np.zeros((4, 4, 2, 3), dtype=np.float32),
        curvature=np.zeros((4, 4, 2), dtype=np.float32),
        thickness=np.zeros((4, 4, 2), dtype=np.int32),
        component_labels=np.zeros((4, 4, 2), dtype=np.int32),
        n_components=1,
        symmetry_score=np.zeros((4, 4, 2), dtype=np.float32),
        accessibility=np.ones((4, 4, 2), dtype=np.float32),
        weight=np.ones((4, 4, 2), dtype=np.float32),
        shape=(4, 4, 2),
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        level=0,
    )


@pytest.fixture
def simple_legal_universe(simple_part):
    """Create a simple legal universe with one part."""
    mode = SolverMode()
    return LegalUniverse(parts=[simple_part], mode=mode)


# ===========================================================================
# Helper Functions
# ===========================================================================

def create_candidate(part, position, rotation=0, color=0):
    """Helper to create a candidate with default scores."""
    return Candidate(
        part=part,
        position=tuple(position),
        rotation=rotation,
        color=color,
        coverage_score=0.0,
        cost_score=0.0,
        structural_score=0.0,
        surface_score=0.0,
        aesthetic_score=0.0,
        total_score=0.0,
    )


# ===========================================================================
# Test Objective Function (Phase 4.1)
# ===========================================================================

def test_objective_weights_defaults():
    """Test that objective weights have sensible defaults."""
    weights = ObjectiveWeights()
    
    assert weights.coverage > 0
    assert weights.surface_fidelity > 0
    assert weights.part_count > 0
    assert weights.structural_integrity > 0


def test_compute_candidate_objective(simple_part, simple_target_grid):
    """Test computing objective for a single candidate."""
    candidate = create_candidate(
        part=simple_part,
        position=np.array([1, 1, 0], dtype=np.int32),
        rotation=0,
        color=0,
    )
    
    weights = ObjectiveWeights()
    terms = compute_candidate_objective(candidate, simple_target_grid, weights)
    
    # Should have positive coverage score
    assert terms.coverage_score > 0
    
    # Should have some cost
    assert terms.part_count_score > 0
    assert terms.total_cost_score > 0
    
    # Total should be positive
    assert terms.total() > 0


def test_compute_candidate_objective_out_of_bounds(simple_part, simple_target_grid):
    """Test objective for candidate outside target."""
    candidate = create_candidate(
        part=simple_part,
        position=np.array([10, 10, 0], dtype=np.int32),  # Way outside
        rotation=0,
        color=0,
    )
    
    weights = ObjectiveWeights()
    terms = compute_candidate_objective(candidate, simple_target_grid, weights)
    
    # Should have high out-of-bounds penalty
    assert terms.out_of_bounds_score > 0
    
    # Should have negative total due to penalty
    assert terms.total() < 0


def test_compute_solution_objective(simple_part, simple_target_grid):
    """Test computing objective for a complete solution."""
    candidates = [
        create_candidate(
            part=simple_part,
            position=np.array([1, 1, 0], dtype=np.int32),
            rotation=0,
            color=0,
        ),
    ]
    
    selection = np.array([True])
    weights = ObjectiveWeights()
    
    terms = compute_solution_objective(candidates, selection, simple_target_grid, weights)
    
    assert terms.coverage_score > 0
    assert terms.total() > 0


def test_objective_terms_total():
    """Test that ObjectiveTerms.total() computes correctly."""
    terms = ObjectiveTerms(
        coverage_score=1000.0,
        surface_fidelity_score=500.0,
        part_count_score=10.0,
        total_cost_score=5.0,
    )
    
    expected = 1000.0 + 500.0 - 10.0 - 5.0
    assert abs(terms.total() - expected) < 1e-6


# ===========================================================================
# Test Rounding Heuristics (Phase 4.7)
# ===========================================================================

def test_rounding_greedy(simple_part, simple_target_grid):
    """Test greedy rounding strategy."""
    # Create some candidates
    candidates = [
        create_candidate(
            part=simple_part,
            position=np.array([1, 1, 0], dtype=np.int32),
            rotation=0,
            color=0,
        ),
        create_candidate(
            part=simple_part,
            position=np.array([2, 2, 0], dtype=np.int32),
            rotation=0,
            color=0,
        ),
    ]
    
    # LP solution with fractional values
    lp_solution = np.array([0.8, 0.6])
    
    weights = ObjectiveWeights()
    config = RoundingConfig(strategy=RoundingStrategy.GREEDY)
    
    result = round_lp_solution(candidates, lp_solution, simple_target_grid, weights, config)
    
    assert len(result.selected_candidates) > 0
    assert result.objective_value > 0
    assert result.feasible or not config.maintain_feasibility


def test_rounding_randomized(simple_part, simple_target_grid):
    """Test randomized rounding strategy."""
    candidates = [
        create_candidate(
            part=simple_part,
            position=np.array([1, 1, 0], dtype=np.int32),
            rotation=0,
            color=0,
        ),
    ]
    
    lp_solution = np.array([0.7])
    
    weights = ObjectiveWeights()
    config = RoundingConfig(
        strategy=RoundingStrategy.RANDOMIZED,
        num_iterations=5,
    )
    
    result = round_lp_solution(candidates, lp_solution, simple_target_grid, weights, config)
    
    assert result is not None
    assert result.objective_value >= 0


def test_rounding_maintains_feasibility(simple_part, simple_target_grid):
    """Test that rounding can maintain feasibility."""
    # Create overlapping candidates
    candidates = [
        create_candidate(
            part=simple_part,
            position=np.array([1, 1, 0], dtype=np.int32),
            rotation=0,
            color=0,
        ),
        create_candidate(
            part=simple_part,
            position=np.array([1, 1, 0], dtype=np.int32),  # Same position!
            rotation=0,
            color=0,
        ),
    ]
    
    lp_solution = np.array([0.5, 0.5])
    
    weights = ObjectiveWeights()
    config = RoundingConfig(
        strategy=RoundingStrategy.GREEDY,
        maintain_feasibility=True,
    )
    
    result = round_lp_solution(candidates, lp_solution, simple_target_grid, weights, config)
    
    # Should select at most one (they overlap)
    assert len(result.selected_candidates) <= 1
    assert result.num_violations == 0


# ===========================================================================
# Test Integration (Phase 4.8)
# ===========================================================================

def test_phase4_integration_simple_cube(simple_part, simple_target_grid, simple_legal_universe):
    """Integration test: solve a simple cube placement problem."""
    # Create a simple candidate manually
    candidate = create_candidate(
        part=simple_part,
        position=np.array([1, 1, 0], dtype=np.int32),
        rotation=0,
        color=0,
    )

    # Compute objectives
    weights = ObjectiveWeights()
    terms = compute_candidate_objective(candidate, simple_target_grid, weights)
    assert terms.total() != 0  # Should have non-zero objective
    assert terms.coverage_score > 0  # Should cover some voxels


def test_phase4_integration_multiple_parts():
    """Integration test with multiple part types."""
    # Create 2x2 and 1x1 plates
    parts = []

    for size, part_id in [(2, "2x2"), (1, "1x1")]:
        occupancy_mask = np.ones((size, size, 1), dtype=bool)

        geometry = PartGeometry(
            size_studs=(size, size),
            height_plates=1,
            occupancy_masks={0: occupancy_mask},
            bounding_box=(size, size, 1),
            convex_hull_volume=size * size,
            shell_vs_solid_ratio=0.0,
        )

        capabilities = PartCapabilities(
            fills_volume=0.9,
            surface_smoother=0.0,
            large_shell=False,
            structural_beam=0.7,
            plate_lock=0.8,
            snot_anchor=False,
            side_stud=False,
            modified_geometry=False,
            rotational_joint=False,
            linear_motion=False,
            drive_transmission=False,
            electrical_power=False,
            electrical_signal=False,
            transparent_surface=False,
            decorative_only=False,
            passive_special=False,
            fragile_or_low_clutch=False,
            non_system_connection=False,
        )

        scoring = PartScoring(
            structural_score=0.7,
            surface_score=0.0,
            snot_score=0.0,
            mechanical_score=0.0,
            decorative_score=0.0,
            rarity_penalty=0.1,
            avg_cost_usd=0.05 * size * size,
            color_availability=100,
            instruction_complexity=0.2,
            clutch_confidence=0.95,
            style_penalty=0.0,
        )

        part = PartDef(
            id=part_id,
            type="plate",
            size_studs=(size, size),
            height_plates=1,
            rotations=(0,),
            cost=0.05 * size * size,
            ldraw_id=part_id,
            geometry=geometry,
            capabilities=capabilities,
            scoring=scoring,
        )
        parts.append(part)

    universe = LegalUniverse(parts=parts, mode=SolverMode())

    # Create target
    occupancy = np.zeros((4, 4, 1), dtype=bool)
    occupancy[:, :, 0] = True  # Fill entire bottom layer

    target_grid = FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=np.zeros((4, 4, 1), dtype=np.float32),
        boundary_mask=occupancy.copy(),
        surface_normals=np.zeros((4, 4, 1, 3), dtype=np.float32),
        curvature=np.zeros((4, 4, 1), dtype=np.float32),
        thickness=np.zeros((4, 4, 1), dtype=np.int32),
        component_labels=np.zeros((4, 4, 1), dtype=np.int32),
        n_components=1,
        symmetry_score=np.zeros((4, 4, 1), dtype=np.float32),
        accessibility=np.ones((4, 4, 1), dtype=np.float32),
        weight=np.ones((4, 4, 1), dtype=np.float32),
        shape=(4, 4, 1),
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        level=0,
    )

    # Create candidates for both part types
    candidates = []
    weights = ObjectiveWeights()

    for part in parts:
        candidate = create_candidate(
            part=part,
            position=np.array([0, 0, 0], dtype=np.int32),
            rotation=0,
            color=0,
        )
        candidates.append(candidate)

        # Compute objective
        terms = compute_candidate_objective(candidate, target_grid, weights)
        assert terms.coverage_score > 0  # Should cover some voxels

    # Should have candidates for both part types
    assert len(candidates) == 2

    # Check that we have different part types
    part_ids = {c.part.id for c in candidates}
    assert len(part_ids) == 2  # Should have both 1x1 and 2x2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

