"""Comprehensive unit tests for Phase 3 TDD implementation.

Tests all Phase 3 modules:
- solver/frontier.py (Frontier-based candidate generation)
- solver/optimizer.py (Multi-objective optimization)
- solver/constraints.py (Constraint satisfaction)
"""

import numpy as np
import pytest

from rubric.solver.frontier import (
    Candidate,
    SolverState,
    compute_frontier,
    generate_candidates,
    apply_candidate,
    score_candidate,
    has_support_below,
)

from rubric.solver.optimizer import (
    SearchStrategy,
    SolverConfig,
    solve,
    solve_greedy,
)

from rubric.solver.constraints import (
    ConstraintType,
    ConstraintViolation,
    check_collision,
    check_structural_support,
    check_buildability,
    validate_candidate,
    validate_state,
    check_connectivity,
)

from rubric.catalog.catalog import PartDef, PartGeometry, PartCapabilities, PartScoring
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.grid.feature_grid import FeatureVoxelGrid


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
        boundary_mask=np.zeros((4, 4, 2), dtype=bool),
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
# Test Frontier Detection (Phase 3 Task 3.1)
# ===========================================================================

def test_compute_frontier_empty():
    """Test frontier computation with empty occupied grid."""
    target = np.ones((4, 4, 2), dtype=bool)
    occupied = np.zeros((4, 4, 2), dtype=bool)
    
    frontier = compute_frontier(target, occupied)
    
    # Should start with z=0 layer
    assert len(frontier) > 0
    assert all(z == 0 for x, y, z in frontier)


def test_compute_frontier_with_placement():
    """Test frontier computation with one placement."""
    target = np.ones((4, 4, 2), dtype=bool)
    occupied = np.zeros((4, 4, 2), dtype=bool)
    occupied[1, 1, 0] = True  # One voxel occupied
    
    frontier = compute_frontier(target, occupied)
    
    # Frontier should include neighbors of occupied voxel
    assert len(frontier) > 0
    # Check that at least one neighbor is in frontier
    assert (0, 1, 0) in frontier or (2, 1, 0) in frontier or (1, 0, 0) in frontier or (1, 2, 0) in frontier


def test_compute_frontier_max_size():
    """Test frontier size limiting."""
    target = np.ones((100, 100, 10), dtype=bool)
    occupied = np.zeros((100, 100, 10), dtype=bool)
    
    frontier = compute_frontier(target, occupied, max_frontier_size=50)
    
    assert len(frontier) <= 50


# ===========================================================================
# Test Candidate Generation (Phase 3 Task 3.1)
# ===========================================================================

def test_generate_candidates_simple(simple_target_grid, simple_legal_universe):
    """Test candidate generation on simple problem."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels={(1, 1, 0)},
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidates = generate_candidates(state, max_candidates=10)
    
    # Should generate at least one candidate
    assert len(candidates) > 0
    assert all(isinstance(c, Candidate) for c in candidates)


def test_has_support_below_ground():
    """Test support check for ground level."""
    occ_mask = np.ones((2, 2, 1), dtype=bool)
    occupied_grid = np.zeros((4, 4, 2), dtype=bool)
    
    assert has_support_below(0, 0, 0, occ_mask, occupied_grid)


def test_has_support_below_with_support():
    """Test support check with support present."""
    occ_mask = np.ones((2, 2, 1), dtype=bool)
    occupied_grid = np.zeros((4, 4, 2), dtype=bool)
    occupied_grid[0:2, 0:2, 0] = True  # Support below
    
    assert has_support_below(0, 0, 1, occ_mask, occupied_grid)


def test_has_support_below_no_support():
    """Test support check without support."""
    occ_mask = np.ones((2, 2, 1), dtype=bool)
    occupied_grid = np.zeros((4, 4, 2), dtype=bool)
    
    assert not has_support_below(0, 0, 1, occ_mask, occupied_grid)


# ===========================================================================
# Test Constraint Checking (Phase 3 Task 3.3)
# ===========================================================================

def test_check_collision_no_collision(simple_part, simple_target_grid, simple_legal_universe):
    """Test collision check with no collision."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels=set(),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(0, 0, 0),
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
    )
    
    violation = check_collision(candidate, state)
    assert violation is None


def test_check_collision_with_collision(simple_part, simple_target_grid, simple_legal_universe):
    """Test collision check with collision."""
    occupied = np.zeros_like(simple_target_grid.occupancy)
    occupied[0, 0, 0] = True  # Occupied voxel
    
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=occupied,
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels=set(),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(0, 0, 0),
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
    )
    
    violation = check_collision(candidate, state)
    assert violation is not None
    assert violation.constraint_type == ConstraintType.HARD


def test_check_structural_support_ground(simple_part, simple_target_grid, simple_legal_universe):
    """Test structural support check for ground placement."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels=set(),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(0, 0, 0),
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
    )
    
    violation = check_structural_support(candidate, state)
    assert violation is None  # Ground placement always supported


def test_check_structural_support_no_support(simple_part, simple_target_grid, simple_legal_universe):
    """Test structural support check without support."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels=set(),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(0, 0, 1),  # Above ground with no support
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
    )
    
    violation = check_structural_support(candidate, state)
    assert violation is not None
    assert violation.constraint_type == ConstraintType.HARD


def test_validate_candidate(simple_part, simple_target_grid, simple_legal_universe):
    """Test full candidate validation."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels=set(),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(0, 0, 0),
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
    )
    
    violations = validate_candidate(candidate, state)
    assert len(violations) == 0  # Valid placement


# ===========================================================================
# Test Solver (Phase 3 Task 3.2)
# ===========================================================================

def test_solver_config_defaults():
    """Test SolverConfig default values."""
    config = SolverConfig()
    
    assert config.target_coverage == 0.95
    assert config.strategy == SearchStrategy.GREEDY
    assert config.max_iterations == 1000


def test_solve_greedy_simple(simple_target_grid, simple_legal_universe):
    """Test greedy solver on simple problem."""
    config = SolverConfig(
        target_coverage=0.9,
        max_iterations=10,
        verbose=False,
    )
    
    result = solve(simple_target_grid, simple_legal_universe, config)
    
    assert result is not None
    assert result.n_iterations <= 10
    assert result.coverage_ratio >= 0.0


def test_apply_candidate(simple_part, simple_target_grid, simple_legal_universe):
    """Test applying a candidate to state."""
    state = SolverState(
        target_grid=simple_target_grid,
        placements=[],
        occupied_grid=np.zeros_like(simple_target_grid.occupancy),
        remaining_grid=simple_target_grid.occupancy.copy(),
        frontier_voxels={(1, 1, 0)},
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=simple_legal_universe,
    )
    
    candidate = Candidate(
        part=simple_part,
        position=(1, 1, 0),
        rotation=0,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=0.7,
        surface_score=0.0,
        aesthetic_score=0.5,
        total_score=5.0,
        covered_voxels=np.ones((2, 2, 1), dtype=bool),
    )
    
    new_state = apply_candidate(state, candidate)
    
    assert new_state.n_parts == 1
    assert len(new_state.placements) == 1
    assert new_state.coverage_ratio > 0.0


# ===========================================================================
# Run Tests
# ===========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

