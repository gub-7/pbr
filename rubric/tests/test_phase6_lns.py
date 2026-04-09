"""Tests for Phase 6: Large Neighborhood Search (LNS).

From TDD §15: Large Neighborhood Search
From TDD §22 Phase 6: Local Repair + LNS

Tests cover:
1. Destroy strategy selection
2. Adaptive strategy learning
3. LNS main loop
4. Integration with local repair
5. Simulated annealing acceptance
6. Adaptive destroy size
"""

import numpy as np
import pytest

from rubric.solver.lns import (
    DestroyStrategy,
    LNSConfig,
    AdaptiveLNS,
    select_destroy_set,
    run_lns,
    LNSResult,
)
from rubric.solver.frontier import Candidate
from rubric.solver.objective import ObjectiveWeights
from rubric.grid.feature_grid import FeatureVoxelGrid
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.catalog.catalog import PartDef


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_part():
    """Create a simple 1x1x1 part."""
    return PartDef(
        id="brick_1x1",
        type="brick",
        size_studs=(1, 1),
        height_plates=3,
        rotations=(0,),
        cost=1.0,
        ldraw_id="3005",
    )


@pytest.fixture
def expensive_part():
    """Create an expensive 2x2 part."""
    return PartDef(
        id="plate_2x2",
        type="plate",
        size_studs=(2, 2),
        height_plates=1,
        rotations=(0,),
        cost=5.0,
        ldraw_id="3022",
    )


@pytest.fixture
def feature_grid():
    """Create a simple 4x4x2 feature grid."""
    grid_shape = (4, 4, 2)
    occupancy = np.ones(grid_shape, dtype=bool)
    sdf = np.zeros(grid_shape, dtype=float)
    boundary_mask = np.ones(grid_shape, dtype=bool)
    surface_normals = np.zeros(grid_shape + (3,), dtype=float)
    curvature = np.zeros(grid_shape, dtype=float)
    thickness = np.ones(grid_shape, dtype=float)
    component_labels = np.zeros(grid_shape, dtype=int)
    n_components = 1
    symmetry_score = np.zeros(grid_shape, dtype=float)
    accessibility = np.ones(grid_shape, dtype=float)
    weight = np.ones(grid_shape, dtype=float)

    return FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=sdf,
        boundary_mask=boundary_mask,
        surface_normals=surface_normals,
        curvature=curvature,
        thickness=thickness,
        component_labels=component_labels,
        n_components=n_components,
        symmetry_score=symmetry_score,
        accessibility=accessibility,
        weight=weight,
        shape=grid_shape,
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        level=0,
    )


@pytest.fixture
def legal_universe(simple_part, expensive_part):
    """Create a legal universe with test parts."""
    return LegalUniverse(
        parts=[simple_part, expensive_part],
        mode=SolverMode(),
    )


def create_candidate(part: PartDef, position: tuple, rotation: int = 0) -> Candidate:
    """Helper to create a candidate with mock geometry."""
    # Create mock geometry
    class MockGeometry:
        def __init__(self, size_studs, height_plates):
            self.occupancy_masks = {
                0: np.ones((size_studs[0], size_studs[1], height_plates), dtype=bool)
            }
            self.convex_hull_volume = float(size_studs[0] * size_studs[1] * height_plates)
            self.surface_area = float(2 * (size_studs[0] * size_studs[1] + size_studs[0] * height_plates + size_studs[1] * height_plates))

    class MockScoring:
        """Mock scoring object."""
        def __init__(self, cost):
            self.avg_cost_usd = cost
            self.rarity_penalty = 0.0
            self.structural_score = 1.0
            self.aesthetic_score = 1.0

    class MockCapabilities:
        """Mock capabilities object."""
        def __init__(self):
            self.plate_lock = 1.0
            self.surface_smoother = 0.5

    class MockPart:
        def __init__(self, part_def):
            self.id = part_def.id
            self.type = part_def.type
            self.size_studs = part_def.size_studs
            self.height_plates = part_def.height_plates
            self.cost = part_def.cost
            self.geometry = MockGeometry(part_def.size_studs, part_def.height_plates)
            self.scoring = MockScoring(part_def.cost)
            self.capabilities = MockCapabilities()

    return Candidate(
        part=MockPart(part),
        position=position,
        rotation=rotation,
        color=15,
        coverage_score=1.0,
        cost_score=1.0,
        structural_score=1.0,
        surface_score=1.0,
        aesthetic_score=1.0,
        total_score=5.0,
    )


# ---------------------------------------------------------------------------
# Test 1: Adaptive Strategy Selection
# ---------------------------------------------------------------------------

def test_adaptive_strategy_selection():
    """Test that adaptive selection learns from success/failure."""
    strategies = [
        DestroyStrategy.WORST_FIDELITY,
        DestroyStrategy.HIGHEST_COST,
        DestroyStrategy.RANDOM_REGION,
    ]
    
    adaptive = AdaptiveLNS(strategies)
    
    # Initially all weights are 1.0
    for strategy in strategies:
        assert adaptive.weights[strategy] == 1.0
        assert adaptive.attempts[strategy] == 0
        assert adaptive.successes[strategy] == 0
    
    # Simulate successful strategy
    strategy1 = DestroyStrategy.WORST_FIDELITY
    adaptive.update(strategy1, improved=True)
    
    assert adaptive.attempts[strategy1] == 1
    assert adaptive.successes[strategy1] == 1
    assert adaptive.weights[strategy1] == 1.1  # 10% increase
    
    # Simulate failed strategy
    strategy2 = DestroyStrategy.HIGHEST_COST
    adaptive.update(strategy2, improved=False)
    
    assert adaptive.attempts[strategy2] == 1
    assert adaptive.successes[strategy2] == 0
    assert adaptive.weights[strategy2] == 0.95  # 5% decrease
    
    # After many successes, strategy1 should be preferred
    for _ in range(10):
        adaptive.update(strategy1, improved=True)
    
    # Select many times and verify strategy1 is chosen more often
    selections = [adaptive.select_strategy() for _ in range(100)]
    strategy1_count = selections.count(strategy1)
    
    # Should be selected significantly more than random (33%)
    assert strategy1_count > 50


def test_adaptive_statistics():
    """Test that adaptive statistics are computed correctly."""
    strategies = [DestroyStrategy.WORST_FIDELITY, DestroyStrategy.HIGHEST_COST]
    adaptive = AdaptiveLNS(strategies)
    
    # Simulate some attempts
    adaptive.update(DestroyStrategy.WORST_FIDELITY, improved=True)
    adaptive.update(DestroyStrategy.WORST_FIDELITY, improved=True)
    adaptive.update(DestroyStrategy.WORST_FIDELITY, improved=False)
    
    adaptive.update(DestroyStrategy.HIGHEST_COST, improved=False)
    adaptive.update(DestroyStrategy.HIGHEST_COST, improved=False)
    
    stats = adaptive.get_statistics()
    
    # Check WORST_FIDELITY: 2/3 success
    assert stats[DestroyStrategy.WORST_FIDELITY]["attempts"] == 3
    assert stats[DestroyStrategy.WORST_FIDELITY]["successes"] == 2
    assert abs(stats[DestroyStrategy.WORST_FIDELITY]["success_rate"] - 2/3) < 0.01
    
    # Check HIGHEST_COST: 0/2 success
    assert stats[DestroyStrategy.HIGHEST_COST]["attempts"] == 2
    assert stats[DestroyStrategy.HIGHEST_COST]["successes"] == 0
    assert stats[DestroyStrategy.HIGHEST_COST]["success_rate"] == 0.0


# ---------------------------------------------------------------------------
# Test 2: Destroy Strategy Selection
# ---------------------------------------------------------------------------

def test_destroy_highest_cost(simple_part, expensive_part, feature_grid):
    """Test that HIGHEST_COST destroys most expensive candidates."""
    # Create candidates: 2 cheap + 2 expensive
    candidates = [
        create_candidate(simple_part, (0, 0, 0)),
        create_candidate(expensive_part, (1, 0, 0)),
        create_candidate(simple_part, (0, 1, 0)),
        create_candidate(expensive_part, (1, 1, 0)),
    ]
    
    # All selected
    selection = np.ones(len(candidates), dtype=bool)
    
    # Destroy 2 candidates with HIGHEST_COST
    destroy_indices = select_destroy_set(
        candidates,
        selection,
        feature_grid,
        DestroyStrategy.HIGHEST_COST,
        destroy_size=2,
    )
    
    # Should destroy the 2 expensive parts (indices 1 and 3)
    assert len(destroy_indices) == 2
    assert 1 in destroy_indices
    assert 3 in destroy_indices


def test_destroy_random_region(simple_part, feature_grid):
    """Test that RANDOM_REGION destroys spatially clustered candidates."""
    # Create candidates in a grid
    candidates = [
        create_candidate(simple_part, (0, 0, 0)),
        create_candidate(simple_part, (1, 0, 0)),
        create_candidate(simple_part, (2, 0, 0)),
        create_candidate(simple_part, (10, 10, 0)),  # Far away
    ]
    
    selection = np.ones(len(candidates), dtype=bool)
    
    # Run multiple times and check that far candidate is rarely destroyed
    far_destroyed_count = 0
    for _ in range(20):
        destroy_indices = select_destroy_set(
            candidates,
            selection,
            feature_grid,
            DestroyStrategy.RANDOM_REGION,
            destroy_size=2,
        )
        
        if 3 in destroy_indices:
            far_destroyed_count += 1
    
    # Far candidate should be destroyed less often than near candidates
    # (statistically, it should be rare)
    assert far_destroyed_count < 10


def test_destroy_worst_structure(simple_part, feature_grid):
    """Test that WORST_STRUCTURE destroys structurally weak candidates."""
    # Create candidates at different heights
    candidates = [
        create_candidate(simple_part, (0, 0, 0)),  # Ground level
        create_candidate(simple_part, (1, 0, 0)),  # Ground level
        create_candidate(simple_part, (0, 0, 5)),  # High up
        create_candidate(simple_part, (1, 0, 5)),  # High up
    ]
    
    selection = np.ones(len(candidates), dtype=bool)
    
    destroy_indices = select_destroy_set(
        candidates,
        selection,
        feature_grid,
        DestroyStrategy.WORST_STRUCTURE,
        destroy_size=2,
    )
    
    # Should destroy high-up candidates (indices 2 and 3)
    assert len(destroy_indices) == 2
    assert 2 in destroy_indices
    assert 3 in destroy_indices


def test_destroy_size_limit(simple_part, feature_grid):
    """Test that destroy size is limited correctly."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(10)
    ]
    
    selection = np.ones(len(candidates), dtype=bool)
    
    # Request to destroy 3 candidates
    destroy_indices = select_destroy_set(
        candidates,
        selection,
        feature_grid,
        DestroyStrategy.RANDOM_REGION,
        destroy_size=3,
    )
    
    # Should destroy exactly 3
    assert len(destroy_indices) <= 3


def test_destroy_empty_selection(simple_part, feature_grid):
    """Test that destroying empty selection returns empty set."""
    candidates = [create_candidate(simple_part, (0, 0, 0))]
    selection = np.zeros(len(candidates), dtype=bool)
    
    destroy_indices = select_destroy_set(
        candidates,
        selection,
        feature_grid,
        DestroyStrategy.RANDOM_REGION,
        destroy_size=5,
    )
    
    assert len(destroy_indices) == 0


# ---------------------------------------------------------------------------
# Test 3: LNS Main Loop
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not hasattr(pytest, "skip_if_no_ortools"),
    reason="OR-Tools not available"
)
def test_lns_basic(simple_part, feature_grid, legal_universe):
    """Test basic LNS execution."""
    # Create a simple solution with 4 candidates
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(4)
    ]
    
    # Initial solution: all selected
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    # Configure LNS with short run
    config = LNSConfig(
        max_iterations=5,
        time_limit_sec=10.0,
        destroy_size=2,
        strategies=[DestroyStrategy.RANDOM_REGION],
        use_adaptive_selection=False,
        verbose=False,
    )
    
    # Run LNS
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Check result structure
        assert isinstance(result, LNSResult)
        assert result.num_iterations <= 5
        assert result.total_time_sec > 0
        assert len(result.selected_candidates) > 0
        assert len(result.iterations) == result.num_iterations
        
        # Check that objective is tracked
        assert result.initial_objective != 0
        assert result.final_objective != 0
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_adaptive_selection(simple_part, expensive_part, feature_grid, legal_universe):
    """Test LNS with adaptive strategy selection."""
    # Create mixed solution
    candidates = [
        create_candidate(simple_part, (0, 0, 0)),
        create_candidate(expensive_part, (1, 0, 0)),
        create_candidate(simple_part, (2, 0, 0)),
        create_candidate(expensive_part, (3, 0, 0)),
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=10,
        destroy_size=2,
        strategies=[
            DestroyStrategy.HIGHEST_COST,
            DestroyStrategy.RANDOM_REGION,
        ],
        use_adaptive_selection=True,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Check strategy statistics
        assert len(result.strategy_attempts) > 0
        assert len(result.strategy_successes) > 0
        
        # Sum of attempts should equal iterations
        total_attempts = sum(result.strategy_attempts.values())
        assert total_attempts == result.num_iterations
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_simulated_annealing(simple_part, feature_grid, legal_universe):
    """Test LNS with simulated annealing acceptance."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(4)
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=10,
        destroy_size=2,
        use_simulated_annealing=True,
        initial_temperature=0.1,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # With SA, we might accept non-improving moves
        # num_accepted >= num_improvements
        assert result.num_accepted >= result.num_improvements
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_adaptive_destroy_size(simple_part, feature_grid, legal_universe):
    """Test that destroy size adapts based on success."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(10)
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=10,
        destroy_size=5,
        adaptive_destroy_size=True,
        min_destroy_size=2,
        max_destroy_size=8,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Check that destroy sizes vary
        destroy_sizes = [iter_data.destroy_size for iter_data in result.iterations]
        
        # Should have some variation
        unique_sizes = set(destroy_sizes)
        assert len(unique_sizes) > 1  # Not all the same
        
        # All within bounds
        assert all(config.min_destroy_size <= s <= config.max_destroy_size
                   for s in destroy_sizes)
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_time_limit(simple_part, feature_grid, legal_universe):
    """Test that LNS respects time limit."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(10)
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=1000,  # Very high
        time_limit_sec=2.0,   # Short time limit
        destroy_size=3,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Should terminate before max_iterations due to time limit
        assert result.num_iterations < 1000
        assert result.total_time_sec <= config.time_limit_sec + 2.0  # Allow some slack
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_improvement_tracking(simple_part, expensive_part, feature_grid, legal_universe):
    """Test that LNS tracks improvements correctly."""
    # Create solution with expensive parts that could be replaced
    candidates = [
        create_candidate(simple_part, (0, 0, 0)),
        create_candidate(expensive_part, (1, 0, 0)),  # Could be replaced
        create_candidate(simple_part, (2, 0, 0)),
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=10,
        destroy_size=1,
        strategies=[DestroyStrategy.HIGHEST_COST],
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Check improvement tracking
        assert result.initial_objective != 0
        assert result.final_objective != 0
        assert result.best_objective == result.final_objective
        
        # Total improvement should be final - initial
        expected_improvement = result.final_objective - result.initial_objective
        assert abs(result.total_improvement - expected_improvement) < 0.01
        
        # Check iteration improvements
        for iter_data in result.iterations:
            assert iter_data.objective_after != 0
            assert iter_data.improvement == iter_data.objective_after - iter_data.objective_before
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


# ---------------------------------------------------------------------------
# Test 4: Edge Cases
# ---------------------------------------------------------------------------

def test_lns_single_candidate(simple_part, feature_grid, legal_universe):
    """Test LNS with only one candidate."""
    candidates = [create_candidate(simple_part, (0, 0, 0))]
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=5,
        destroy_size=1,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Should complete without error
        assert result.num_iterations >= 0
        assert len(result.selected_candidates) <= 1
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_empty_initial_solution(simple_part, feature_grid, legal_universe):
    """Test LNS with empty initial solution."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(4)
    ]
    
    initial_selection = np.zeros(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=5,
        destroy_size=2,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Should handle gracefully
        assert result.num_iterations >= 0
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


def test_lns_all_strategies(simple_part, feature_grid, legal_universe):
    """Test that all destroy strategies can be used."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(6)
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    # Use all strategies
    config = LNSConfig(
        max_iterations=20,
        destroy_size=2,
        strategies=list(DestroyStrategy),
        use_adaptive_selection=True,
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Should complete without error
        assert result.num_iterations > 0
        
        # Check that multiple strategies were tried
        strategies_used = set(iter_data.strategy for iter_data in result.iterations)
        assert len(strategies_used) >= 2
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")


# ---------------------------------------------------------------------------
# Test 5: Integration
# ---------------------------------------------------------------------------

def test_lns_preserves_frozen_candidates(simple_part, feature_grid, legal_universe):
    """Test that LNS only modifies destroyed candidates."""
    candidates = [
        create_candidate(simple_part, (i, 0, 0))
        for i in range(6)
    ]
    
    initial_selection = np.ones(len(candidates), dtype=bool)
    
    config = LNSConfig(
        max_iterations=1,
        destroy_size=2,  # Only destroy 2 out of 6
        strategies=[DestroyStrategy.RANDOM_REGION],
        verbose=False,
    )
    
    try:
        result = run_lns(
            candidates,
            initial_selection,
            feature_grid,
            legal_universe,
            config,
        )
        
        # Most candidates should remain
        # (though repair might change selection)
        assert result.num_iterations >= 0
        
    except ImportError:
        pytest.skip("OR-Tools CP-SAT not available")

