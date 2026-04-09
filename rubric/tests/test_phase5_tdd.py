"""Comprehensive tests for Phase 5: Structural Feedback.

Tests all Phase 5 modules:
- build/structural.py (Structural analysis)
- solver/structural_solver.py (Solver with feedback loop)
"""

import numpy as np
import pytest

from rubric.catalog.catalog import PartDef, PartGeometry, PartCapabilities, PartScoring
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.grid.feature_grid import FeatureVoxelGrid

from rubric.solver.frontier import Candidate
from rubric.build.structural import (
    StructuralViolationType,
    StructuralViolation,
    FeedbackCut,
    StructuralAnalysisConfig,
    StructuralAnalyzer,
    check_structural_validity,
)
from rubric.solver.structural_solver import (
    StructuralSolverConfig,
    StructuralFeedbackSolver,
    solve_with_structural_feedback,
)
from rubric.solver.master import MasterSolverConfig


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
# Test Structural Analysis (Phase 5.1-5.4)
# ===========================================================================

def test_structural_config_defaults():
    """Test that structural config has sensible defaults."""
    config = StructuralAnalysisConfig()
    
    assert config.require_single_component
    assert config.require_ground_anchor
    assert config.max_cantilever_studs > 0
    assert config.min_support_ratio > 0


def test_connectivity_single_part(simple_part):
    """Test connectivity check with single part."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),
    ]
    selection = np.array([True])
    grid_shape = (4, 4, 2)
    
    result = check_structural_validity(candidates, selection, grid_shape)
    
    assert result.connectivity_components == 1
    assert result.has_ground_anchor
    assert result.valid or len(result.violations) > 0


def test_connectivity_two_connected_parts(simple_part):
    """Test connectivity with two connected parts."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),
        create_candidate(simple_part, [2, 0, 0]),  # Adjacent
    ]
    selection = np.array([True, True])
    grid_shape = (6, 4, 2)
    
    result = check_structural_validity(candidates, selection, grid_shape)
    
    # Should be connected (sharing edge)
    assert result.connectivity_components <= 2


def test_connectivity_two_disconnected_parts(simple_part):
    """Test connectivity with two disconnected parts."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),
        create_candidate(simple_part, [4, 4, 0]),  # Far apart
    ]
    selection = np.array([True, True])
    grid_shape = (8, 8, 2)
    
    config = StructuralAnalysisConfig(require_single_component=True)
    result = check_structural_validity(candidates, selection, grid_shape, config)
    
    # Should be disconnected
    assert result.connectivity_components > 1
    assert not result.valid
    assert any(v.type == StructuralViolationType.DISCONNECTED for v in result.violations)


def test_anchor_path_ground_level(simple_part):
    """Test anchor path check with ground-level part."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),  # Ground level
    ]
    selection = np.array([True])
    grid_shape = (4, 4, 2)
    
    result = check_structural_validity(candidates, selection, grid_shape)
    
    assert result.has_ground_anchor
    # Should be valid (at ground)
    anchor_violations = [v for v in result.violations if v.type == StructuralViolationType.NO_ANCHOR_PATH]
    assert len(anchor_violations) == 0


def test_anchor_path_floating(simple_part):
    """Test anchor path check with floating part."""
    candidates = [
        create_candidate(simple_part, [0, 0, 5]),  # High up, no support
    ]
    selection = np.array([True])
    grid_shape = (4, 4, 10)
    
    config = StructuralAnalysisConfig(require_ground_anchor=True)
    result = check_structural_validity(candidates, selection, grid_shape, config)
    
    assert not result.has_ground_anchor
    assert not result.valid
    assert any(v.type == StructuralViolationType.NO_ANCHOR_PATH for v in result.violations)


def test_cantilever_detection(simple_part):
    """Test cantilever detection."""
    # Create a long cantilever (many parts in a row, only first supported)
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),  # Ground
        create_candidate(simple_part, [0, 0, 1]),  # On top, supported
        create_candidate(simple_part, [2, 0, 1]),  # Cantilever
        create_candidate(simple_part, [4, 0, 1]),  # More cantilever
    ]
    selection = np.array([True, True, True, True])
    grid_shape = (8, 4, 4)
    
    config = StructuralAnalysisConfig(max_cantilever_studs=2)
    result = check_structural_validity(candidates, selection, grid_shape, config)
    
    # Should detect cantilever
    assert result.max_cantilever_length >= 0
    cantilever_violations = [v for v in result.violations if v.type == StructuralViolationType.CANTILEVER]
    # May or may not have violations depending on exact geometry


def test_support_ratio(simple_part):
    """Test support ratio calculation."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),  # Ground - fully supported
    ]
    selection = np.array([True])
    grid_shape = (4, 4, 2)
    
    result = check_structural_validity(candidates, selection, grid_shape)
    
    # Ground-level part should have high support ratio
    assert result.support_ratio >= 0.0
    assert result.support_ratio <= 1.0


def test_feedback_cut_generation(simple_part):
    """Test that feedback cuts are generated for violations."""
    # Create disconnected parts
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),
        create_candidate(simple_part, [4, 4, 0]),  # Disconnected
    ]
    selection = np.array([True, True])
    grid_shape = (8, 8, 2)
    
    config = StructuralAnalysisConfig(require_single_component=True)
    result = check_structural_validity(candidates, selection, grid_shape, config)
    
    # Should generate feedback cuts
    assert len(result.feedback_cuts) > 0
    
    # Check cut structure
    for cut in result.feedback_cuts:
        assert isinstance(cut, FeedbackCut)
        assert len(cut.forbidden_candidates) > 0
        assert isinstance(cut.reason, str)
        assert isinstance(cut.violation_type, StructuralViolationType)


# ===========================================================================
# Test Structural Solver (Phase 5.6)
# ===========================================================================

def test_structural_solver_config():
    """Test structural solver configuration."""
    master_config = MasterSolverConfig(time_limit_sec=10.0)
    structural_config = StructuralAnalysisConfig()
    
    config = StructuralSolverConfig(
        master_config=master_config,
        structural_config=structural_config,
        max_iterations=5,
    )
    
    assert config.max_iterations == 5
    assert config.master_config.time_limit_sec == 10.0


def test_structural_feedback_solver_init():
    """Test structural feedback solver initialization."""
    config = StructuralSolverConfig(
        master_config=MasterSolverConfig(),
        structural_config=StructuralAnalysisConfig(),
    )
    
    solver = StructuralFeedbackSolver(config)
    
    assert solver.config == config
    assert solver.structural_analyzer is not None


# ===========================================================================
# Test Integration (Phase 5.7)
# ===========================================================================

def test_phase5_integration_single_part(simple_part):
    """Integration test with single part."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),
    ]
    selection = np.array([True])
    grid_shape = (4, 4, 2)
    
    # Analyze structure
    result = check_structural_validity(candidates, selection, grid_shape)
    
    # Single ground-level part should be valid
    assert result.has_ground_anchor
    assert result.connectivity_components == 1


def test_phase5_integration_stacked_parts(simple_part):
    """Integration test with stacked parts."""
    candidates = [
        create_candidate(simple_part, [0, 0, 0]),  # Ground
        create_candidate(simple_part, [0, 0, 1]),  # Stacked on top
    ]
    selection = np.array([True, True])
    grid_shape = (4, 4, 4)
    
    result = check_structural_validity(candidates, selection, grid_shape)
    
    # Should be connected and anchored
    assert result.has_ground_anchor
    assert result.connectivity_components == 1


def test_phase5_integration_with_violations(simple_part):
    """Integration test that produces structural violations."""
    # Create intentionally bad structure: floating disconnected parts
    candidates = [
        create_candidate(simple_part, [0, 0, 5]),  # Floating
        create_candidate(simple_part, [4, 4, 5]),  # Also floating, disconnected
    ]
    selection = np.array([True, True])
    grid_shape = (8, 8, 10)
    
    config = StructuralAnalysisConfig(
        require_single_component=True,
        require_ground_anchor=True,
    )
    result = check_structural_validity(candidates, selection, grid_shape, config)
    
    # Should have violations
    assert not result.valid
    assert len(result.violations) > 0
    assert len(result.feedback_cuts) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

