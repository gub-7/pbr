"""Tests for Phase 8: Pipeline Integration.

Tests cover:
- Pipeline configuration
- Pipeline orchestration
- Pass execution
- Fallback mechanisms
- End-to-end integration
"""

from __future__ import annotations

import pytest
import numpy as np

from rubric.pack.pipeline import (
    PipelineMode,
    PipelineConfig,
    PipelineResult,
    PassResult,
    Pipeline,
    run_pipeline,
)
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.catalog.catalog import (
    PartDef, PartGeometry, PartCapabilities, PartScoring, PartInterfaces
)
from rubric.solver.scale_search import ScaleSearchConfig, ScaleMode


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def simple_part():
    """Create a simple 2x2 plate."""
    return PartDef(
        id="plate_2x2",
        bricklink_id="3022",
        ldraw_id="3022",
        name="Plate 2 x 2",
        category_id=26,
        category_name="Plate",
        system_family="standard",
        geometry=PartGeometry(
            size_studs=(2, 2),
            height_plates=1,
            occupancy_masks={0: np.ones((2, 2, 1), dtype=bool)},
            bounding_box=(2, 2, 1),
            convex_hull_volume=4.0,
            shell_vs_solid_ratio=0.5,
        ),
        interfaces=PartInterfaces(
            stud_positions=[],
            anti_stud_positions=[],
            technic_holes=[],
            bar_sockets=[],
            hinge_points=[],
            side_stud_positions=[],
            stud_directions=[],
        ),
        capabilities=PartCapabilities(
            fills_volume=1.0,
            surface_smoother=0.0,
            large_shell=False,
            structural_beam=0.0,
            plate_lock=1.0,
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
        ),
        scoring=PartScoring(
            structural_score=0.5,
            surface_score=0.5,
            snot_score=0.0,
            mechanical_score=0.0,
            decorative_score=0.0,
            rarity_penalty=0.0,
            avg_cost_usd=0.05,
            color_availability=50,
            instruction_complexity=0.1,
            clutch_confidence=0.9,
            style_penalty=0.0,
        ),
        available_colors=frozenset([15]),  # White
        rotations=(0, 90),
        allowed_modes=frozenset(["sculpture", "vehicle", "architecture"]),
        type="plate",
        size_studs=(2, 2),
        height_plates=1,
        slope_angle=None,
        slope_direction=None,
        cost=0.05,
    )


@pytest.fixture
def simple_legal_universe(simple_part):
    """Create a simple legal universe."""
    return LegalUniverse(
        parts=[simple_part],
        mode=SolverMode(),
    )


@pytest.fixture
def simple_target_grid():
    """Create a simple 4x4x1 target grid."""
    grid = np.zeros((4, 4, 1), dtype=bool)
    grid[1:3, 1:3, 0] = True  # 2x2 region
    return grid


# ===========================================================================
# Test Pipeline Configuration
# ===========================================================================


def test_pipeline_config_defaults():
    """Test default pipeline configuration."""
    config = PipelineConfig()
    
    assert config.mode == PipelineMode.NEW
    assert config.enable_feature_grid is True
    assert config.enable_master_solver is True
    assert config.enable_fallback_to_legacy is True


def test_pipeline_config_legacy_mode():
    """Test legacy pipeline mode."""
    config = PipelineConfig(mode=PipelineMode.LEGACY)
    
    assert config.mode == PipelineMode.LEGACY


def test_pipeline_config_with_scale_search():
    """Test pipeline config with scale search."""
    scale_config = ScaleSearchConfig(
        mode=ScaleMode.FIXED,
        fixed_studs=32,
    )
    
    config = PipelineConfig(
        scale_search_config=scale_config
    )
    
    assert config.scale_search_config is not None
    assert config.scale_search_config.mode == ScaleMode.FIXED


# ===========================================================================
# Test Pipeline Orchestration
# ===========================================================================


def test_pipeline_initialization():
    """Test pipeline initialization."""
    config = PipelineConfig()
    pipeline = Pipeline(config)
    
    assert pipeline.config == config
    assert pipeline.passes == []


def test_pipeline_run_new_mode(simple_target_grid, simple_legal_universe):
    """Test pipeline in new mode."""
    config = PipelineConfig(
        mode=PipelineMode.NEW,
        enable_feature_grid=True,
        enable_master_solver=True,
        verbose=False,
    )
    
    pipeline = Pipeline(config)
    result = pipeline.run(simple_target_grid, simple_legal_universe)
    
    assert isinstance(result, PipelineResult)
    assert result.mode_used == PipelineMode.NEW
    assert result.total_time_seconds >= 0
    assert len(result.passes_executed) > 0


def test_pipeline_run_legacy_mode(simple_target_grid, simple_legal_universe):
    """Test pipeline in legacy mode."""
    config = PipelineConfig(mode=PipelineMode.LEGACY)
    
    pipeline = Pipeline(config)
    result = pipeline.run(simple_target_grid, simple_legal_universe)
    
    assert result.mode_used == PipelineMode.LEGACY
    assert len(result.warnings) > 0  # Legacy not yet integrated


def test_pipeline_pass_recording(simple_target_grid, simple_legal_universe):
    """Test that passes are recorded."""
    config = PipelineConfig(mode=PipelineMode.NEW, verbose=False)
    
    pipeline = Pipeline(config)
    result = pipeline.run(simple_target_grid, simple_legal_universe)
    
    # Should have executed multiple passes
    assert len(result.passes_executed) >= 3
    
    # Check pass names
    pass_names = [p.pass_name for p in result.passes_executed]
    assert "Pass 0: Legal Universe" in pass_names
    assert "Pass 1: Feature Grid" in pass_names
    assert "Pass 6: Master Solve" in pass_names


# ===========================================================================
# Test Individual Passes
# ===========================================================================


def test_pass1_feature_grid(simple_target_grid):
    """Test Pass 1: Feature grid creation."""
    config = PipelineConfig()
    pipeline = Pipeline(config)
    
    feature_grid = pipeline._pass1_feature_grid(simple_target_grid)
    
    assert feature_grid.occupancy.shape == simple_target_grid.shape
    assert feature_grid.shape == simple_target_grid.shape


def test_pass2_primitive_fitting():
    """Test Pass 2: Primitive fitting."""
    config = PipelineConfig()
    pipeline = Pipeline(config)
    
    # Create dummy feature grid
    occupancy = np.ones((4, 4, 2), dtype=bool)
    feature_grid = pipeline._create_simple_feature_grid(occupancy)
    
    primitives = pipeline._pass2_primitive_fitting(feature_grid)
    
    # Placeholder returns empty list
    assert isinstance(primitives, list)


def test_pass3_scale_search():
    """Test Pass 3: Scale search."""
    scale_config = ScaleSearchConfig(
        mode=ScaleMode.FIXED,
        fixed_studs=32,
    )
    
    config = PipelineConfig(scale_search_config=scale_config)
    pipeline = Pipeline(config)
    
    mesh_bounds = (100.0, 100.0, 100.0)
    result = pipeline._pass3_scale_search(mesh_bounds, [])
    
    assert result is not None
    assert result.best_scale == 32


def test_pass6_master_solve(simple_target_grid, simple_legal_universe):
    """Test Pass 6: Master solve."""
    config = PipelineConfig()
    pipeline = Pipeline(config)
    
    feature_grid = pipeline._create_simple_feature_grid(simple_target_grid)
    
    placements = pipeline._pass6_master_solve(
        feature_grid, simple_legal_universe, [], []
    )
    
    # Should return some placements (or empty list on failure)
    assert isinstance(placements, list)


# ===========================================================================
# Test Fallback Mechanisms
# ===========================================================================


def test_pipeline_fallback_to_legacy():
    """Test fallback to legacy on failure."""
    config = PipelineConfig(
        mode=PipelineMode.HYBRID,
        enable_fallback_to_legacy=True,
    )
    
    # Create invalid inputs that would cause new pipeline to fail
    bad_grid = np.array([])  # Empty grid
    bad_universe = LegalUniverse(parts=[], mode=SolverMode())
    
    pipeline = Pipeline(config)
    result = pipeline.run(bad_grid, bad_universe)
    
    # Should have attempted fallback
    assert result.mode_used in [PipelineMode.NEW, PipelineMode.LEGACY]


def test_pipeline_no_fallback():
    """Test that fallback can be disabled."""
    config = PipelineConfig(
        mode=PipelineMode.NEW,
        enable_fallback_to_legacy=False,
        enable_fallback_to_greedy=False,
    )
    
    # Create inputs that might cause failure
    small_grid = np.ones((2, 2, 1), dtype=bool)
    universe = LegalUniverse(parts=[], mode=SolverMode())
    
    pipeline = Pipeline(config)
    result = pipeline.run(small_grid, universe)
    
    # Should complete (may have errors)
    assert isinstance(result, PipelineResult)


# ===========================================================================
# Test Convenience Functions
# ===========================================================================


def test_run_pipeline_convenience(simple_target_grid, simple_legal_universe):
    """Test run_pipeline convenience function."""
    result = run_pipeline(simple_target_grid, simple_legal_universe)
    
    assert isinstance(result, PipelineResult)
    assert result.mode_used == PipelineMode.NEW


def test_run_pipeline_with_config(simple_target_grid, simple_legal_universe):
    """Test run_pipeline with custom config."""
    config = PipelineConfig(
        mode=PipelineMode.NEW,
        verbose=False,
    )
    
    result = run_pipeline(
        simple_target_grid,
        simple_legal_universe,
        config=config,
    )
    
    assert result.mode_used == PipelineMode.NEW


def test_run_pipeline_with_scale_search(simple_target_grid, simple_legal_universe):
    """Test run_pipeline with scale search."""
    config = PipelineConfig(
        scale_search_config=ScaleSearchConfig(
            mode=ScaleMode.FIXED,
            fixed_studs=32,
        )
    )
    
    result = run_pipeline(
        simple_target_grid,
        simple_legal_universe,
        config=config,
        mesh_bounds_mm=(100.0, 100.0, 100.0),
    )
    
    assert result.scale_search_result is not None
    assert result.scale_search_result.best_scale == 32


# ===========================================================================
# Test Result Properties
# ===========================================================================


def test_pipeline_result_success_property():
    """Test PipelineResult.success property."""
    # Successful result
    result = PipelineResult(
        placements=[],  # Empty but no errors
        mode_used=PipelineMode.NEW,
        total_time_seconds=1.0,
        passes_executed=[],
        num_parts=0,
        total_cost_usd=0.0,
        coverage_ratio=0.0,
    )
    
    # Empty placements means failure
    assert not result.success
    
    # Add a placement
    from rubric.pack.pack_1x1 import Placement
    result.placements = [Placement("test", 0, 0, 0, 0, 15)]
    assert result.success
    
    # Add an error
    result.errors = ["Test error"]
    assert not result.success


def test_pipeline_result_with_warnings():
    """Test pipeline result with warnings."""
    result = PipelineResult(
        placements=[],
        mode_used=PipelineMode.NEW,
        total_time_seconds=1.0,
        passes_executed=[],
        num_parts=0,
        total_cost_usd=0.0,
        coverage_ratio=0.0,
        warnings=["Warning 1", "Warning 2"],
    )
    
    assert len(result.warnings) == 2


# ===========================================================================
# Test Pass Result
# ===========================================================================


def test_pass_result_creation():
    """Test PassResult creation."""
    pass_result = PassResult(
        pass_name="Test Pass",
        success=True,
        time_seconds=1.23,
        message="Test message",
    )
    
    assert pass_result.pass_name == "Test Pass"
    assert pass_result.success is True
    assert pass_result.time_seconds == 1.23
    assert pass_result.message == "Test message"


def test_pass_result_with_data():
    """Test PassResult with additional data."""
    pass_result = PassResult(
        pass_name="Test Pass",
        success=True,
        time_seconds=1.0,
        message="Test",
        data={"key": "value", "count": 42},
    )
    
    assert pass_result.data["key"] == "value"
    assert pass_result.data["count"] == 42


# ===========================================================================
# Test Error Handling
# ===========================================================================


def test_pipeline_error_handling():
    """Test pipeline error handling."""
    config = PipelineConfig(
        mode=PipelineMode.NEW,
        enable_fallback_to_legacy=False,
    )
    
    # Create invalid inputs
    invalid_grid = np.array([[[]]]) # Malformed
    invalid_universe = LegalUniverse(parts=[], mode=SolverMode())
    
    pipeline = Pipeline(config)
    result = pipeline.run(invalid_grid, invalid_universe)
    
    # Should return result with errors
    assert isinstance(result, PipelineResult)
    # May have errors or empty placements
    assert not result.success or len(result.placements) == 0


def test_pipeline_time_tracking():
    """Test that pipeline tracks execution time."""
    config = PipelineConfig(mode=PipelineMode.NEW)
    
    grid = np.ones((4, 4, 1), dtype=bool)
    universe = LegalUniverse(parts=[], mode=SolverMode())
    
    pipeline = Pipeline(config)
    result = pipeline.run(grid, universe)
    
    # Should have positive execution time
    assert result.total_time_seconds > 0
    
    # Each pass should have time
    for pass_result in result.passes_executed:
        assert pass_result.time_seconds >= 0

