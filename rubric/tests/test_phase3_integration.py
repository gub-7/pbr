"""Integration tests for Phase 3 solver with Phase 1+2 components.

Tests that the solver works with real parts and data structures.
"""

import numpy as np
import pytest

from rubric.catalog.catalog import PartDef, PartGeometry, PartCapabilities, PartScoring
from rubric.catalog.universe import LegalUniverse, SolverMode
from rubric.grid.feature_grid import FeatureVoxelGrid

from rubric.solver.optimizer import SolverConfig, solve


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
def simple_legal_universe(simple_part):
    """Create a simple legal universe with one part."""
    mode = SolverMode()
    return LegalUniverse(parts=[simple_part], mode=mode)


@pytest.fixture
def simple_target_grid():
    """Create a simple 4x4x2 target grid."""
    occupancy = np.zeros((4, 4, 1), dtype=bool)
    occupancy[1:3, 1:3, 0] = True  # 2x2 region at z=0
    
    return FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=np.zeros((4, 4, 1), dtype=np.float32),
        boundary_mask=np.zeros((4, 4, 1), dtype=bool),
        surface_normals=np.zeros((4, 4, 2, 3), dtype=np.float32),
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


def test_solver_integration_basic(simple_target_grid, simple_legal_universe):
    """Test that solver can run with Phase 1+2 data structures."""
    config = SolverConfig(
        target_coverage=0.8,
        max_iterations=20,
        verbose=False,
    )
    
    result = solve(simple_target_grid, simple_legal_universe, config)
    
    # Basic validation
    assert result is not None
    assert result.n_iterations <= 20
    assert result.coverage_ratio >= 0.0


def test_solver_with_multiple_parts():
    """Test solver with multiple part types."""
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
        boundary_mask=np.zeros((4, 4, 1), dtype=bool),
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
    
    config = SolverConfig(
        target_coverage=0.8,
        max_iterations=50,
        verbose=False,
    )
    
    result = solve(target_grid, universe, config)
    
    # Should find some solution
    assert result is not None
    assert len(result.placements) > 0
    assert result.coverage_ratio > 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

