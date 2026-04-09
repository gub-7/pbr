"""Unit tests for Phase 1 TDD implementation.

Tests all new modules:
- catalog/catalog.py (extended PartDef)
- catalog/ingest.py (BrickLink ingestion)
- catalog/capabilities.py
- catalog/scoring.py
- catalog/universe.py
- grid/feature_grid.py
- grid/hierarchy.py
"""

import numpy as np
import pytest
from pathlib import Path

from rubric.catalog.catalog import (
    PartDef,
    PartGeometry,
    PartInterfaces,
    PartCapabilities,
    PartScoring,
)
from rubric.catalog.capabilities import compute_capabilities
from rubric.catalog.scoring import compute_scoring
from rubric.catalog.universe import (
    SolverMode,
    compile_legal_universe,
    get_sculpture_mode,
    get_vehicle_mode,
)
from rubric.catalog.ingest import (
    CompiledCatalog,
    ingest_bricklink_data,
    _infer_size_from_part_number,
    _infer_part_type_from_category,
)
from rubric.grid.feature_grid import (
    FeatureVoxelGrid,
    compute_feature_grid,
    compute_sdf,
    compute_boundary_mask,
    compute_surface_normals,
    compute_curvature,
    compute_thickness,
    detect_symmetry,
    compute_accessibility,
    compute_voxel_weights,
)
from rubric.grid.hierarchy import (
    VoxelHierarchy,
    build_voxel_hierarchy,
    downsample_occupancy_2x,
    compute_hierarchy_statistics,
)


# ===========================================================================
# Test Extended PartDef (Task 1.1)
# ===========================================================================

def test_partdef_backward_compatibility():
    """Test that legacy PartDef fields still work."""
    # Create a legacy-style PartDef (no new fields)
    part = PartDef(
        id="brick_2x4x1",
        type="brick",
        size_studs=(2, 4),
        height_plates=3,
        rotations=(0, 90),
        cost=0.15,
        ldraw_id="3001",
    )
    
    assert part.id == "brick_2x4x1"
    assert part.width == 2
    assert part.depth == 4
    assert part.volume == 24  # 2 * 4 * 3
    assert not part.is_square
    assert not part.is_slope
    
    # New fields should be None
    assert part.bricklink_id is None
    assert part.geometry is None
    assert part.capabilities is None


def test_partdef_with_new_fields():
    """Test PartDef with Phase 1 TDD fields."""
    geometry = PartGeometry(
        size_studs=(2, 4),
        height_plates=3,
        occupancy_masks=None,
        bounding_box=(2, 4, 3),
        convex_hull_volume=24,
        shell_vs_solid_ratio=0.0,
    )
    
    capabilities = PartCapabilities(
        fills_volume=0.9,
        surface_smoother=0.0,
        large_shell=False,
        structural_beam=0.7,
        plate_lock=0.0,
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
        avg_cost_usd=0.15,
        color_availability=50,
        instruction_complexity=0.3,
        clutch_confidence=0.95,
        style_penalty=0.0,
    )
    
    part = PartDef(
        id="brick_2x4x1_3001",
        type="brick",
        size_studs=(2, 4),
        height_plates=3,
        rotations=(0, 90),
        cost=0.15,
        ldraw_id="3001",
        bricklink_id="3001",
        name="Brick 2 x 4",
        category_id=5,
        category_name="Brick",
        system_family="standard",
        geometry=geometry,
        capabilities=capabilities,
        scoring=scoring,
        available_colors=frozenset(range(50)),
        allowed_modes=frozenset(["sculpture", "vehicle", "architecture"]),
    )
    
    assert part.bricklink_id == "3001"
    assert part.name == "Brick 2 x 4"
    assert part.category_id == 5
    assert part.geometry is not None
    assert part.capabilities is not None
    assert part.scoring is not None
    assert part.capabilities.fills_volume == 0.9
    assert part.scoring.avg_cost_usd == 0.15


# ===========================================================================
# Test Capability Computation (Task 1.4)
# ===========================================================================

def test_compute_capabilities_brick():
    """Test capability computation for standard brick."""
    caps = compute_capabilities(
        category_id=5,  # Brick
        category_name="Brick",
        geometry=None,
        interfaces=None,
    )
    
    assert caps.fills_volume >= 0.8
    assert caps.structural_beam >= 0.6
    assert caps.surface_smoother == 0.0
    assert not caps.large_shell
    assert not caps.snot_anchor


def test_compute_capabilities_slope():
    """Test capability computation for slope."""
    caps = compute_capabilities(
        category_id=31,  # Slope
        category_name="Slope",
        geometry=None,
        interfaces=None,
    )
    
    assert caps.surface_smoother >= 0.7
    assert caps.fills_volume > 0.0
    assert not caps.large_shell


def test_compute_capabilities_bracket():
    """Test capability computation for bracket (SNOT)."""
    caps = compute_capabilities(
        category_id=4,  # Bracket
        category_name="Bracket",
        geometry=None,
        interfaces=None,
    )
    
    assert caps.snot_anchor
    assert caps.structural_beam > 0.0


def test_compute_capabilities_hinge():
    """Test capability computation for hinge."""
    caps = compute_capabilities(
        category_id=22,  # Hinge
        category_name="Hinge",
        geometry=None,
        interfaces=None,
    )
    
    assert caps.rotational_joint
    assert not caps.linear_motion


# ===========================================================================
# Test Scoring Computation (Task 1.5)
# ===========================================================================

def test_compute_scoring_standard_brick():
    """Test scoring for standard brick."""
    caps = PartCapabilities(
        fills_volume=0.9,
        surface_smoother=0.0,
        large_shell=False,
        structural_beam=0.7,
        plate_lock=0.0,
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
    
    geometry = PartGeometry(
        size_studs=(2, 4),
        height_plates=3,
        occupancy_masks=None,
        bounding_box=(2, 4, 3),
        convex_hull_volume=None,
        shell_vs_solid_ratio=None,
    )
    
    scoring = compute_scoring(
        caps,
        geometry,
        category_id=5,
        available_colors=frozenset(range(50)),
    )
    
    assert scoring.structural_score == 0.7
    assert scoring.surface_score == 0.0
    assert scoring.snot_score == 0.0
    assert scoring.avg_cost_usd > 0.0
    assert scoring.color_availability == 50
    assert 0.0 <= scoring.rarity_penalty <= 1.0
    assert 0.0 <= scoring.clutch_confidence <= 1.0


def test_compute_scoring_large_shell():
    """Test scoring for large shell part."""
    caps = PartCapabilities(
        fills_volume=0.3,
        surface_smoother=0.7,
        large_shell=True,
        structural_beam=0.0,
        plate_lock=0.0,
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
    
    geometry = PartGeometry(
        size_studs=(6, 8),
        height_plates=2,
        occupancy_masks=None,
        bounding_box=(6, 8, 2),
        convex_hull_volume=None,
        shell_vs_solid_ratio=0.8,
    )
    
    scoring = compute_scoring(
        caps,
        geometry,
        category_id=91,  # Panel
        available_colors=frozenset(range(10)),
    )
    
    # Large shells should have higher cost and instruction complexity
    assert scoring.avg_cost_usd > 0.2
    assert scoring.instruction_complexity >= 0.5


# ===========================================================================
# Test Legal Universe Compilation (Task 1.6)
# ===========================================================================

def test_solver_mode_defaults():
    """Test SolverMode default values."""
    mode = SolverMode()
    
    assert mode.style == "sculpture"
    assert not mode.allow_technic
    assert mode.allow_snot
    assert not mode.allow_mechanics
    assert mode.structural_mode == "standard_enhanced"


def test_predefined_modes():
    """Test predefined mode configurations."""
    sculpture = get_sculpture_mode()
    assert sculpture.style == "sculpture"
    assert not sculpture.allow_mechanics
    
    vehicle = get_vehicle_mode()
    assert vehicle.style == "vehicle"
    assert vehicle.allow_macro_shells
    
    # Test that vehicle mode allows Technic by default
    assert vehicle.allow_technic


def test_compile_legal_universe_filtering():
    """Test legal universe filtering."""
    # Create a minimal compiled catalog
    parts = {}
    
    # Standard brick (should be included in sculpture mode)
    brick = PartDef(
        id="brick_2x4",
        type="brick",
        size_studs=(2, 4),
        height_plates=3,
        rotations=(0, 90),
        cost=0.15,
        ldraw_id="3001",
        category_id=5,
        system_family="standard",
        capabilities=PartCapabilities(
            fills_volume=0.9,
            surface_smoother=0.0,
            large_shell=False,
            structural_beam=0.7,
            plate_lock=0.0,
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
        allowed_modes=frozenset(["sculpture", "vehicle"]),
    )
    parts["brick_2x4"] = brick
    
    # Technic part (should be excluded from sculpture mode if allow_technic=False)
    technic = PartDef(
        id="technic_beam",
        type="technic_liftarm",
        size_studs=(1, 5),
        height_plates=1,
        rotations=(0, 90),
        cost=0.20,
        ldraw_id="32316",
        category_id=137,
        system_family="technic",
        capabilities=PartCapabilities(
            fills_volume=0.4,
            surface_smoother=0.0,
            large_shell=False,
            structural_beam=0.9,
            plate_lock=0.0,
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
        allowed_modes=frozenset(["mechanical"]),
    )
    parts["technic_beam"] = technic
    
    catalog = CompiledCatalog(
        parts=parts,
        by_category={5: ["brick_2x4"], 137: ["technic_beam"]},
        by_capability={},
        by_size={},
        colors={},
        color_rgb=None,
        version="test",
        build_date="2024-01-01",
        source_categories=[5, 137],
    )
    
    # Sculpture mode: should exclude Technic
    sculpture_mode = get_sculpture_mode(allow_technic=False)
    universe = compile_legal_universe(catalog, sculpture_mode)
    
    assert len(universe.parts) == 1
    assert universe.parts[0].id == "brick_2x4"
    
    # Sculpture mode with Technic: should include Technic
    sculpture_technic = get_sculpture_mode(allow_technic=True)
    universe2 = compile_legal_universe(catalog, sculpture_technic)
    
    assert len(universe2.parts) == 2


# ===========================================================================
# Test Feature Grid Computation (Tasks 1.7-1.8)
# ===========================================================================

def test_compute_sdf_simple():
    """Test SDF computation on a simple cube."""
    # 5×5×5 cube with 3×3×3 occupied center
    occupancy = np.zeros((5, 5, 5), dtype=bool)
    occupancy[1:4, 1:4, 1:4] = True
    
    sdf = compute_sdf(occupancy)
    
    # Inside voxels should be negative
    assert sdf[2, 2, 2] < 0
    
    # Outside voxels should be positive
    assert sdf[0, 0, 0] > 0
    
    # Boundary voxels should be near zero
    assert abs(sdf[1, 1, 1]) < 2.0  # Close to boundary


def test_compute_boundary_mask():
    """Test boundary detection."""
    # 5×5×5 cube with 3×3×3 occupied center
    occupancy = np.zeros((5, 5, 5), dtype=bool)
    occupancy[1:4, 1:4, 1:4] = True
    
    boundary = compute_boundary_mask(occupancy)
    
    # Center voxel should NOT be boundary
    assert not boundary[2, 2, 2]
    
    # Edge voxels should be boundary
    assert boundary[1, 1, 1]
    assert boundary[3, 3, 3]
    
    # Count boundary voxels
    # 3×3×3 cube has 26 boundary voxels (all except center)
    assert boundary.sum() == 26


def test_compute_surface_normals():
    """Test surface normal computation."""
    # Simple cube
    occupancy = np.zeros((5, 5, 5), dtype=bool)
    occupancy[1:4, 1:4, 1:4] = True
    
    sdf = compute_sdf(occupancy)
    boundary = compute_boundary_mask(occupancy)
    normals = compute_surface_normals(sdf, boundary)
    
    # Check shape
    assert normals.shape == (5, 5, 5, 3)
    
    # Normals at boundary should be unit vectors
    for i in range(5):
        for j in range(5):
            for k in range(5):
                if boundary[i, j, k]:
                    norm = np.linalg.norm(normals[i, j, k])
                    assert 0.9 < norm < 1.1  # Unit vector (with tolerance)


def test_compute_thickness():
    """Test thickness computation."""
    # 7×7×7 cube with 5×5×5 occupied center
    occupancy = np.zeros((7, 7, 7), dtype=bool)
    occupancy[1:6, 1:6, 1:6] = True
    
    thickness = compute_thickness(occupancy)
    
    # Center voxel should have thickness ≥ 2 (distance to edge)
    assert thickness[3, 3, 3] >= 2
    
    # Edge voxels should have thickness 1
    assert thickness[1, 1, 1] == 1


def test_detect_symmetry():
    """Test symmetry detection."""
    # Create a symmetric shape (5×5×5 cube)
    occupancy = np.zeros((5, 5, 5), dtype=bool)
    occupancy[1:4, 1:4, 1:4] = True
    
    normal, confidence = detect_symmetry(occupancy)
    
    # Should detect high symmetry (cube is symmetric in all axes)
    assert confidence > 0.8
    assert normal.shape == (3,)
    assert abs(np.linalg.norm(normal) - 1.0) < 0.01  # Unit vector


def test_compute_accessibility():
    """Test accessibility computation."""
    # Simple shape: column
    occupancy = np.zeros((3, 3, 5), dtype=bool)
    occupancy[1, 1, :] = True  # Vertical column
    
    accessibility = compute_accessibility(occupancy)
    
    # Top voxel should be most accessible
    assert accessibility[1, 1, 4] > accessibility[1, 1, 0]


def test_compute_feature_grid_complete():
    """Test complete feature grid computation."""
    # Create a simple test shape
    occupancy = np.zeros((10, 10, 10), dtype=bool)
    occupancy[2:8, 2:8, 2:8] = True
    
    grid = compute_feature_grid(occupancy)
    
    # Check all fields are computed
    assert grid.occupancy.shape == (10, 10, 10)
    assert grid.sdf.shape == (10, 10, 10)
    assert grid.boundary_mask.shape == (10, 10, 10)
    assert grid.surface_normals.shape == (10, 10, 10, 3)
    assert grid.curvature.shape == (10, 10, 10)
    assert grid.thickness.shape == (10, 10, 10)
    assert grid.component_labels.shape == (10, 10, 10)
    assert grid.symmetry_score.shape == (10, 10, 10)
    assert grid.accessibility.shape == (10, 10, 10)
    assert grid.weight.shape == (10, 10, 10)
    
    # Check metadata
    assert grid.shape == (10, 10, 10)
    assert grid.level == 0
    assert grid.n_components >= 1


# ===========================================================================
# Test Voxel Hierarchy (Task 1.9)
# ===========================================================================

def test_downsample_occupancy_2x():
    """Test 2× downsampling."""
    # 4×4×4 cube
    occupancy = np.ones((4, 4, 4), dtype=bool)
    
    downsampled = downsample_occupancy_2x(occupancy)
    
    # Should be 2×2×2
    assert downsampled.shape == (2, 2, 2)
    
    # All should be occupied (majority vote)
    assert downsampled.all()


def test_downsample_occupancy_2x_sparse():
    """Test downsampling with sparse occupancy."""
    # 4×4×4 with only corners occupied
    occupancy = np.zeros((4, 4, 4), dtype=bool)
    occupancy[0, 0, 0] = True
    occupancy[3, 3, 3] = True
    
    downsampled = downsample_occupancy_2x(occupancy)
    
    assert downsampled.shape == (2, 2, 2)
    # Corners should be occupied (1 out of 8 voxels, but we use majority vote)
    # Actually, with majority vote > 0.5, these will be False
    assert not downsampled[0, 0, 0]  # Only 1/8 occupied in block


def test_build_voxel_hierarchy():
    """Test building complete voxel hierarchy."""
    # Create a test shape
    occupancy = np.zeros((16, 16, 16), dtype=bool)
    occupancy[4:12, 4:12, 4:12] = True
    
    finest_grid = compute_feature_grid(occupancy)
    hierarchy = build_voxel_hierarchy(finest_grid, n_levels=3)
    
    # Check hierarchy structure
    assert hierarchy.n_levels == 3
    assert len(hierarchy.levels) == 3
    
    # Check level shapes
    assert hierarchy.levels[0].shape == (16, 16, 16)
    assert hierarchy.levels[1].shape == (8, 8, 8)
    assert hierarchy.levels[2].shape == (4, 4, 4)
    
    # Check that finest and coarsest accessors work
    assert hierarchy.finest.shape == (16, 16, 16)
    assert hierarchy.coarsest.shape == (4, 4, 4)


def test_compute_hierarchy_statistics():
    """Test hierarchy statistics computation."""
    occupancy = np.zeros((8, 8, 8), dtype=bool)
    occupancy[2:6, 2:6, 2:6] = True
    
    finest_grid = compute_feature_grid(occupancy)
    hierarchy = build_voxel_hierarchy(finest_grid, n_levels=2)
    
    stats = compute_hierarchy_statistics(hierarchy)
    
    assert len(stats) == 2
    assert "shape" in stats[0]
    assert "n_occupied" in stats[0]
    assert "occupancy_ratio" in stats[0]


# ===========================================================================
# Test BrickLink Ingestion (Task 1.2 - Integration)
# ===========================================================================

def test_infer_size_from_part_number():
    """Test part size inference heuristic."""
    size, height = _infer_size_from_part_number("3001", 5)
    assert size == (2, 4)
    assert height == 3
    
    size, height = _infer_size_from_part_number("3005", 5)
    assert size == (1, 1)
    assert height == 3
    
    size, height = _infer_size_from_part_number("3024", 26)
    assert size == (1, 1)
    assert height == 1


def test_infer_part_type_from_category():
    """Test part type inference from category."""
    assert _infer_part_type_from_category(5) == "brick"
    assert _infer_part_type_from_category(26) == "plate"
    assert _infer_part_type_from_category(31) == "slope"
    assert _infer_part_type_from_category(4) == "bracket"


@pytest.mark.skipif(
    not Path("utils/brick_data/categories.csv").exists(),
    reason="BrickLink data not available"
)
def test_ingest_bricklink_data_integration():
    """Integration test for BrickLink data ingestion.
    
    Skipped if BrickLink data not available.
    """
    data_dir = Path("utils/brick_data")
    
    # Ingest only Phase 1 core categories
    catalog = ingest_bricklink_data(
        data_dir,
        phases=["phase1"],
        allow_mechanics=False,
        allow_electronics=False,
        allow_organic_salvage=False,
    )
    
    # Should have parts from Phase 1 categories
    assert len(catalog.parts) > 0
    assert len(catalog.by_category) > 0
    
    # Check that a standard brick category is present
    if 5 in catalog.by_category:
        brick_parts = catalog.by_category[5]
        assert len(brick_parts) > 0


# ===========================================================================
# Run Tests
# ===========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

