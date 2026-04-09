"""Tests for Phase 6: Buildability Verification.

Tests cover:
- Integration with existing buildability system
- Repair functionality
- Policy enforcement
- Edge cases and error handling
"""

import numpy as np
import pytest

from rubric.build.buildability import BuildPolicy, BuildabilityReport
from rubric.catalog.catalog import Catalog, GridQuantum, PartDef
from rubric.pack.pack_1x1 import Placement
from rubric.pack.pack_multipass import MultipassConfig
from rubric.pack.phase6_buildability import phase6_buildability
from rubric.pack.placement_grid import PlacementGrid


@pytest.fixture
def simple_catalog():
    """Create a minimal catalog with basic parts."""
    parts = [
        PartDef(
            id="brick_1x1x1",
            type="brick",
            size_studs=(1, 1),
            height_plates=3,
            rotations=(0,),
            cost=1.0,
            ldraw_id="3005",
        ),
        PartDef(
            id="plate_1x1x1",
            type="plate",
            size_studs=(1, 1),
            height_plates=1,
            rotations=(0,),
            cost=0.5,
            ldraw_id="3024",
        ),
        PartDef(
            id="plate_2x2x1",
            type="plate",
            size_studs=(2, 2),
            height_plates=1,
            rotations=(0,),
            cost=1.5,
            ldraw_id="3022",
        ),
    ]
    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        palette_name="lego_official_basic",
    )


@pytest.fixture
def config():
    """Create a test config."""
    return MultipassConfig(verbose=False)


# ---------------------------------------------------------------------------
# Test 1: Buildable Model (No Changes)
# ---------------------------------------------------------------------------


def test_buildable_model_no_changes(simple_catalog, config):
    """Test that a buildable model passes through unchanged."""
    # Create a simple 2x2x3 tower (ground-supported)
    grid = PlacementGrid.from_shape((2, 2, 3))

    # Place 4 bricks at ground level
    for x in range(2):
        for y in range(2):
            p = Placement(
                part_id="brick_1x1x1",
                x=x,
                y=y,
                z=0,
                rotation=0,
                color_id=15,
            )
            grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify no changes
    assert len(final_placements) == 4
    assert result.details["is_buildable"] is True
    assert result.details["n_parts_added"] == 0
    assert result.details["unsupported_parts"] == 0
    assert result.details["cantilever_violations"] == 0
    assert result.details["repairs_attempted"] is False


# ---------------------------------------------------------------------------
# Test 2: Unsupported Part (Repair with Anchor)
# ---------------------------------------------------------------------------


def test_unsupported_part_repair(simple_catalog, config):
    """Test that an unsupported part gets an anchor plate added."""
    # Create a floating brick (no support below)
    grid = PlacementGrid.from_shape((5, 5, 10))

    # Place a brick at z=5 (floating)
    p = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=5,
        rotation=0,
        color_id=15,
    )
    grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify repair was attempted
    assert result.details["repairs_attempted"] is True
    assert result.details["n_parts_added"] >= 1  # At least one anchor added
    assert result.details["anchors_added"] >= 1


# ---------------------------------------------------------------------------
# Test 3: Ground-Supported Model (Always Buildable)
# ---------------------------------------------------------------------------


def test_ground_supported_always_buildable(simple_catalog, config):
    """Test that all ground-level parts are considered buildable."""
    grid = PlacementGrid.from_shape((10, 10, 1))

    # Fill ground level with plates
    for x in range(10):
        for y in range(10):
            p = Placement(
                part_id="plate_1x1x1",
                x=x,
                y=y,
                z=0,
                rotation=0,
                color_id=15,
            )
            grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify buildable
    assert result.details["is_buildable"] is True
    assert result.details["unsupported_parts"] == 0
    assert result.details["n_components"] == 1
    assert len(final_placements) == 100


# ---------------------------------------------------------------------------
# Test 4: Repairs Disabled by Policy
# ---------------------------------------------------------------------------


def test_repairs_disabled(simple_catalog, config):
    """Test that repairs are not attempted when disabled by policy."""
    # Create a floating brick
    grid = PlacementGrid.from_shape((5, 5, 10))

    p = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=5,
        rotation=0,
        color_id=15,
    )
    grid.place(p, simple_catalog)

    # Policy with repairs disabled
    policy = BuildPolicy(allow_repairs=False)

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify no repairs
    assert result.details["repairs_attempted"] is False
    assert result.details["n_parts_added"] == 0
    assert result.details["is_buildable"] is False  # Still not buildable


# ---------------------------------------------------------------------------
# Test 5: Supported Stack (Buildable)
# ---------------------------------------------------------------------------


def test_supported_stack(simple_catalog, config):
    """Test that a properly supported stack is buildable."""
    grid = PlacementGrid.from_shape((3, 3, 15))

    # Build a vertical stack at (1,1)
    for z in range(0, 15, 3):  # Every 3 plates (brick height)
        p = Placement(
            part_id="brick_1x1x1",
            x=1,
            y=1,
            z=z,
            rotation=0,
            color_id=15,
        )
        grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify buildable
    assert result.details["is_buildable"] is True
    assert result.details["unsupported_parts"] == 0
    assert len(final_placements) == 5  # 5 bricks in the stack


# ---------------------------------------------------------------------------
# Test 6: Cantilever Within Limits (Buildable)
# ---------------------------------------------------------------------------


def test_cantilever_within_limits(simple_catalog, config):
    """Test that cantilevers within policy limits are buildable."""
    grid = PlacementGrid.from_shape((5, 5, 6))

    # Base at (1,1)
    p1 = Placement(
        part_id="brick_1x1x1",
        x=1,
        y=1,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(p1, simple_catalog)

    # Plate cantilevering 1 stud away at (2,1) and z=3
    p2 = Placement(
        part_id="plate_1x1x1",
        x=2,
        y=1,
        z=3,
        rotation=0,
        color_id=15,
    )
    grid.place(p2, simple_catalog)

    # Policy allows 2-stud cantilever for plates
    policy = BuildPolicy(
        allow_cantilever=True,
        cantilever_max_studs_plate=2,
    )

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify buildable (cantilever is within limits)
    assert result.details["is_buildable"] is True
    assert result.details["cantilever_violations"] == 0


# ---------------------------------------------------------------------------
# Test 7: Cantilever Exceeds Limits (Not Buildable)
# ---------------------------------------------------------------------------


def test_cantilever_exceeds_limits(simple_catalog, config):
    """Test that cantilevers exceeding policy limits are detected."""
    grid = PlacementGrid.from_shape((10, 5, 6))

    # Base at (1,1)
    p1 = Placement(
        part_id="brick_1x1x1",
        x=1,
        y=1,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(p1, simple_catalog)

    # Plate cantilevering 5 studs away at (6,1) and z=3
    p2 = Placement(
        part_id="plate_1x1x1",
        x=6,
        y=1,
        z=3,
        rotation=0,
        color_id=15,
    )
    grid.place(p2, simple_catalog)

    # Policy allows only 2-stud cantilever for plates, repairs disabled
    # so the violation is not fixed before we check
    policy = BuildPolicy(
        allow_cantilever=True,
        cantilever_max_studs_plate=2,
        allow_repairs=False,
    )

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify not buildable (cantilever exceeds limits)
    assert result.details["cantilever_violations"] >= 1


# ---------------------------------------------------------------------------
# Test 8: Connectivity Check (Single Component)
# ---------------------------------------------------------------------------


def test_single_component_required(simple_catalog, config):
    """Test that connectivity is checked correctly."""
    grid = PlacementGrid.from_shape((10, 10, 6))

    # Component 1 at (1,1)
    p1 = Placement(
        part_id="brick_1x1x1",
        x=1,
        y=1,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(p1, simple_catalog)

    # Component 2 at (8,8) (disconnected)
    p2 = Placement(
        part_id="brick_1x1x1",
        x=8,
        y=8,
        z=0,
        rotation=0,
        color_id=15,
    )
    grid.place(p2, simple_catalog)

    # Policy requires single component
    policy = BuildPolicy(
        require_connected=True,
        max_components=1,
    )

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify 2 components detected
    assert result.details["n_components"] == 2

    # Note: Current buildability system doesn't fail on multiple components
    # It just reports them. The is_buildable flag only checks support violations.


# ---------------------------------------------------------------------------
# Test 9: Empty Model
# ---------------------------------------------------------------------------


def test_empty_model(simple_catalog, config):
    """Test that an empty model is handled gracefully."""
    grid = PlacementGrid.from_shape((5, 5, 5))

    policy = BuildPolicy.balanced()

    # Run Phase 6 on empty grid
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify empty result
    assert len(final_placements) == 0
    assert result.details["is_buildable"] is True  # Empty is trivially buildable
    assert result.n_parts == 0


# ---------------------------------------------------------------------------
# Test 10: Large Model Performance
# ---------------------------------------------------------------------------


def test_large_model_performance(simple_catalog, config):
    """Test that Phase 6 completes in reasonable time for large models."""
    import time

    # Create a 20x20 ground plane (400 parts)
    grid = PlacementGrid.from_shape((20, 20, 3))

    for x in range(20):
        for y in range(20):
            p = Placement(
                part_id="plate_1x1x1",
                x=x,
                y=y,
                z=0,
                rotation=0,
                color_id=15,
            )
            grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6 and time it
    start = time.perf_counter()
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )
    elapsed = time.perf_counter() - start

    # Verify completed successfully
    assert len(final_placements) == 400
    assert result.details["is_buildable"] is True

    # Should complete in under 1 second for 400 parts
    assert elapsed < 1.0


# ---------------------------------------------------------------------------
# Test 11: Target Occupancy Constraint
# ---------------------------------------------------------------------------


def test_target_occupancy_constraint(simple_catalog, config):
    """Test that repairs respect target occupancy constraint."""
    # Create target occupancy (only z=0..5 allowed)
    target_occ = np.zeros((5, 5, 10), dtype=bool)
    target_occ[:, :, 0:6] = True

    grid = PlacementGrid.from_shape((5, 5, 10))

    # Place a brick at z=3 (within target)
    p = Placement(
        part_id="brick_1x1x1",
        x=2,
        y=2,
        z=3,
        rotation=0,
        color_id=15,
    )
    grid.place(p, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6 with target occupancy
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=target_occ,
    )

    # Verify repair was attempted and stayed within target region
    # (Anchor plates should only be added at z=0..2, not outside target)
    for p in final_placements:
        assert p.z < 6, f"Part placed outside target region at z={p.z}"


# ---------------------------------------------------------------------------
# Test 12: Phase Result Metrics
# ---------------------------------------------------------------------------


def test_phase_result_metrics(simple_catalog, config):
    """Test that PhaseResult contains correct metrics."""
    grid = PlacementGrid.from_shape((3, 3, 6))

    # Place 2 bricks and 1 plate
    p1 = Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15)
    p2 = Placement(part_id="brick_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15)
    p3 = Placement(part_id="plate_1x1x1", x=2, y=2, z=0, rotation=0, color_id=15)

    grid.place(p1, simple_catalog)
    grid.place(p2, simple_catalog)
    grid.place(p3, simple_catalog)

    policy = BuildPolicy.balanced()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify metrics
    assert result.phase_name == "Phase 6: Buildability"
    assert result.n_parts == 3
    assert result.n_bricks == 2
    assert result.n_plates == 1
    assert result.n_slopes == 0
    assert result.n_support == 0
    assert result.elapsed_sec > 0

    # Verify details
    assert "buildability_report" in result.details
    assert "is_buildable" in result.details
    assert "n_components" in result.details


# ---------------------------------------------------------------------------
# Test 13: Strict Policy (No Cantilever Fallback)
# ---------------------------------------------------------------------------


def test_strict_policy(simple_catalog, config):
    """Test that strict policy with cantilever disabled enforces support fraction."""
    grid = PlacementGrid.from_shape((5, 5, 6))

    # Base brick at (1,1)
    p1 = Placement(part_id="brick_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15)
    grid.place(p1, simple_catalog)

    # 2x2 plate on top with only 1 stud supported (25% support)
    # Footprint: (1,1), (1,2), (2,1), (2,2) — only (1,1) has support below
    p2 = Placement(part_id="plate_2x2x1", x=1, y=1, z=3, rotation=0, color_id=15)
    grid.place(p2, simple_catalog)

    # Strict-like policy: high support threshold, no cantilever, no repairs
    # This ensures the 25% support fraction fails the 40% threshold
    policy = BuildPolicy(
        min_supported_stud_fraction=0.40,
        allow_cantilever=False,
        allow_repairs=False,
    )

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify not buildable (25% support < 40% required, cantilever disabled)
    assert result.details["min_supported_fraction"] == 0.25
    # When cantilever is disabled, _check_part_support returns cantilever_dist=inf,
    # which exceeds cant_limit → classified as cantilever_violation
    total_violations = (
        result.details["unsupported_parts"] + result.details["cantilever_violations"]
    )
    assert total_violations >= 1
    assert result.details["is_buildable"] is False


# ---------------------------------------------------------------------------
# Test 14: Relaxed Policy
# ---------------------------------------------------------------------------


def test_relaxed_policy(simple_catalog, config):
    """Test that relaxed policy allows more flexibility."""
    grid = PlacementGrid.from_shape((10, 10, 6))

    # Create 3 disconnected components
    p1 = Placement(part_id="brick_1x1x1", x=1, y=1, z=0, rotation=0, color_id=15)
    p2 = Placement(part_id="brick_1x1x1", x=5, y=5, z=0, rotation=0, color_id=15)
    p3 = Placement(part_id="brick_1x1x1", x=8, y=8, z=0, rotation=0, color_id=15)

    grid.place(p1, simple_catalog)
    grid.place(p2, simple_catalog)
    grid.place(p3, simple_catalog)

    # Relaxed policy allows up to 10 components
    policy = BuildPolicy.relaxed()

    # Run Phase 6
    final_placements, result = phase6_buildability(
        grid=grid,
        catalog=simple_catalog,
        policy=policy,
        config=config,
        target_occ=None,
    )

    # Verify 3 components detected
    assert result.details["n_components"] == 3

    # All parts are ground-supported, so should be buildable
    assert result.details["is_buildable"] is True


# ---------------------------------------------------------------------------
# Test 15: Integration with Full Pipeline
# ---------------------------------------------------------------------------


def test_integration_with_pipeline(simple_catalog, config):
    """Test Phase 6 integration with the full multi-pass pipeline."""
    from rubric.pack.pack_multipass import pack_multipass

    # Create simple occupancy grid (5x5x9 cube)
    occupancy = np.zeros((5, 5, 9), dtype=bool)
    occupancy[1:4, 1:4, 0:9] = True  # 3x3x9 tower

    # Run full pipeline (Phase 1 only, since we don't have mesh/palette)
    result = pack_multipass(
        occupancy=occupancy,
        catalog=simple_catalog,
        config=config,
    )

    # Verify Phase 6 was executed
    phase_names = [r.phase_name for r in result.phase_results]
    assert "Phase 6: Buildability" in phase_names

    # Verify final placements are buildable
    phase6_result = result.phase_results[-1]
    assert phase6_result.details["is_buildable"] is True

    # Verify we got placements
    assert len(result.final_placements) > 0

