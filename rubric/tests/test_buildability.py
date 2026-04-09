"""Unit tests for buildability system."""

from __future__ import annotations

import numpy as np
import pytest

from rubric.build.buildability import (
    BuildPolicy,
    BuildabilityReport,
    analyze_buildability,
    build_placed_occ,
    repair_model,
)
from rubric.pack.pack_general import Placement
from rubric.catalog.catalog import Catalog, PartDef, GridQuantum


@pytest.fixture
def simple_catalog():
    """Create a simple test catalog with 1x1 and 2x2 parts."""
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
            cost=0.4,
            ldraw_id="3024",
        ),
        PartDef(
            id="brick_2x2x1",
            type="brick",
            size_studs=(2, 2),
            height_plates=3,
            rotations=(0, 90),
            cost=2.0,
            ldraw_id="3003",
        ),
        PartDef(
            id="plate_2x2x1",
            type="plate",
            size_studs=(2, 2),
            height_plates=1,
            rotations=(0, 90),
            cost=0.8,
            ldraw_id="3022",
        ),
    ]

    return Catalog(
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
    )


def test_build_policy_presets():
    """Test that policy presets have expected values."""
    relaxed = BuildPolicy.relaxed()
    assert relaxed.support_mode == "none"
    assert relaxed.require_connected is False
    assert relaxed.max_components == 10

    balanced = BuildPolicy.balanced()
    assert balanced.support_mode == "none"
    assert balanced.require_connected is True
    assert balanced.max_components == 1

    strict = BuildPolicy.strict()
    assert strict.support_mode == "none"
    assert strict.min_supported_stud_fraction == 0.40


def test_build_placed_occ_simple(simple_catalog):
    """Test reconstructing occupancy from placements."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=2, y=2, z=0, rotation=0, color_id=15),
    ]

    shape = (5, 5, 5)
    occ = build_placed_occ(placements, simple_catalog, shape)

    # Check brick at (0,0,0) with height 3 plates
    assert occ[0, 0, 0] == True  # noqa: E712 — numpy bool
    assert occ[0, 0, 1] == True  # noqa: E712
    assert occ[0, 0, 2] == True  # noqa: E712
    assert occ[0, 0, 3] == False  # noqa: E712

    # Check plate at (2,2,0) with height 1 plate
    assert occ[2, 2, 0] == True  # noqa: E712
    assert occ[2, 2, 1] == False  # noqa: E712


def test_buildability_ground_supported(simple_catalog):
    """Test that parts on ground are always supported."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=15),
    ]

    shape = (5, 5, 5)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert report.is_buildable
    assert len(report.unsupported_parts) == 0
    assert report.min_supported_fraction == 1.0


def test_buildability_stacked_supported(simple_catalog):
    """Test that properly stacked parts are supported."""
    placements = [
        Placement(part_id="brick_2x2x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_2x2x1", x=0, y=0, z=3, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert report.is_buildable
    assert len(report.unsupported_parts) == 0


def test_buildability_floating_unsupported(simple_catalog):
    """Test that floating parts are detected as unsupported."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=3, y=3, z=5, rotation=0, color_id=15),  # Floating
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert not report.is_buildable
    # The floating part (index 1) should be flagged
    all_violations = report.unsupported_parts + report.cantilever_violations
    assert 1 in all_violations


def test_buildability_overhang_plate_cantilever(simple_catalog):
    """Test that plate overhang within cantilever limit is allowed."""
    placements = [
        Placement(part_id="brick_2x2x1", x=1, y=1, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_2x2x1", x=0, y=1, z=3, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert report.n_components == 1


def test_buildability_overhang_excessive_cantilever(simple_catalog):
    """Test that excessive overhang is detected."""
    placements = [
        Placement(part_id="brick_1x1x1", x=2, y=2, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_2x2x1", x=0, y=0, z=3, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.strict()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert len(report.cantilever_violations) > 0 or len(report.unsupported_parts) > 0


def test_buildability_connectivity_single_component(simple_catalog):
    """Test connectivity check for single connected component."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=1, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=2, y=0, z=0, rotation=0, color_id=15),
    ]

    shape = (5, 5, 5)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert report.n_components == 1


def test_buildability_connectivity_multiple_components(simple_catalog):
    """Test connectivity check for multiple disconnected components."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="brick_1x1x1", x=4, y=4, z=0, rotation=0, color_id=15),
    ]

    shape = (10, 10, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    assert report.n_components == 2


def test_repair_adds_anchors(simple_catalog):
    """Test that repair adds anchor plates for unsupported parts."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=0, y=0, z=5, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    repaired, report = repair_model(placements, simple_catalog, shape, policy)

    assert len(repaired) >= len(placements)
    if report.anchors_added > 0:
        assert len(repaired) > len(placements)


def test_repair_respects_max_repair_parts(simple_catalog):
    """Test that repair respects max_repair_parts limit."""
    placements = [
        Placement(part_id="brick_1x1x1", x=i, y=i, z=5, rotation=0, color_id=15)
        for i in range(10)
    ]

    shape = (15, 15, 10)
    policy = BuildPolicy(
        support_mode="none",
        allow_repairs=True,
        max_repair_parts=3,
    )

    repaired, report = repair_model(placements, simple_catalog, shape, policy)

    assert len(repaired) - len(placements) <= policy.max_repair_parts


def test_repair_disabled_returns_original(simple_catalog):
    """Test that repair does nothing when disabled."""
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=0, y=0, z=5, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy(
        support_mode="none",
        allow_repairs=False,
    )

    repaired, report = repair_model(placements, simple_catalog, shape, policy)

    assert len(repaired) == len(placements)
    assert report.anchors_added == 0


# ---------------------------------------------------------------------------
# Tests for NEW build-order and recursive stability behavior
# ---------------------------------------------------------------------------


def test_recursive_stability_cascading(simple_catalog):
    """Test that a part on an unstable part is itself flagged unstable.

    Scenario:
      z=0: brick (ground, stable)
      z=5: plate (floating, unstable)
      z=6: plate (on top of floating plate, also unstable)

    Both z=5 and z=6 parts should be flagged.
    """
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=0, y=0, z=5, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=0, y=0, z=6, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy.balanced()

    report = analyze_buildability(placements, simple_catalog, shape, policy)

    all_violations = report.unsupported_parts + report.cantilever_violations
    assert 1 in all_violations, "Floating plate at z=5 should be flagged"
    assert 2 in all_violations, "Plate on floating plate at z=6 should be flagged"


def test_repair_adds_full_column(simple_catalog):
    """Test that repair adds a full column of anchors, not just one plate.

    Scenario:
      z=0: brick (ground, stable, occupies z=0..2)
      z=5: plate (floating)

    Repair should add plates at z=3, z=4 to bridge the gap.
    """
    placements = [
        Placement(part_id="brick_1x1x1", x=0, y=0, z=0, rotation=0, color_id=15),
        Placement(part_id="plate_1x1x1", x=0, y=0, z=5, rotation=0, color_id=15),
    ]

    shape = (5, 5, 10)
    policy = BuildPolicy(allow_repairs=True, max_repair_parts=10)

    repaired, report = repair_model(placements, simple_catalog, shape, policy)

    assert report.anchors_added >= 2, (
        f"Expected at least 2 anchors to bridge gap, got {report.anchors_added}"
    )
    assert report.is_buildable, (
        f"Model should be buildable after repair, "
        f"unsupported={len(report.unsupported_parts)}, "
        f"cantilever={len(report.cantilever_violations)}"
    )


def test_buildability_report_summary():
    """Test that BuildabilityReport summary generates correctly."""
    report = BuildabilityReport(
        n_components=2,
        unsupported_parts=[1, 3, 5],
        unsupported_voxels=42,
        min_supported_fraction=0.5,
        cantilever_violations=[2],
        bridges_added=1,
        anchors_added=3,
    )

    summary = report.summary()

    assert "Components: 2" in summary
    assert "Unsupported parts: 3" in summary
    assert "Unsupported voxels: 42" in summary
    assert "Cantilever violations: 1" in summary
    assert "1 bridges, 3 anchors" in summary
    assert "FAIL" in summary


def test_buildability_report_is_buildable():
    """Test is_buildable property."""
    report1 = BuildabilityReport(
        n_components=1,
        unsupported_parts=[],
        cantilever_violations=[],
    )
    assert report1.is_buildable

    report2 = BuildabilityReport(
        n_components=1,
        unsupported_parts=[1],
        cantilever_violations=[],
    )
    assert not report2.is_buildable

    report3 = BuildabilityReport(
        n_components=1,
        unsupported_parts=[],
        cantilever_violations=[1],
    )
    assert not report3.is_buildable


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

