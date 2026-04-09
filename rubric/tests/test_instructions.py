"""Tests for the build instructions generation pipeline.

Tests decomposition, ordering, rendering (fallback), and PDF assembly.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog, GridQuantum, PartDef
from rubric.instructions.decompose import (
    BuildStep,
    _get_rotated_dims,
    _placement_voxels,
    decompose,
)
from rubric.instructions.ordering import VizMode, assign_order_and_viz
from rubric.instructions.generate import generate_instructions
from rubric.instructions.render import _color_for_id, LDRAW_COLOR_RGB
from rubric.pack.pack_1x1 import Placement


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_catalog() -> Catalog:
    """Minimal catalog with 1x1 brick and 1x1 plate."""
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
    ]
    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
    )


@pytest.fixture
def multi_catalog() -> Catalog:
    """Catalog with multiple part sizes for testing decomposition."""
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
            id="brick_2x4x1",
            type="brick",
            size_studs=(2, 4),
            height_plates=3,
            rotations=(0, 90),
            cost=2.0,
            ldraw_id="3001",
            ldraw_rot0_rotation_deg=0,
        ),
    ]
    return Catalog(
        stud_pitch_mm=8.0,
        plate_height_mm=3.2,
        parts=parts,
        quantum=GridQuantum(dx_stud=1, dy_stud=1, dz_plate=1),
    )


@pytest.fixture
def small_placements() -> list[Placement]:
    """A small 3x3x3 block of 1x1 bricks (9 placements)."""
    placements = []
    for x in range(3):
        for y in range(3):
            placements.append(Placement(
                part_id="brick_1x1x1",
                x=x, y=y, z=0,
                rotation=0, color_id=15,
            ))
    return placements


@pytest.fixture
def tower_placements() -> list[Placement]:
    """A tall 2x2 tower (20 placements, 5 layers of 4 bricks each)."""
    placements = []
    for layer in range(5):
        for x in range(2):
            for y in range(2):
                placements.append(Placement(
                    part_id="brick_1x1x1",
                    x=x, y=y, z=layer * 3,
                    rotation=0, color_id=4 if layer % 2 == 0 else 14,
                ))
    return placements


# ---------------------------------------------------------------------------
# Tests: decompose.py
# ---------------------------------------------------------------------------

class TestGetRotatedDims:
    def test_no_rotation(self, basic_catalog: Catalog) -> None:
        part = basic_catalog.get_part("brick_1x1x1")
        assert _get_rotated_dims(part, 0) == (1, 1)

    def test_rotation_90_square(self, basic_catalog: Catalog) -> None:
        part = basic_catalog.get_part("brick_1x1x1")
        assert _get_rotated_dims(part, 90) == (1, 1)  # square, no change

    def test_rotation_90_rect(self, multi_catalog: Catalog) -> None:
        part = multi_catalog.get_part("brick_2x4x1")
        assert _get_rotated_dims(part, 0) == (2, 4)
        assert _get_rotated_dims(part, 90) == (4, 2)
        assert _get_rotated_dims(part, 180) == (2, 4)
        assert _get_rotated_dims(part, 270) == (4, 2)


class TestPlacementVoxels:
    def test_1x1_brick(self, basic_catalog: Catalog) -> None:
        p = Placement(part_id="brick_1x1x1", x=0, y=0, z=0,
                      rotation=0, color_id=15)
        voxels = _placement_voxels(p, basic_catalog)
        assert len(voxels) == 3  # 1x1x3 plates
        assert (0, 0, 0) in voxels
        assert (0, 0, 1) in voxels
        assert (0, 0, 2) in voxels

    def test_1x1_plate(self, basic_catalog: Catalog) -> None:
        p = Placement(part_id="plate_1x1x1", x=2, y=3, z=5,
                      rotation=0, color_id=15)
        voxels = _placement_voxels(p, basic_catalog)
        assert len(voxels) == 1
        assert (2, 3, 5) in voxels

    def test_2x4_brick(self, multi_catalog: Catalog) -> None:
        p = Placement(part_id="brick_2x4x1", x=0, y=0, z=0,
                      rotation=0, color_id=15)
        voxels = _placement_voxels(p, multi_catalog)
        assert len(voxels) == 2 * 4 * 3  # 24 voxels


class TestDecompose:
    def test_empty(self, basic_catalog: Catalog) -> None:
        steps = decompose([], basic_catalog)
        assert steps == []

    def test_small_single_step(
        self, small_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """9 placements should become 1 step (below max_parts)."""
        steps = decompose(small_placements, basic_catalog, min_parts=1, max_parts=25)
        assert len(steps) == 1
        assert len(steps[0].placement_indices) == 9

    def test_all_placements_covered(
        self, tower_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """All placements should appear in exactly one step."""
        steps = decompose(tower_placements, basic_catalog, min_parts=1, max_parts=25)
        all_indices = set()
        for s in steps:
            for idx in s.placement_indices:
                assert idx not in all_indices, f"Placement {idx} in multiple steps"
                all_indices.add(idx)
        assert all_indices == set(range(len(tower_placements)))

    def test_splitting(
        self, tower_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """With max_parts=5, the 20-placement tower should split into multiple steps."""
        steps = decompose(tower_placements, basic_catalog, min_parts=1, max_parts=5)
        assert len(steps) >= 4  # at least 20/5 = 4 steps
        for s in steps:
            assert len(s.placement_indices) <= 5

    def test_bottom_up_ordering(
        self, tower_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """Steps should be ordered bottom-up by min_z."""
        steps = decompose(tower_placements, basic_catalog, min_parts=1, max_parts=10)
        for i in range(1, len(steps)):
            assert steps[i].min_z >= steps[i - 1].min_z


# ---------------------------------------------------------------------------
# Tests: ordering.py
# ---------------------------------------------------------------------------

class TestOrdering:
    def test_first_step_isolated(
        self, small_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        steps = decompose(small_placements, basic_catalog, min_parts=1, max_parts=25)
        ordered = assign_order_and_viz(steps, small_placements, basic_catalog)
        assert len(ordered) >= 1
        assert ordered[0].viz_mode == VizMode.ISOLATED

    def test_step_numbers_sequential(
        self, tower_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        steps = decompose(tower_placements, basic_catalog, min_parts=1, max_parts=5)
        ordered = assign_order_and_viz(steps, tower_placements, basic_catalog)
        for i, o in enumerate(ordered):
            assert o.step_number == i + 1

    def test_late_steps_full_highlight(
        self, basic_catalog: Catalog,
    ) -> None:
        """With enough steps, late ones should use FULL_HIGHLIGHT mode."""
        # Create a large model with many layers
        placements = []
        for layer in range(10):
            for x in range(3):
                for y in range(3):
                    placements.append(Placement(
                        part_id="brick_1x1x1",
                        x=x, y=y, z=layer * 3,
                        rotation=0, color_id=15,
                    ))
        steps = decompose(placements, basic_catalog, min_parts=1, max_parts=10)
        ordered = assign_order_and_viz(steps, placements, basic_catalog)
        # At least the last step should be FULL_HIGHLIGHT (if > 70% placed)
        if len(ordered) > 3:
            assert ordered[-1].viz_mode == VizMode.FULL_HIGHLIGHT


# ---------------------------------------------------------------------------
# Tests: render.py
# ---------------------------------------------------------------------------

class TestColorLookup:
    def test_known_colors(self) -> None:
        assert _color_for_id(4) == (196, 40, 27)    # Red
        assert _color_for_id(15) == (242, 243, 242)  # White
        assert _color_for_id(14) == (245, 205, 47)   # Yellow

    def test_unknown_color_fallback(self) -> None:
        rgb = _color_for_id(9999)
        assert rgb == (163, 162, 164)  # Light Gray fallback


# ---------------------------------------------------------------------------
# Tests: layout.py
# ---------------------------------------------------------------------------

class TestPDFLayout:
    def test_create_empty_pdf(self) -> None:
        """Can create an InstructionsPDF without errors."""
        from rubric.instructions.layout import InstructionsPDF
        pdf = InstructionsPDF()
        pdf.add_page()
        assert pdf.pages_count == 1


# ---------------------------------------------------------------------------
# Tests: generate.py (integration)
# ---------------------------------------------------------------------------

class TestGenerateInstructions:
    def test_full_pipeline_small(
        self, small_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """Full pipeline on a small model should produce a PDF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "instructions.pdf"
            result = generate_instructions(
                placements=small_placements,
                catalog=basic_catalog,
                output_path=output_path,
                model_name="Test Model",
                min_parts_per_step=1,
                max_parts_per_step=25,
            )
            assert result.exists()
            assert result.stat().st_size > 0
            # PDF should start with %PDF
            with open(result, "rb") as f:
                header = f.read(4)
            assert header == b"%PDF"

    def test_full_pipeline_tower(
        self, tower_placements: list[Placement], basic_catalog: Catalog,
    ) -> None:
        """Full pipeline on a tower model should produce a multi-page PDF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "tower_instructions.pdf"
            result = generate_instructions(
                placements=tower_placements,
                catalog=basic_catalog,
                output_path=output_path,
                model_name="Tower",
                min_parts_per_step=1,
                max_parts_per_step=5,
            )
            assert result.exists()
            assert result.stat().st_size > 0

    def test_empty_placements_raises(self, basic_catalog: Catalog) -> None:
        """Empty placements should raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="empty model"):
                generate_instructions(
                    placements=[],
                    catalog=basic_catalog,
                    output_path=Path(tmpdir) / "empty.pdf",
                )


# ---------------------------------------------------------------------------
# Tests: CLI argument parsing
# ---------------------------------------------------------------------------

class TestCLIArgs:
    def test_include_instructions_flag(self) -> None:
        from rubric.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "test.json",
            "--include-instructions",
        ])
        assert args.include_instructions is True

    def test_cover_image_flag(self) -> None:
        from rubric.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "test.json",
            "--include-instructions",
            "--cover-image", "/path/to/cover.png",
        ])
        assert args.cover_image == "/path/to/cover.png"

    def test_instructions_parts_range(self) -> None:
        from rubric.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "test.json",
            "--instructions-min-parts", "5",
            "--instructions-max-parts", "30",
        ])
        assert args.instructions_min_parts == 5
        assert args.instructions_max_parts == 30

    def test_default_no_instructions(self) -> None:
        from rubric.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "test.json",
        ])
        assert args.include_instructions is False
        assert args.cover_image is None

