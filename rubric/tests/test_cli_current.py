"""Tests for current CLI functionality.

Verifies:
- CLI parser builds correctly
- Required arguments are enforced
- Current flags parse correctly
- No regressions from CLI modernization
"""

from __future__ import annotations

import pytest

from rubric.cli import _build_parser


class TestCLIParser:
    def test_parser_builds(self) -> None:
        """Parser should build without errors."""
        parser = _build_parser()
        assert parser is not None

    def test_required_args(self) -> None:
        """Mesh and catalog are required."""
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_minimal_args(self) -> None:
        """Minimal valid invocation."""
        parser = _build_parser()
        args = parser.parse_args(["--mesh", "x.glb", "--catalog", "x.json"])
        assert args.mesh == "x.glb"
        assert args.catalog == "x.json"


class TestResolutionArgs:
    def test_studs_argument(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--studs", "48",
        ])
        assert args.studs == 48

    def test_target_studs_x(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--target-studs-x", "32",
        ])
        assert args.target_studs_x == 32

    def test_target_studs_y(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--target-studs-y", "32",
        ])
        assert args.target_studs_y == 32


class TestSizingArgs:
    def test_max_studs(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--max-studs", "64",
        ])
        assert args.max_studs == 64

    def test_max_plates(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--max-plates", "30",
        ])
        assert args.max_plates == 30

    def test_max_voxels(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--max-voxels", "100000",
        ])
        assert args.max_voxels == 100000


class TestRotationArgs:
    def test_rotate_x(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--rotate-x", "45",
        ])
        assert args.rotate_x == 45.0

    def test_rotate_y(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--rotate-y", "90",
        ])
        assert args.rotate_y == 90.0

    def test_rotate_z(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--rotate-z", "180",
        ])
        assert args.rotate_z == 180.0


class TestVoxelizerArgs:
    def test_voxelizer_auto(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--voxelizer", "auto",
        ])
        assert args.voxelizer == "auto"

    def test_voxelizer_sdf(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--voxelizer", "sdf",
        ])
        assert args.voxelizer == "sdf"

    def test_voxelizer_floodfill(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--voxelizer", "floodfill",
        ])
        assert args.voxelizer == "floodfill"

    def test_seal_iters(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--seal-iters", "5",
        ])
        assert args.seal_iters == 5


class TestHollowingArgs:
    def test_enable_hollowing_flag(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--enable-hollowing",
        ])
        assert args.enable_hollowing is True

    def test_hollowing_default_disabled(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
        ])
        # By default, hollowing should be disabled (enable_hollowing=False)
        assert args.enable_hollowing is False


class TestBuildPolicyArgs:
    def test_support_mode_none(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--support-mode", "none",
        ])
        assert args.support_mode == "none"

    def test_support_mode_columns(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--support-mode", "columns",
        ])
        assert args.support_mode == "columns"

    def test_build_policy_relaxed(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--build-policy", "relaxed",
        ])
        assert args.build_policy == "relaxed"

    def test_build_policy_balanced(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--build-policy", "balanced",
        ])
        assert args.build_policy == "balanced"

    def test_build_policy_strict(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--build-policy", "strict",
        ])
        assert args.build_policy == "strict"


class TestInstructionsArgs:
    def test_step_every_z(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--step-every-z", "5",
        ])
        assert args.step_every_z == 5

    def test_include_instructions(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--include-instructions",
        ])
        assert args.include_instructions is True

    def test_cover_image(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--cover-image", "cover.png",
        ])
        assert args.cover_image == "cover.png"

    def test_instructions_min_parts(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--instructions-min-parts", "5",
        ])
        assert args.instructions_min_parts == 5

    def test_instructions_max_parts(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--instructions-max-parts", "50",
        ])
        assert args.instructions_max_parts == 50


class TestColorArgs:
    def test_color_gray_threshold(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--color-gray-threshold", "0.15",
        ])
        assert args.color_gray_threshold == 0.15

    def test_color_method_perceptual(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--color-method", "perceptual",
        ])
        assert args.color_method == "perceptual"

    def test_color_method_simple(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--color-method", "simple",
        ])
        assert args.color_method == "simple"


class TestOutputArgs:
    def test_output_path(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "-o", "output.ldr",
        ])
        assert args.output == "output.ldr"

    def test_texture_dir(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--texture-dir", "textures/",
        ])
        assert args.texture_dir == "textures/"

    def test_dump_stats(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "--dump-stats",
        ])
        assert args.dump_stats is True

    def test_verbose(self) -> None:
        parser = _build_parser()
        args = parser.parse_args([
            "--mesh", "x.glb", "--catalog", "x.json",
            "-v",
        ])
        assert args.verbose is True

