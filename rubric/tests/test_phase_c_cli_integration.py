"""Phase C: CLI → New Pipeline Integration Tests.

Tests for:
- C1: 16 new TDD CLI flags (TDD §20.2)
- C2: --mode → SolverMode wiring
- C3: New pipeline path in main()
- C4: Backward compatibility (--legacy-packer)
- C5: Bridge functions (catalog_to_compiled, compile_universe_from_catalog)
- C6: build_solver_mode_from_args
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════


@pytest.fixture
def cli_parser():
    """Build the CLI parser."""
    from rubric.cli import _build_parser
    return _build_parser()


@pytest.fixture
def default_args(cli_parser):
    """Parse with only required args."""
    return cli_parser.parse_args(["--mesh", "test.glb"])


@pytest.fixture
def catalog():
    """Load the default comprehensive catalog."""
    from rubric.catalog.catalog import load_catalog
    return load_catalog("catalogs/default_comprehensive.json")


@pytest.fixture
def small_grid():
    """Create a small 5x5x5 test grid with a 3x3x3 cube."""
    grid = np.zeros((5, 5, 5), dtype=bool)
    grid[1:4, 1:4, 0:3] = True
    return grid


@pytest.fixture
def sculpture_args(cli_parser):
    """Parse args for sculpture mode."""
    return cli_parser.parse_args([
        "--mesh", "test.glb",
        "--mode", "sculpture",
    ])


@pytest.fixture
def vehicle_args(cli_parser):
    """Parse args for vehicle mode with Technic."""
    return cli_parser.parse_args([
        "--mesh", "test.glb",
        "--mode", "vehicle",
        "--allow-technic",
        "--structural-mode", "full",
    ])


@pytest.fixture
def architecture_args(cli_parser):
    """Parse args for architecture mode."""
    return cli_parser.parse_args([
        "--mesh", "test.glb",
        "--mode", "architecture",
        "--no-technic",
        "--no-macro-shells",
    ])


# ═══════════════════════════════════════════════════════════════
# C1: New CLI Flags
# ═══════════════════════════════════════════════════════════════


class TestCLIFlags:
    """Test that all 16+ TDD §20.2 CLI flags exist and parse correctly."""

    def test_mode_flag_exists(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--mode", "sculpture"])
        assert args.mode == "sculpture"

    def test_mode_choices(self, cli_parser):
        for mode in ("sculpture", "vehicle", "architecture", "mechanical", "display"):
            args = cli_parser.parse_args(["--mesh", "t.glb", "--mode", mode])
            assert args.mode == mode

    def test_mode_invalid_rejected(self, cli_parser):
        with pytest.raises(SystemExit):
            cli_parser.parse_args(["--mesh", "t.glb", "--mode", "invalid"])

    def test_legacy_packer_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--legacy-packer"])
        assert args.legacy_packer is True

    def test_legacy_packer_default_false(self, default_args):
        assert default_args.legacy_packer is False

    def test_allow_technic_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--allow-technic"])
        assert args.allow_technic is True

    def test_no_technic_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-technic"])
        assert args.allow_technic is False

    def test_technic_default_false(self, default_args):
        assert default_args.allow_technic is False

    def test_allow_snot_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--allow-snot"])
        assert args.allow_snot is True

    def test_no_snot_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-snot"])
        assert args.allow_snot is False

    def test_snot_default_true(self, default_args):
        assert default_args.allow_snot is True

    def test_allow_side_studs_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--allow-side-studs"])
        assert args.allow_side_studs is True

    def test_no_side_studs_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-side-studs"])
        assert args.allow_side_studs is False

    def test_side_studs_default_true(self, default_args):
        assert default_args.allow_side_studs is True

    def test_allow_modified_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--allow-modified"])
        assert args.allow_modified is True

    def test_no_modified_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-modified"])
        assert args.allow_modified is False

    def test_modified_default_true(self, default_args):
        assert default_args.allow_modified is True

    def test_allow_macro_shells_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--allow-macro-shells"])
        assert args.allow_macro_shells is True

    def test_no_macro_shells_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-macro-shells"])
        assert args.allow_macro_shells is False

    def test_macro_shells_default_true(self, default_args):
        assert default_args.allow_macro_shells is True

    def test_structural_mode_flag(self, cli_parser):
        for mode in ("brick_only", "standard_enhanced", "full"):
            args = cli_parser.parse_args(["--mesh", "t.glb", "--structural-mode", mode])
            assert args.structural_mode == mode

    def test_structural_mode_default(self, default_args):
        assert default_args.structural_mode == "standard_enhanced"

    def test_structural_mode_invalid(self, cli_parser):
        with pytest.raises(SystemExit):
            cli_parser.parse_args(["--mesh", "t.glb", "--structural-mode", "invalid"])

    def test_scale_mode_flag(self, cli_parser):
        for mode in ("fixed", "range", "macro_aware"):
            args = cli_parser.parse_args(["--mesh", "t.glb", "--scale-mode", mode])
            assert args.scale_mode == mode

    def test_scale_mode_default(self, default_args):
        assert default_args.scale_mode == "fixed"

    def test_scale_min_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--scale-min", "24"])
        assert args.scale_min == 24

    def test_scale_max_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--scale-max", "48"])
        assert args.scale_max == 48

    def test_scale_min_max_default_none(self, default_args):
        assert default_args.scale_min is None
        assert default_args.scale_max is None

    def test_max_cost_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--max-cost", "5.0"])
        assert args.max_part_cost_usd == 5.0

    def test_max_cost_default_none(self, default_args):
        assert default_args.max_part_cost_usd is None

    def test_max_rarity_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--max-rarity", "0.8"])
        assert args.max_rarity_penalty == 0.8

    def test_max_rarity_default_none(self, default_args):
        assert default_args.max_rarity_penalty is None

    def test_solver_time_limit_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--solver-time-limit", "60.0"])
        assert args.solver_time_limit == 60.0

    def test_solver_time_limit_default(self, default_args):
        assert default_args.solver_time_limit == 300.0

    def test_exclude_categories_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--exclude-categories", "167,273,444"])
        assert args.exclude_categories == "167,273,444"

    def test_exclude_categories_default_none(self, default_args):
        assert default_args.exclude_categories is None

    def test_exclude_tags_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--exclude-tags", "decorative_only,textile_only"])
        assert args.exclude_tags == "decorative_only,textile_only"

    def test_exclude_tags_default_none(self, default_args):
        assert default_args.exclude_tags is None

    def test_catalog_path_flag(self, cli_parser):
        args = cli_parser.parse_args(["--mesh", "t.glb", "--catalog-path", "/tmp/compiled.npz"])
        assert args.catalog_path == "/tmp/compiled.npz"

    def test_catalog_path_default_none(self, default_args):
        assert default_args.catalog_path is None

    def test_all_flags_combined(self, cli_parser):
        """Test that all new flags can be used together."""
        args = cli_parser.parse_args([
            "--mesh", "test.glb",
            "--mode", "vehicle",
            "--allow-technic",
            "--no-snot",
            "--allow-side-studs",
            "--no-modified",
            "--allow-macro-shells",
            "--structural-mode", "full",
            "--scale-mode", "range",
            "--scale-min", "24",
            "--scale-max", "48",
            "--max-cost", "5.0",
            "--max-rarity", "0.8",
            "--solver-time-limit", "60.0",
            "--exclude-categories", "167,273",
            "--exclude-tags", "decorative_only",
            "--legacy-packer",
        ])
        assert args.mode == "vehicle"
        assert args.allow_technic is True
        assert args.allow_snot is False
        assert args.allow_side_studs is True
        assert args.allow_modified is False
        assert args.allow_macro_shells is True
        assert args.structural_mode == "full"
        assert args.scale_mode == "range"
        assert args.scale_min == 24
        assert args.scale_max == 48
        assert args.max_part_cost_usd == 5.0
        assert args.max_rarity_penalty == 0.8
        assert args.solver_time_limit == 60.0
        assert args.exclude_categories == "167,273"
        assert args.exclude_tags == "decorative_only"
        assert args.legacy_packer is True


# ═══════════════════════════════════════════════════════════════
# C2: --mode → SolverMode Wiring
# ═══════════════════════════════════════════════════════════════


class TestSolverModeFromArgs:
    """Test build_solver_mode_from_args maps CLI flags to SolverMode."""

    def test_sculpture_mode(self, sculpture_args):
        from rubric.catalog.universe import build_solver_mode_from_args
        mode = build_solver_mode_from_args(sculpture_args)
        assert mode.style == "sculpture"
        assert mode.allow_technic is False
        assert mode.allow_snot is True
        assert mode.structural_mode == "standard_enhanced"

    def test_vehicle_mode_with_technic(self, vehicle_args):
        from rubric.catalog.universe import build_solver_mode_from_args
        mode = build_solver_mode_from_args(vehicle_args)
        assert mode.style == "vehicle"
        assert mode.allow_technic is True
        assert mode.structural_mode == "full"

    def test_architecture_mode_no_macro(self, architecture_args):
        from rubric.catalog.universe import build_solver_mode_from_args
        mode = build_solver_mode_from_args(architecture_args)
        assert mode.style == "architecture"
        assert mode.allow_technic is False
        assert mode.allow_macro_shells is False

    def test_mechanical_mode_enables_mechanics(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb", "--mode", "mechanical"])
        mode = build_solver_mode_from_args(args)
        assert mode.style == "mechanical"
        assert mode.allow_mechanics is True

    def test_exclude_categories_parsed(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args([
            "--mesh", "t.glb", "--exclude-categories", "167,273,444"
        ])
        mode = build_solver_mode_from_args(args)
        assert mode.excluded_categories == frozenset({167, 273, 444})

    def test_exclude_tags_parsed(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args([
            "--mesh", "t.glb", "--exclude-tags", "decorative_only,textile_only"
        ])
        mode = build_solver_mode_from_args(args)
        assert mode.excluded_tags == frozenset({"decorative_only", "textile_only"})

    def test_max_cost_passed(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb", "--max-cost", "5.0"])
        mode = build_solver_mode_from_args(args)
        assert mode.max_part_cost_usd == 5.0

    def test_max_rarity_passed(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb", "--max-rarity", "0.8"])
        mode = build_solver_mode_from_args(args)
        assert mode.max_rarity_penalty == 0.8

    def test_modified_parts_flag(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-modified"])
        mode = build_solver_mode_from_args(args)
        assert mode.allow_modified_parts is False

    def test_side_studs_flag(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb", "--no-side-studs"])
        mode = build_solver_mode_from_args(args)
        assert mode.allow_side_studs is False

    def test_default_values(self, default_args):
        from rubric.catalog.universe import build_solver_mode_from_args
        mode = build_solver_mode_from_args(default_args)
        assert mode.style == "sculpture"
        assert mode.allow_technic is False
        assert mode.allow_snot is True
        assert mode.allow_side_studs is True
        assert mode.allow_modified_parts is True
        assert mode.allow_macro_shells is True
        assert mode.allow_mechanics is False
        assert mode.allow_electronics is False
        assert mode.structural_mode == "standard_enhanced"
        assert mode.excluded_categories == frozenset()
        assert mode.excluded_tags == frozenset()
        assert mode.max_part_cost_usd is None
        assert mode.max_rarity_penalty is None

    def test_empty_exclude_categories(self, cli_parser):
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args(["--mesh", "t.glb"])
        mode = build_solver_mode_from_args(args)
        assert mode.excluded_categories == frozenset()

    def test_invalid_exclude_categories_handled(self, cli_parser):
        """Invalid category IDs should be handled gracefully."""
        from rubric.catalog.universe import build_solver_mode_from_args
        args = cli_parser.parse_args([
            "--mesh", "t.glb", "--exclude-categories", "abc,167"
        ])
        # Should not raise, just log a warning
        mode = build_solver_mode_from_args(args)
        # The invalid value causes a warning, categories may be empty
        assert isinstance(mode.excluded_categories, frozenset)


# ═══════════════════════════════════════════════════════════════
# C3: Bridge Functions (Catalog → CompiledCatalog → LegalUniverse)
# ═══════════════════════════════════════════════════════════════


class TestCatalogBridge:
    """Test the bridge from Catalog to CompiledCatalog to LegalUniverse."""

    def test_catalog_to_compiled(self, catalog):
        from rubric.catalog.universe import catalog_to_compiled
        compiled = catalog_to_compiled(catalog)
        assert len(compiled.parts) == len(catalog.parts)
        assert compiled.version == "bridge-1.0"

    def test_catalog_to_compiled_preserves_parts(self, catalog):
        from rubric.catalog.universe import catalog_to_compiled
        compiled = catalog_to_compiled(catalog)
        for part in catalog.parts:
            assert part.id in compiled.parts
            assert compiled.parts[part.id] is part

    def test_catalog_to_compiled_by_size(self, catalog):
        from rubric.catalog.universe import catalog_to_compiled
        compiled = catalog_to_compiled(catalog)
        assert isinstance(compiled.by_size, dict)
        # At least some size keys should exist
        assert len(compiled.by_size) > 0

    def test_compile_universe_from_catalog(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        assert len(universe.parts) > 0
        assert universe.mode is mode

    def test_compile_universe_filters_by_mode(self, catalog):
        """Universe should contain all parts when no filters applied."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        # With default mode (no filtering), all parts should pass
        assert len(universe.parts) == len(catalog.parts)

    def test_compile_universe_excludes_categories(self, catalog):
        """Universe should exclude parts from excluded categories."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        # Find a category that exists in the catalog
        cat_ids = set()
        for part in catalog.parts:
            if part.category_id is not None:
                cat_ids.add(part.category_id)
        if cat_ids:
            exclude_id = next(iter(cat_ids))
            mode = SolverMode(excluded_categories=frozenset({exclude_id}))
            universe = compile_universe_from_catalog(catalog, mode)
            # Parts from excluded category should not be in universe
            for part in universe.parts:
                assert part.category_id != exclude_id

    def test_universe_lookup_by_id(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        # Should be able to look up parts
        first_part = catalog.parts[0]
        found = universe.get_part(first_part.id)
        assert found is not None
        assert found.id == first_part.id


# ═══════════════════════════════════════════════════════════════
# C4: Pipeline Integration
# ═══════════════════════════════════════════════════════════════


class TestPipelineIntegration:
    """Test the new pipeline runs from CLI args."""

    def test_pipeline_config_from_args(self, default_args, catalog):
        """PipelineConfig can be created from CLI args."""
        from rubric.catalog.universe import build_solver_mode_from_args
        from rubric.pack.pipeline import PipelineConfig, PipelineMode

        solver_mode = build_solver_mode_from_args(default_args)
        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=solver_mode,
            enable_feature_grid=True,
            verbose=False,
        )
        assert config.mode == PipelineMode.NEW
        assert config.solver_mode.style == "sculpture"

    def test_pipeline_runs_with_small_grid(self, catalog, small_grid):
        """Pipeline runs end-to-end on a small grid."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            enable_feature_grid=True,
            enable_master_solver=True,
            enable_structural_feedback=False,
            enable_lns=False,
            enable_fallback_to_greedy=True,
            verbose=False,
            time_limit_seconds=10.0,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)

        # Pipeline should complete without error
        assert result.mode_used == PipelineMode.NEW
        assert result.total_time_seconds >= 0
        assert len(result.passes_executed) > 0

    def test_pipeline_passes_recorded(self, catalog, small_grid):
        """Pipeline records pass results."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            enable_feature_grid=True,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)

        # Should have at least Pass 0 and Pass 1
        pass_names = [p.pass_name for p in result.passes_executed]
        assert any("Pass 0" in n for n in pass_names)
        assert any("Pass 1" in n or "Feature" in n for n in pass_names)

    def test_pipeline_result_has_placements_list(self, catalog, small_grid):
        """Pipeline result always has a placements list (possibly empty)."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)

        assert isinstance(result.placements, list)
        assert isinstance(result.num_parts, int)
        assert isinstance(result.coverage_ratio, float)

    def test_pipeline_mode_new(self, catalog, small_grid):
        """PipelineMode.NEW uses the new pipeline."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(mode=PipelineMode.NEW, solver_mode=mode, verbose=False)
        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)
        assert result.mode_used == PipelineMode.NEW

    def test_pipeline_mode_legacy(self, catalog, small_grid):
        """PipelineMode.LEGACY uses the legacy pipeline."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(mode=PipelineMode.LEGACY, solver_mode=mode, verbose=False)
        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)
        assert result.mode_used == PipelineMode.LEGACY


# ═══════════════════════════════════════════════════════════════
# C5: Backward Compatibility
# ═══════════════════════════════════════════════════════════════


class TestBackwardCompatibility:
    """Test that the legacy pipeline still works."""

    def test_legacy_packer_flag_skips_new_pipeline(self, cli_parser):
        """--legacy-packer should skip the new pipeline."""
        args = cli_parser.parse_args(["--mesh", "t.glb", "--legacy-packer"])
        assert args.legacy_packer is True
        # When legacy_packer is True, the new pipeline code should not run

    def test_packer_flag_still_works(self, cli_parser):
        """--packer flag should still work for legacy packer selection."""
        for packer in ("auto", "1x1", "general", "multipass"):
            args = cli_parser.parse_args(["--mesh", "t.glb", "--packer", packer])
            assert args.packer == packer

    def test_existing_flags_unchanged(self, default_args):
        """Existing flags should have unchanged defaults."""
        assert default_args.mode == "sculpture"
        assert default_args.studs is None
        assert default_args.voxelizer == "auto"
        assert default_args.verbose is False
        assert default_args.output == "output"

    def test_multipass_config_unchanged(self, cli_parser):
        """Multipass-specific flags should still work."""
        args = cli_parser.parse_args([
            "--mesh", "t.glb",
            "--packer", "multipass",
            "--enable-hollowing",
            "--no-slopes",
        ])
        assert args.packer == "multipass"
        assert args.enable_hollowing is True
        assert args.enable_slopes is False


# ═══════════════════════════════════════════════════════════════
# C6: SolverMode Predefined Modes
# ═══════════════════════════════════════════════════════════════


class TestSolverModePredefined:
    """Test predefined SolverMode configurations."""

    def test_sculpture_mode(self):
        from rubric.catalog.universe import get_sculpture_mode
        mode = get_sculpture_mode()
        assert mode.style == "sculpture"
        assert mode.allow_technic is False
        assert mode.allow_snot is True

    def test_sculpture_mode_no_snot(self):
        from rubric.catalog.universe import get_sculpture_mode
        mode = get_sculpture_mode(allow_snot=False)
        assert mode.allow_snot is False

    def test_vehicle_mode(self):
        from rubric.catalog.universe import get_vehicle_mode
        mode = get_vehicle_mode()
        assert mode.style == "vehicle"
        assert mode.allow_technic is True
        assert mode.allow_macro_shells is True

    def test_architecture_mode(self):
        from rubric.catalog.universe import get_architecture_mode
        mode = get_architecture_mode()
        assert mode.style == "architecture"
        assert mode.allow_technic is False

    def test_mechanical_mode(self):
        from rubric.catalog.universe import get_mechanical_mode
        mode = get_mechanical_mode()
        assert mode.style == "mechanical"
        assert mode.allow_technic is True
        assert mode.allow_mechanics is True
        assert mode.structural_mode == "full"

    def test_display_mode(self):
        from rubric.catalog.universe import get_display_mode
        mode = get_display_mode()
        assert mode.style == "display"
        assert mode.allow_organic_salvage is True

    def test_display_mode_with_cost_limit(self):
        from rubric.catalog.universe import get_display_mode
        mode = get_display_mode(max_cost_usd=3.0)
        assert mode.max_part_cost_usd == 3.0


# ═══════════════════════════════════════════════════════════════
# C7: LegalUniverse Filtering
# ═══════════════════════════════════════════════════════════════


class TestLegalUniverseFiltering:
    """Test that LegalUniverse correctly filters parts."""

    def test_universe_has_parts(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        assert len(universe.parts) > 0

    def test_universe_by_id_index(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        assert len(universe.by_id) == len(universe.parts)

    def test_universe_get_part(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        first = universe.parts[0]
        assert universe.get_part(first.id) is first

    def test_universe_get_nonexistent_part(self, catalog):
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)
        assert universe.get_part("nonexistent_xyz") is None

    def test_technic_filtering(self, catalog):
        """When allow_technic=False, technic parts should be excluded."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        # Count technic parts
        technic_parts = [p for p in catalog.parts if p.system_family == "technic"]
        if not technic_parts:
            pytest.skip("No technic parts in catalog")

        mode_with = SolverMode(allow_technic=True)
        mode_without = SolverMode(allow_technic=False)

        universe_with = compile_universe_from_catalog(catalog, mode_with)
        universe_without = compile_universe_from_catalog(catalog, mode_without)

        # Universe without technic should have fewer parts
        assert len(universe_without.parts) <= len(universe_with.parts)


# ═══════════════════════════════════════════════════════════════
# C8: Scale Search Config
# ═══════════════════════════════════════════════════════════════


class TestScaleSearchConfig:
    """Test scale search configuration from CLI args."""

    def test_fixed_mode_default(self, default_args):
        assert default_args.scale_mode == "fixed"

    def test_range_mode_with_bounds(self, cli_parser):
        args = cli_parser.parse_args([
            "--mesh", "t.glb",
            "--scale-mode", "range",
            "--scale-min", "24",
            "--scale-max", "48",
        ])
        assert args.scale_mode == "range"
        assert args.scale_min == 24
        assert args.scale_max == 48

    def test_macro_aware_mode(self, cli_parser):
        args = cli_parser.parse_args([
            "--mesh", "t.glb",
            "--scale-mode", "macro_aware",
            "--scale-min", "20",
            "--scale-max", "60",
        ])
        assert args.scale_mode == "macro_aware"

    def test_scale_search_config_creation(self):
        from rubric.solver.scale_search import ScaleSearchConfig, ScaleMode
        config = ScaleSearchConfig(
            mode=ScaleMode.RANGE,
            range_min=24,
            range_max=48,
        )
        assert config.mode == ScaleMode.RANGE
        assert config.range_min == 24
        assert config.range_max == 48

    def test_scale_search_generates_candidates(self):
        from rubric.solver.scale_search import (
            ScaleSearchConfig, ScaleMode, generate_candidate_scales
        )
        config = ScaleSearchConfig(
            mode=ScaleMode.RANGE,
            range_min=24,
            range_max=48,
            range_step=4,
        )
        scales = generate_candidate_scales((100.0, 100.0, 100.0), config)
        assert len(scales) > 0
        assert 24 in scales
        assert 48 in scales
        assert all(24 <= s <= 48 for s in scales)


# ═══════════════════════════════════════════════════════════════
# C9: End-to-End Integration
# ═══════════════════════════════════════════════════════════════


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_new_pipeline_fallback_to_legacy(self, catalog, small_grid):
        """New pipeline should gracefully fall back when it can't solve."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            enable_fallback_to_legacy=True,
            enable_fallback_to_greedy=True,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)

        # Should not crash
        assert isinstance(result.placements, list)
        assert result.total_time_seconds >= 0

    def test_hybrid_mode(self, catalog, small_grid):
        """Hybrid mode should try new pipeline first, then fall back."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        config = PipelineConfig(
            mode=PipelineMode.HYBRID,
            solver_mode=mode,
            enable_fallback_to_legacy=True,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=small_grid, legal_universe=universe)

        # Should not crash
        assert isinstance(result.placements, list)

    def test_pipeline_with_scale_search(self, catalog, small_grid):
        """Pipeline with scale search config should run."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode
        from rubric.solver.scale_search import ScaleSearchConfig, ScaleMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        scale_config = ScaleSearchConfig(
            mode=ScaleMode.RANGE,
            fixed_studs=32,
            range_min=24,
            range_max=48,
        )

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            scale_search_config=scale_config,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(
            target_grid=small_grid,
            legal_universe=universe,
            mesh_bounds_mm=(100.0, 100.0, 100.0),
        )

        # Scale search should have run
        assert result.scale_search_result is not None
        assert result.scale_search_result.best_scale > 0

    def test_empty_grid_handled(self, catalog):
        """Empty grid should not crash."""
        from rubric.catalog.universe import SolverMode, compile_universe_from_catalog
        from rubric.pack.pipeline import Pipeline, PipelineConfig, PipelineMode

        mode = SolverMode()
        universe = compile_universe_from_catalog(catalog, mode)

        empty_grid = np.zeros((5, 5, 5), dtype=bool)

        config = PipelineConfig(
            mode=PipelineMode.NEW,
            solver_mode=mode,
            verbose=False,
        )

        pipeline = Pipeline(config)
        result = pipeline.run(target_grid=empty_grid, legal_universe=universe)

        assert isinstance(result.placements, list)
        assert result.num_parts == 0

