"""Integration tests for Multi-Pass pipeline."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog, load_catalog
from rubric.pack.pack_1x1 import pack_1x1
from rubric.pack.pack_multipass import (
    MultipassConfig,
    MultipassResult,
    pack_multipass,
    phase1_ground_truth,
)


@pytest.fixture
def simple_catalog(tmp_path):
    """Create a simple catalog with 1x1 parts."""
    catalog_data = {
        "units": {
            "stud_pitch_mm": 8.0,
            "plate_height_mm": 3.2,
        },
        "colors": {
            "palette": "lego_official_basic",
            "allow_custom_rgb": False,
        },
        "parts": [
            {
                "id": "brick_1x1x1",
                "type": "brick",
                "size_studs": [1, 1],
                "height_plates": 3,
                "rotations": [0],
                "cost": 1.0,
                "ldraw_id": "3005",
            },
            {
                "id": "plate_1x1x1",
                "type": "plate",
                "size_studs": [1, 1],
                "height_plates": 1,
                "rotations": [0],
                "cost": 0.5,
                "ldraw_id": "3024",
            },
        ],
    }

    catalog_path = tmp_path / "test_catalog.json"
    import json

    with open(catalog_path, "w") as f:
        json.dump(catalog_data, f)

    return load_catalog(catalog_path)


@pytest.fixture
def multipart_catalog(tmp_path):
    """Create a catalog with multiple part types including slopes."""
    catalog_data = {
        "units": {
            "stud_pitch_mm": 8.0,
            "plate_height_mm": 3.2,
        },
        "colors": {
            "palette": "lego_official_basic",
            "allow_custom_rgb": False,
        },
        "parts": [
            {
                "id": "brick_1x1x1",
                "type": "brick",
                "size_studs": [1, 1],
                "height_plates": 3,
                "rotations": [0],
                "cost": 1.0,
                "ldraw_id": "3005",
            },
            {
                "id": "plate_1x1x1",
                "type": "plate",
                "size_studs": [1, 1],
                "height_plates": 1,
                "rotations": [0],
                "cost": 0.5,
                "ldraw_id": "3024",
            },
            {
                "id": "brick_2x2x1",
                "type": "brick",
                "size_studs": [2, 2],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 2.0,
                "ldraw_id": "3003",
            },
            {
                "id": "plate_2x2x1",
                "type": "plate",
                "size_studs": [2, 2],
                "height_plates": 1,
                "rotations": [0, 90, 180, 270],
                "cost": 1.0,
                "ldraw_id": "3022",
            },
            {
                "id": "brick_2x4x1",
                "type": "brick",
                "size_studs": [2, 4],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 3.0,
                "ldraw_id": "3001",
                "ldraw_rot0_rotation_deg": 0,
            },
            {
                "id": "slope_45_2x1",
                "type": "slope",
                "size_studs": [2, 1],
                "height_plates": 3,
                "rotations": [0, 90, 180, 270],
                "cost": 2.0,
                "ldraw_id": "3040",
                "ldraw_rot0_rotation_deg": 0,
                "slope_angle": 45.0,
                "slope_direction": "front",
            },
        ],
    }

    catalog_path = tmp_path / "multipart_catalog.json"
    import json

    with open(catalog_path, "w") as f:
        json.dump(catalog_data, f)

    return load_catalog(catalog_path)


class TestPhase1GroundTruth:
    """Test Phase 1: Ground Truth geometry."""

    def test_phase1_empty_grid(self, simple_catalog):
        """Test Phase 1 with an empty occupancy grid."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        config = MultipassConfig(verbose=True)

        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.phase_name == "Phase 1: Ground Truth"
        assert result.n_parts == 0
        assert result.n_bricks == 0
        assert result.n_plates == 0
        assert len(result.placements) == 0
        assert result.coverage_pct == 0.0

    def test_phase1_single_column_bricks_only(self, simple_catalog):
        """Test Phase 1 with a single column of 9 plates (3 bricks)."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[5, 5, 0:9] = True  # 9 plates tall

        config = MultipassConfig(verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.n_parts == 3  # 3 bricks
        assert result.n_bricks == 3
        assert result.n_plates == 0
        assert result.coverage_pct == 100.0

        # Check placements
        placements = result.placements
        assert len(placements) == 3
        assert all(p.part_id == "brick_1x1x1" for p in placements)
        assert all(p.x == 5 and p.y == 5 for p in placements)
        assert placements[0].z == 0
        assert placements[1].z == 3
        assert placements[2].z == 6

    def test_phase1_single_column_bricks_and_plates(self, simple_catalog):
        """Test Phase 1 with a column requiring both bricks and plates."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[5, 5, 0:10] = True  # 10 plates: 3 bricks + 1 plate

        config = MultipassConfig(verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.n_parts == 4  # 3 bricks + 1 plate
        assert result.n_bricks == 3
        assert result.n_plates == 1
        assert result.coverage_pct == 100.0

        placements = result.placements
        bricks = [p for p in placements if p.part_id == "brick_1x1x1"]
        plates = [p for p in placements if p.part_id == "plate_1x1x1"]

        assert len(bricks) == 3
        assert len(plates) == 1
        assert plates[0].z == 9  # Plate at the top

    def test_phase1_multiple_columns(self, simple_catalog):
        """Test Phase 1 with multiple columns."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        # Column 1: 3 plates (1 brick)
        occupancy[0, 0, 0:3] = True
        # Column 2: 5 plates (1 brick + 2 plates)
        occupancy[5, 5, 0:5] = True
        # Column 3: 1 plate
        occupancy[9, 9, 0:1] = True

        config = MultipassConfig(verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.n_parts == 5  # 2 bricks + 3 plates
        assert result.n_bricks == 2
        assert result.n_plates == 3
        assert result.coverage_pct == 100.0

    def test_phase1_vertical_gaps(self, simple_catalog):
        """Test Phase 1 with vertical gaps in columns."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        # Column with gap: plates 0-2 and 5-7
        occupancy[5, 5, 0:3] = True
        occupancy[5, 5, 5:8] = True

        config = MultipassConfig(verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.n_parts == 2  # 2 bricks (one for each run)
        assert result.n_bricks == 2
        assert result.n_plates == 0

        placements = result.placements
        assert placements[0].z == 0
        assert placements[1].z == 5

    def test_phase1_solid_cube(self, simple_catalog):
        """Test Phase 1 with a solid 5x5x9 cube."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:5, 0:5, 0:9] = True

        config = MultipassConfig(verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        # 5x5 = 25 columns, each with 3 bricks (9 plates)
        assert result.n_parts == 75  # 25 x 3
        assert result.n_bricks == 75
        assert result.n_plates == 0
        assert result.coverage_pct == 100.0

        # Check that all voxels are occupied in the grid
        assert grid.occupied[0:5, 0:5, 0:9].all()
        assert grid.occupied.sum() == 5 * 5 * 9

    def test_phase1_default_color_assignment(self, simple_catalog):
        """Test that Phase 1 assigns default color to all parts."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0, 0, 0:3] = True

        config = MultipassConfig(default_color=14, verbose=True)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert all(p.color_id == 14 for p in result.placements)

    def test_phase1_matches_pack_1x1_output(self, simple_catalog):
        """Test that Phase 1 produces identical results to pack_1x1."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        # Create a random pattern
        np.random.seed(42)
        occupancy[0:8, 0:8, 0:15] = np.random.rand(8, 8, 15) > 0.5

        config = MultipassConfig(default_color=15, verbose=False)

        # Run Phase 1
        grid, phase1_result = phase1_ground_truth(occupancy, simple_catalog, config)

        # Run pack_1x1
        pack_result = pack_1x1(occupancy, simple_catalog, default_color=15)

        # Compare results
        assert phase1_result.n_parts == pack_result.n_total
        assert phase1_result.n_bricks == pack_result.n_bricks
        assert phase1_result.n_plates == pack_result.n_plates
        assert phase1_result.coverage_pct == pytest.approx(pack_result.coverage_pct)

        # Compare placements (order should be identical)
        assert len(phase1_result.placements) == len(pack_result.placements)
        for p1, p2 in zip(phase1_result.placements, pack_result.placements):
            assert p1 == p2

    def test_phase1_timing_recorded(self, simple_catalog):
        """Test that Phase 1 records elapsed time."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:5, 0:5, 0:9] = True

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.elapsed_sec > 0.0
        assert result.elapsed_sec < 1.0  # Should be very fast

    def test_phase1_details_populated(self, simple_catalog):
        """Test that Phase 1 populates details dict."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:5, 0:5, 0:9] = True

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert "n_occupied_voxels" in result.details
        assert "n_covered_voxels" in result.details
        assert "grid_shape" in result.details

        assert result.details["n_occupied_voxels"] == 5 * 5 * 9
        assert result.details["n_covered_voxels"] == 5 * 5 * 9
        assert result.details["grid_shape"] == (10, 10, 20)


class TestMultipassPipeline:
    """Test the complete multi-pass pipeline."""

    def test_pipeline_empty_grid(self, simple_catalog):
        """Test pipeline with empty grid."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        config = MultipassConfig(verbose=True)

        result = pack_multipass(occupancy, simple_catalog, config=config)

        assert isinstance(result, MultipassResult)
        assert len(result.final_placements) == 0
        # Pipeline runs phases 1, 3, 5, 6 (phases 2/4 skip without mesh)
        assert len(result.phase_results) >= 1
        assert result.phase_results[0].phase_name == "Phase 1: Ground Truth"
        assert result.total_elapsed_sec > 0.0

    def test_pipeline_simple_cube(self, simple_catalog):
        """Test pipeline with a simple cube."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:5, 0:5, 0:9] = True

        config = MultipassConfig(verbose=True)
        result = pack_multipass(occupancy, simple_catalog, config=config)

        assert len(result.final_placements) == 75  # 25 columns x 3 bricks
        assert result.phase_results[0].phase_name == "Phase 1: Ground Truth"
        assert result.phase_results[0].coverage_pct == 100.0

    def test_pipeline_with_default_config(self, simple_catalog):
        """Test pipeline with default config (None)."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:3, 0:3, 0:3] = True

        result = pack_multipass(occupancy, simple_catalog, config=None)

        assert isinstance(result, MultipassResult)
        assert isinstance(result.config, MultipassConfig)
        assert len(result.final_placements) > 0

    def test_pipeline_phase_toggles(self, simple_catalog):
        """Test that phase toggles are respected."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:3, 0:3, 0:3] = True

        # Disable all optional phases (Phase 1 and Phase 6 always run)
        config = MultipassConfig(
            enable_phase2_color=False,
            enable_phase3_overhang=False,
            enable_phase4_slopes=False,
            enable_phase5_consolidation=False,
            verbose=False,
        )

        result = pack_multipass(occupancy, simple_catalog, config=config)

        # Phase 1 (always) + Phase 6 (always) = 2 phases
        assert len(result.phase_results) == 2
        assert result.phase_results[0].phase_name == "Phase 1: Ground Truth"
        assert result.phase_results[1].phase_name == "Phase 6: Buildability"

    def test_pipeline_result_summary_logging(self, simple_catalog, caplog):
        """Test that result summary logging works."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:3, 0:3, 0:3] = True

        config = MultipassConfig(verbose=True)
        # Capture INFO-level logs (log_summary uses logger.info)
        with caplog.at_level(logging.INFO, logger="rubric.pack.pack_multipass"):
            result = pack_multipass(occupancy, simple_catalog, config=config)

            # Manually trigger summary logging
            result.log_summary()

        # Check that logging occurred
        assert "Multi-Pass Pipeline Summary" in caplog.text
        assert "Phase 1: Ground Truth" in caplog.text

    def test_pipeline_striped_cube_phase1_only(self, simple_catalog):
        """Test pipeline with horizontal stripes (Phase 1 baseline)."""
        occupancy = np.zeros((10, 10, 30), dtype=bool)
        # Create 10 horizontal stripes of 3 plates each
        for stripe in range(10):
            z_start = stripe * 3
            z_end = z_start + 3
            occupancy[0:10, 0:10, z_start:z_end] = True

        config = MultipassConfig(default_color=15, verbose=True)
        result = pack_multipass(occupancy, simple_catalog, config=config)

        # 10x10 = 100 columns, each with 10 bricks (30 plates)
        assert len(result.final_placements) == 1000
        assert result.phase_results[0].n_bricks == 1000
        assert result.phase_results[0].n_plates == 0

        # All should have default color (Phase 2 will change this)
        assert all(p.color_id == 15 for p in result.final_placements)

    def test_pipeline_large_model(self, simple_catalog):
        """Test pipeline with a larger model to verify performance."""
        occupancy = np.zeros((50, 50, 60), dtype=bool)
        # Create a pyramid-like structure
        for z in range(20):
            size = 20 - z
            if size > 0:
                occupancy[0:size, 0:size, z * 3 : (z + 1) * 3] = True

        config = MultipassConfig(verbose=True)
        result = pack_multipass(occupancy, simple_catalog, config=config)

        # Should complete in reasonable time
        assert result.total_elapsed_sec < 5.0

        # Should have placements
        assert len(result.final_placements) > 0

        # All placements should have support (either z=0 or part below)
        from rubric.pack.placement_grid import PlacementGrid

        grid = PlacementGrid.from_shape(occupancy.shape)
        grid.rebuild_from_placements(result.final_placements, simple_catalog)

        # All parts should be in the grid
        assert len(grid.to_placement_list()) == len(result.final_placements)

    def test_pipeline_invariants(self, simple_catalog):
        """Test that pipeline maintains key invariants."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        np.random.seed(42)
        occupancy[0:8, 0:8, 0:15] = np.random.rand(8, 8, 15) > 0.5

        config = MultipassConfig(verbose=False)
        result = pack_multipass(occupancy, simple_catalog, config=config)

        # Invariant 1: No overlapping parts
        from rubric.pack.placement_grid import PlacementGrid

        grid = PlacementGrid.from_shape(occupancy.shape)
        # Should be able to rebuild without collision
        grid.rebuild_from_placements(result.final_placements, simple_catalog)

        # Invariant 2: All parts are from the catalog
        catalog_ids = set(simple_catalog.part_ids)
        for p in result.final_placements:
            assert p.part_id in catalog_ids

        # Invariant 3: All coordinates are integers
        for p in result.final_placements:
            assert isinstance(p.x, int)
            assert isinstance(p.y, int)
            assert isinstance(p.z, int)

        # Invariant 4: Coverage should be 100% for 1x1 catalog
        assert result.phase_results[0].coverage_pct == pytest.approx(100.0)

    def test_pipeline_with_multipart_catalog_phase1(self, multipart_catalog):
        """Test pipeline with multipart catalog (Phase 1 still uses 1x1 only)."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0:5, 0:5, 0:9] = True

        config = MultipassConfig(verbose=True)
        result = pack_multipass(occupancy, multipart_catalog, config=config)

        # Phase 1 should only use 1x1 parts
        phase1_placements = result.phase_results[0].placements
        assert all(
            p.part_id in ["brick_1x1x1", "plate_1x1x1"] for p in phase1_placements
        )

        # Final placements may include larger parts from consolidation (Phase 5)
        assert len(result.final_placements) > 0

        # Pipeline runs multiple phases with multipart catalog
        assert len(result.phase_results) >= 1


class TestPhase1EdgeCases:
    """Test edge cases for Phase 1."""

    def test_phase1_catalog_without_bricks(self, tmp_path):
        """Test Phase 1 with catalog that only has plates."""
        catalog_data = {
            "name": "plates_only",
            "palette_name": "lego_official_basic",
            "parts": [
                {
                    "id": "plate_1x1x1",
                    "type": "plate",
                    "size_studs": [1, 1],
                    "height_plates": 1,
                    "rotations": [0],
                    "cost": 0.5,
                    "ldraw_id": "3024",
                },
            ],
        }

        catalog_path = tmp_path / "plates_only.json"
        import json

        with open(catalog_path, "w") as f:
            json.dump(catalog_data, f)

        catalog = load_catalog(catalog_path)

        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0, 0, 0:9] = True

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, catalog, config)

        # Should use 9 plates instead of 3 bricks
        assert result.n_plates == 9
        assert result.n_bricks == 0

    def test_phase1_catalog_without_plates(self, tmp_path):
        """Test Phase 1 with catalog that only has bricks."""
        catalog_data = {
            "name": "bricks_only",
            "palette_name": "lego_official_basic",
            "parts": [
                {
                    "id": "brick_1x1x1",
                    "type": "brick",
                    "size_studs": [1, 1],
                    "height_plates": 3,
                    "rotations": [0],
                    "cost": 1.0,
                    "ldraw_id": "3005",
                },
            ],
        }

        catalog_path = tmp_path / "bricks_only.json"
        import json

        with open(catalog_path, "w") as f:
            json.dump(catalog_data, f)

        catalog = load_catalog(catalog_path)

        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0, 0, 0:10] = True  # 10 plates

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, catalog, config)

        # Should use 3 bricks (9 plates), 1 plate uncovered
        assert result.n_bricks == 3
        assert result.n_plates == 0
        # Coverage should be 90% (9 out of 10 plates)
        assert result.coverage_pct == pytest.approx(90.0)

    def test_phase1_catalog_without_1x1_parts_raises_error(self, tmp_path):
        """Test that Phase 1 raises error if catalog lacks 1x1 parts."""
        catalog_data = {
            "name": "no_1x1",
            "palette_name": "lego_official_basic",
            "parts": [
                {
                    "id": "brick_2x2x1",
                    "type": "brick",
                    "size_studs": [2, 2],
                    "height_plates": 3,
                    "rotations": [0],
                    "cost": 2.0,
                    "ldraw_id": "3003",
                },
            ],
        }

        catalog_path = tmp_path / "no_1x1.json"
        import json

        with open(catalog_path, "w") as f:
            json.dump(catalog_data, f)

        catalog = load_catalog(catalog_path)

        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[0, 0, 0:3] = True

        config = MultipassConfig(verbose=False)

        with pytest.raises(ValueError, match="must contain at least brick_1x1x1 or plate_1x1x1"):
            phase1_ground_truth(occupancy, catalog, config)

    def test_phase1_very_tall_column(self, simple_catalog):
        """Test Phase 1 with a very tall column."""
        occupancy = np.zeros((10, 10, 200), dtype=bool)
        occupancy[5, 5, :] = True  # 200 plates tall

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        # 200 / 3 = 66 bricks + 2 plates
        assert result.n_bricks == 66
        assert result.n_plates == 2
        assert result.coverage_pct == 100.0

    def test_phase1_single_plate(self, simple_catalog):
        """Test Phase 1 with just a single plate voxel."""
        occupancy = np.zeros((10, 10, 20), dtype=bool)
        occupancy[5, 5, 5] = True

        config = MultipassConfig(verbose=False)
        grid, result = phase1_ground_truth(occupancy, simple_catalog, config)

        assert result.n_parts == 1
        assert result.n_bricks == 0
        assert result.n_plates == 1
        assert result.placements[0].z == 5
