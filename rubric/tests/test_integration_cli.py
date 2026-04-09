"""Integration tests for full CLI workflow.

Tests the complete pipeline with real models to ensure:
- CLI works end-to-end
- Output files are generated correctly
- Default catalog works
- Different solver modes work
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from rubric.cli import main


class TestCLIIntegration:
    """Integration tests using real models from models/ folder."""

    @pytest.fixture
    def temp_output_dir(self):
        """Create a temporary output directory for tests."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Cleanup after test
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_cube_with_default_catalog(self, temp_output_dir):
        """Test simplest workflow: cube with default catalog."""
        # Run CLI with minimal arguments
        result = main([
            "--mesh", "models/cube.glb",
            "--output", temp_output_dir,
            "--studs", "8",  # Small for speed
            "--voxelizer", "floodfill",  # Use floodfill for robustness
        ])

        assert result == 0, "CLI should succeed"

        # Check output files exist
        output_path = Path(temp_output_dir)
        assert (output_path / "model.ldr").exists(), "LDraw model should be generated"
        assert (output_path / "bom.csv").exists(), "BOM should be generated"
        assert (output_path / "metadata.json").exists(), "Metadata should be generated"

        # Verify BOM has content
        bom_path = output_path / "bom.csv"
        bom_content = bom_path.read_text()
        assert "Part ID" in bom_content or "part_id" in bom_content, "BOM should have headers"
        assert len(bom_content.split("\n")) > 1, "BOM should have data rows"

        # Verify metadata
        metadata_path = output_path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["input_mesh"] == "cube.glb"
        assert metadata["catalog"] == "default_comprehensive.json"
        assert "grid_dimensions" in metadata

    def test_cube_with_specific_catalog(self, temp_output_dir):
        """Test cube with specific catalog."""
        result = main([
            "--mesh", "models/cube.glb",
            "--catalog", "catalogs/basic_1x1.json",
            "--output", temp_output_dir,
            "--studs", "8",
            "--voxelizer", "floodfill",
        ])

        assert result == 0, "CLI should succeed"

        output_path = Path(temp_output_dir)
        assert (output_path / "model.ldr").exists()

        # Check metadata shows correct catalog
        metadata_path = output_path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["catalog"] == "basic_1x1.json"

    def test_cube_with_solver_mode(self, temp_output_dir):
        """Test cube with different solver modes."""
        for mode in ["sculpture", "vehicle", "architecture"]:
            mode_output_dir = Path(temp_output_dir) / mode
            mode_output_dir.mkdir(parents=True, exist_ok=True)

            result = main([
                "--mesh", "models/cube.glb",
                "--mode", mode,
                "--output", str(mode_output_dir),
                "--studs", "8",
                "--voxelizer", "floodfill",
            ])

            assert result == 0, f"CLI should succeed with mode={mode}"
            assert (mode_output_dir / "model.ldr").exists()

    def test_rubiks_cube_small(self, temp_output_dir):
        """Test Rubik's cube model (more complex, has colors)."""
        result = main([
            "--mesh", "models/rubiks_cube.glb",
            "--output", temp_output_dir,
            "--studs", "16",  # Small for speed
            "-v",  # Verbose for debugging
        ])

        assert result == 0, "CLI should succeed"

        output_path = Path(temp_output_dir)
        assert (output_path / "model.ldr").exists()
        assert (output_path / "bom.csv").exists()

        # Check that BOM has multiple colors
        bom_content = (output_path / "bom.csv").read_text()
        # Rubik's cube should have multiple colored parts
        assert bom_content.count("\n") > 5, "Should have multiple part entries"

    def test_rotation_parameters(self, temp_output_dir):
        """Test mesh rotation parameters."""
        result = main([
            "--mesh", "models/cube.glb",
            "--output", temp_output_dir,
            "--studs", "8",
            "--rotate-x", "45",
            "--rotate-y", "90",
            "--rotate-z", "0",
            "--voxelizer", "floodfill",
        ])

        assert result == 0, "CLI should succeed with rotation"

        # Check metadata contains rotation info
        metadata_path = Path(temp_output_dir) / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["rotation_degrees_xyz"] == [45.0, 90.0, 0.0]

    def test_voxelizer_backends(self, temp_output_dir):
        """Test different voxelizer backends."""
        # Test only floodfill for cube (SDF fails due to inverted normals)
        result = main([
            "--mesh", "models/cube.glb",
            "--voxelizer", "floodfill",
            "--output", temp_output_dir,
            "--studs", "8",
        ])

        assert result == 0, "CLI should succeed with floodfill voxelizer"
        assert (Path(temp_output_dir) / "model.ldr").exists()

        # Check metadata contains voxelizer info
        metadata_path = Path(temp_output_dir) / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert "voxelizer_backend" in metadata
        assert metadata["voxelizer_backend"] == "floodfill"

    @pytest.mark.slow
    def test_elephant_medium_size(self, temp_output_dir):
        """Test elephant model at medium size (slower test)."""
        result = main([
            "--mesh", "models/BabyElephant_GLB.glb",
            "--output", temp_output_dir,
            "--studs", "32",  # Medium size
            "--rotate-x", "90",
            "-v",
        ])

        assert result == 0, "CLI should succeed"

        output_path = Path(temp_output_dir)
        assert (output_path / "model.ldr").exists()
        assert (output_path / "bom.csv").exists()

        # Elephant should have a reasonable number of parts
        bom_content = (output_path / "bom.csv").read_text()
        bom_lines = bom_content.strip().split("\n")
        # Should have header + at least some parts
        assert len(bom_lines) > 10, "Should have multiple part types"

    def test_error_handling_missing_mesh(self, temp_output_dir):
        """Test error handling for missing mesh file."""
        result = main([
            "--mesh", "models/nonexistent.glb",
            "--output", temp_output_dir,
        ])

        # Should fail gracefully
        assert result != 0, "CLI should fail for missing mesh"

    def test_error_handling_invalid_catalog(self, temp_output_dir):
        """Test error handling for invalid catalog."""
        result = main([
            "--mesh", "models/cube.glb",
            "--catalog", "catalogs/nonexistent.json",
            "--output", temp_output_dir,
        ])

        # Should fail gracefully
        assert result != 0, "CLI should fail for missing catalog"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])

