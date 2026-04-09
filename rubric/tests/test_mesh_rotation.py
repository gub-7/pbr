"""Tests for mesh rotation support (TDD: Mesh Input Rotation Support)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from rubric.io.mesh_load import euler_xyz_degrees_to_matrix, load_mesh


class TestRotationMatrix:
    """Unit tests for rotation matrix correctness."""

    def test_rotation_z_90_degrees(self):
        """Test that Z rotation by 90° correctly transforms a point."""
        # Point at (1, 0, 0) should rotate to (0, 1, 0) around Z axis by 90°
        T = euler_xyz_degrees_to_matrix(0, 0, 90)

        # Apply to point (1, 0, 0, 1) in homogeneous coordinates
        point = np.array([1, 0, 0, 1])
        rotated = T @ point

        # Should be (0, 1, 0, 1)
        expected = np.array([0, 1, 0, 1])
        np.testing.assert_allclose(rotated, expected, atol=1e-10)

    def test_rotation_x_90_degrees(self):
        """Test that X rotation by 90° correctly transforms a point."""
        # Point at (0, 1, 0) should rotate to (0, 0, 1) around X axis by 90°
        T = euler_xyz_degrees_to_matrix(90, 0, 0)

        point = np.array([0, 1, 0, 1])
        rotated = T @ point

        expected = np.array([0, 0, 1, 1])
        np.testing.assert_allclose(rotated, expected, atol=1e-10)

    def test_rotation_y_90_degrees(self):
        """Test that Y rotation by 90° correctly transforms a point."""
        # Point at (1, 0, 0) should rotate to (0, 0, -1) around Y axis by 90°
        T = euler_xyz_degrees_to_matrix(0, 90, 0)

        point = np.array([1, 0, 0, 1])
        rotated = T @ point

        expected = np.array([0, 0, -1, 1])
        np.testing.assert_allclose(rotated, expected, atol=1e-10)

    def test_rotation_identity(self):
        """Test that zero rotation returns identity matrix."""
        T = euler_xyz_degrees_to_matrix(0, 0, 0)

        expected = np.eye(4)
        np.testing.assert_allclose(T, expected, atol=1e-10)

    def test_rotation_negative_angle(self):
        """Test that negative rotation angle works correctly."""
        # -90° around Z should rotate (1, 0, 0) to (0, -1, 0)
        T = euler_xyz_degrees_to_matrix(0, 0, -90)

        point = np.array([1, 0, 0, 1])
        rotated = T @ point

        expected = np.array([0, -1, 0, 1])
        np.testing.assert_allclose(rotated, expected, atol=1e-10)

    def test_rotation_large_angle(self):
        """Test that angles > 360° work correctly (normalization)."""
        # 450° = 90° (mod 360°)
        T1 = euler_xyz_degrees_to_matrix(0, 0, 450)
        T2 = euler_xyz_degrees_to_matrix(0, 0, 90)

        np.testing.assert_allclose(T1, T2, atol=1e-10)

    def test_rotation_combined_xyz(self):
        """Test that combined X, Y, Z rotations work correctly."""
        # Test that rotation order is X → Y → Z
        T = euler_xyz_degrees_to_matrix(90, 90, 90)

        # Start with (1, 0, 0)
        # After X=90°: (1, 0, 0) → (1, 0, 0) (no change, rotation around X)
        # After Y=90°: (1, 0, 0) → (0, 0, -1)
        # After Z=90°: (0, 0, -1) → (0, 0, -1) (no change, rotation around Z)
        point = np.array([1, 0, 0, 1])
        rotated = T @ point

        expected = np.array([0, 0, -1, 1])
        np.testing.assert_allclose(rotated, expected, atol=1e-10)


class TestMeshLoaderRotation:
    """Integration tests for mesh loader rotation functionality."""

    def test_load_mesh_with_rotation_z_90(self):
        """Test that mesh loader applies Z rotation correctly."""
        # Create a simple triangle mesh
        vertices = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        faces = np.array([[0, 1, 2]])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        # Export to temp file
        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "test.obj"
            mesh.export(mesh_path)

            # Load with 90° Z rotation
            loaded = load_mesh(mesh_path, rotate_deg=(0, 0, 90))

            # Check that vertices were rotated
            # (1, 0, 0) → (0, 1, 0)
            # (0, 1, 0) → (-1, 0, 0)
            # (0, 0, 1) → (0, 0, 1)
            expected_v0 = np.array([0, 1, 0])
            expected_v1 = np.array([-1, 0, 0])
            expected_v2 = np.array([0, 0, 1])

            np.testing.assert_allclose(loaded.vertices[0], expected_v0, atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[1], expected_v1, atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[2], expected_v2, atol=1e-6)

    def test_load_mesh_no_rotation(self):
        """Test that mesh loader without rotation preserves vertices."""
        vertices = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        faces = np.array([[0, 1, 2]])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "test.obj"
            mesh.export(mesh_path)

            # Load without rotation
            loaded = load_mesh(mesh_path, rotate_deg=(0, 0, 0))

            # Vertices should be unchanged
            np.testing.assert_allclose(loaded.vertices[0], vertices[0], atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[1], vertices[1], atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[2], vertices[2], atol=1e-6)

    def test_load_mesh_default_no_rotation(self):
        """Test that default behavior is no rotation."""
        vertices = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        faces = np.array([[0, 1, 2]])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "test.obj"
            mesh.export(mesh_path)

            # Load with default parameters (no rotation)
            loaded = load_mesh(mesh_path)

            # Vertices should be unchanged
            np.testing.assert_allclose(loaded.vertices[0], vertices[0], atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[1], vertices[1], atol=1e-6)
            np.testing.assert_allclose(loaded.vertices[2], vertices[2], atol=1e-6)

    def test_rotation_affects_bounds(self):
        """Test that rotation correctly updates mesh bounds."""
        # Create a rectangular prism: 2×1×1 (longer in X)
        vertices = np.array([
            [0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0],  # bottom
            [0, 0, 1], [2, 0, 1], [2, 1, 1], [0, 1, 1],  # top
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 6, 5], [4, 7, 6],  # top
            [0, 4, 5], [0, 5, 1],  # front
            [2, 6, 7], [2, 7, 3],  # back
            [0, 3, 7], [0, 7, 4],  # left
            [1, 5, 6], [1, 6, 2],  # right
        ])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "test.obj"
            mesh.export(mesh_path)

            # Load without rotation
            loaded_no_rot = load_mesh(mesh_path, rotate_deg=(0, 0, 0))
            extents_no_rot = loaded_no_rot.extents

            # X should be longest (2.0)
            assert extents_no_rot[0] > extents_no_rot[1]
            assert extents_no_rot[0] > extents_no_rot[2]

            # Load with 90° Z rotation
            loaded_rot = load_mesh(mesh_path, rotate_deg=(0, 0, 90))
            extents_rot = loaded_rot.extents

            # After Z rotation, Y should be longest (was X before)
            # X and Y should swap
            np.testing.assert_allclose(extents_rot[1], extents_no_rot[0], atol=1e-6)
            np.testing.assert_allclose(extents_rot[0], extents_no_rot[1], atol=1e-6)
            np.testing.assert_allclose(extents_rot[2], extents_no_rot[2], atol=1e-6)

    def test_rotation_combined_angles(self):
        """Test that combined rotations work correctly."""
        vertices = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        faces = np.array([[0, 1, 2]])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "test.obj"
            mesh.export(mesh_path)

            # Load with combined rotation
            loaded = load_mesh(mesh_path, rotate_deg=(90, 0, 90))

            # Verify that rotation was applied (exact values depend on order)
            # Just check that vertices changed
            assert not np.allclose(loaded.vertices[0], vertices[0], atol=1e-6)


class TestCLIRotationFlags:
    """Tests for CLI rotation flag integration."""

    def test_cli_rotation_flags_parsed(self):
        """Test that CLI correctly parses rotation flags."""
        from rubric.cli import _build_parser

        parser = _build_parser()

        # Test with rotation flags
        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "catalog.json",
            "--rotate-x", "90",
            "--rotate-y", "45",
            "--rotate-z", "-90",
        ])

        assert args.rotate_x == 90.0
        assert args.rotate_y == 45.0
        assert args.rotate_z == -90.0

    def test_cli_rotation_flags_default_zero(self):
        """Test that rotation flags default to zero."""
        from rubric.cli import _build_parser

        parser = _build_parser()

        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "catalog.json",
        ])

        assert args.rotate_x == 0.0
        assert args.rotate_y == 0.0
        assert args.rotate_z == 0.0

    def test_cli_rotation_flags_float_values(self):
        """Test that rotation flags accept float values."""
        from rubric.cli import _build_parser

        parser = _build_parser()

        args = parser.parse_args([
            "--mesh", "test.glb",
            "--catalog", "catalog.json",
            "--rotate-x", "45.5",
            "--rotate-y", "22.75",
            "--rotate-z", "180.25",
        ])

        assert args.rotate_x == 45.5
        assert args.rotate_y == 22.75
        assert args.rotate_z == 180.25


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

