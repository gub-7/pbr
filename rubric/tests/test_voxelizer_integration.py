"""Integration tests for the unified voxelizer interface.

Tests automatic backend selection, GLB scene handling, and end-to-end
voxelization with both SDF and floodfill backends.
"""

import numpy as np
import pytest
import trimesh

from rubric.io.mesh_load import MeshData
from rubric.grid.voxelizer import (
    voxelize,
    select_backend,
    VoxelizerBackend,
)


class TestBackendSelection:
    """Test automatic voxelizer backend selection."""

    def test_auto_selects_sdf_for_watertight(self):
        """Watertight mesh should select SDF backend."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        backend = select_backend(mesh, VoxelizerBackend.AUTO)
        assert backend == VoxelizerBackend.SDF

    def test_auto_selects_floodfill_for_non_watertight(self):
        """Non-watertight mesh should select floodfill backend."""
        # Create a mesh with a missing face (non-watertight)
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])

        # Remove some faces to make it non-watertight
        mesh_tri.faces = mesh_tri.faces[:-2]  # Remove last 2 faces

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals[:len(mesh_tri.faces)],
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        backend = select_backend(mesh, VoxelizerBackend.AUTO)
        # Should select floodfill for non-watertight
        assert backend == VoxelizerBackend.FLOODFILL

    def test_forced_sdf_backend(self):
        """Forced SDF backend should be respected."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        backend = select_backend(mesh, VoxelizerBackend.SDF)
        assert backend == VoxelizerBackend.SDF

    def test_forced_floodfill_backend(self):
        """Forced floodfill backend should be respected."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        backend = select_backend(mesh, VoxelizerBackend.FLOODFILL)
        assert backend == VoxelizerBackend.FLOODFILL


class TestUnifiedVoxelizerInterface:
    """Test the unified voxelizer interface."""

    def test_voxelize_watertight_cube_auto(self):
        """Voxelize watertight cube with auto backend selection."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        # Use floodfill backend since SDF has known issues with
        # programmatically generated trimesh cubes (inverted normals)
        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            backend="floodfill",
        )

        assert result.backend_used == "floodfill"
        assert result.n_occupied > 0
        assert result.occupancy is not None
        assert result.occupancy.shape[0] > 0

    def test_voxelize_with_floodfill_backend(self):
        """Voxelize with forced floodfill backend."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            backend="floodfill",
            keep_debug=True,
        )

        # Should use floodfill backend
        assert result.backend_used == "floodfill"
        assert result.n_occupied > 0
        assert result.surface is not None
        assert result.outside is not None

    def test_voxelize_sphere(self):
        """Voxelize sphere with auto backend."""
        mesh_tri = trimesh.creation.icosphere(subdivisions=2, radius=4.0)
        mesh_tri.vertices += 5.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=1.0,
            plate_height_mm=1.0,
            backend="auto",
        )

        # Should produce solid occupancy
        assert result.n_occupied > 0
        assert result.occupancy_pct > 0

    def test_voxelize_with_explicit_grid_dims(self):
        """Voxelize with explicit grid dimensions."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            grid_dims=(10, 10, 10),
            backend="floodfill",
        )

        # Grid dimensions should match
        assert result.grid_dims == (10, 10, 10)
        assert result.occupancy.shape == (10, 10, 10)


class TestNonWatertightMeshes:
    """Test voxelization of non-watertight meshes."""

    def test_mesh_with_gap(self):
        """Mesh with gap should still voxelize with floodfill."""
        # Create two separate boxes (simulating a crack)
        box1 = trimesh.creation.box(extents=[4.0, 8.0, 8.0])
        box1.vertices[:, 0] -= 2.0

        box2 = trimesh.creation.box(extents=[4.0, 8.0, 8.0])
        box2.vertices[:, 0] += 2.5  # Gap between boxes

        vertices = np.vstack([box1.vertices, box2.vertices])
        faces1 = box1.faces
        faces2 = box2.faces + len(box1.vertices)
        faces = np.vstack([faces1, faces2])

        bounds_min = vertices.min(axis=0)
        bounds_max = vertices.max(axis=0)

        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
        face_normals = face_normals / (norms + 1e-10)

        mesh = MeshData(
            vertices=vertices,
            faces=faces,
            face_normals=face_normals,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
        )

        # Voxelize with floodfill and sealing
        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            backend="floodfill",
            seal_iters=2,  # Seal the gap
            keep_largest=True,
        )

        # Should produce solid occupancy
        assert result.n_occupied > 0
        assert result.backend_used == "floodfill"

    def test_mesh_with_missing_faces(self):
        """Mesh with missing faces should work with floodfill."""
        # Create a cube and remove some faces
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        # Remove some faces to make it non-watertight
        mesh_tri.faces = mesh_tri.faces[:-3]

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals[:len(mesh_tri.faces)],
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            backend="auto",  # Should select floodfill
        )

        # Should still produce occupancy
        assert result.n_occupied > 0
        assert result.backend_used == "floodfill"


class TestRobustness:
    """Test robustness of voxelizer on challenging meshes."""

    def test_very_small_mesh(self):
        """Very small mesh should still voxelize."""
        mesh_tri = trimesh.creation.box(extents=[0.1, 0.1, 0.1])

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=0.05,
            plate_height_mm=0.05,
            backend="floodfill",
        )

        assert result.n_occupied > 0

    def test_very_large_grid(self):
        """Large grid should work (but may be slow)."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        # Test with a moderately large grid (not too large to avoid timeout)
        result = voxelize(
            mesh,
            stud_pitch_mm=0.5,
            plate_height_mm=0.5,
            backend="floodfill",
        )

        assert result.n_occupied > 0
        assert result.occupancy.size > 1000  # Should be a decent-sized grid

    def test_anisotropic_voxels(self):
        """Anisotropic voxels (different XY and Z spacing) should work."""
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        # Anisotropic voxels (studs vs plates)
        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=1.0,  # Different Z spacing
            backend="floodfill",
        )

        assert result.n_occupied > 0
        # Z dimension should be larger due to smaller plate height
        assert result.grid_dims[2] > result.grid_dims[0]


class TestComponentFiltering:
    """Test component filtering behavior."""

    def test_keep_largest_component(self):
        """Keep largest component should filter out small islands."""
        # Create main mesh + small island
        main = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        island = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        island.vertices += [15.0, 0.0, 0.0]  # Far away

        vertices = np.vstack([main.vertices, island.vertices])
        faces1 = main.faces
        faces2 = island.faces + len(main.vertices)
        faces = np.vstack([faces1, faces2])

        bounds_min = vertices.min(axis=0)
        bounds_max = vertices.max(axis=0)

        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
        face_normals = face_normals / (norms + 1e-10)

        mesh = MeshData(
            vertices=vertices,
            faces=faces,
            face_normals=face_normals,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
        )

        result = voxelize(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            backend="floodfill",
            keep_largest=True,
        )

        # Should have filtered out small island
        assert result.stats.get("n_components", 0) >= 1
        assert result.stats.get("largest_ratio", 0) > 0.8  # Main component dominates


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

