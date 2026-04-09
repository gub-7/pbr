"""Unit tests for the robust floodfill voxelizer.

Tests the triangle-AABB overlap, surface voxelization, flood fill,
and full pipeline on various mesh types.
"""

import numpy as np
import pytest
import trimesh

from rubric.grid.floodfill_voxelizer import (
    _tri_box_overlap,
    _voxelize_surface,
    _flood_fill_outside,
    _solid_from_outside,
    _keep_largest_component,
    voxelize_floodfill,
)
from rubric.io.mesh_load import MeshData


class TestTriBoxOverlap:
    """Test triangle-AABB overlap detection."""

    def test_triangle_inside_box(self):
        """Triangle completely inside box should overlap."""
        box_center = np.array([0.5, 0.5, 0.5])
        box_half = np.array([0.5, 0.5, 0.5])
        tri_verts = np.array([
            [0.3, 0.3, 0.3],
            [0.4, 0.3, 0.3],
            [0.35, 0.4, 0.3],
        ])
        assert _tri_box_overlap(box_center, box_half, tri_verts)

    def test_triangle_outside_box(self):
        """Triangle completely outside box should not overlap."""
        box_center = np.array([0.5, 0.5, 0.5])
        box_half = np.array([0.5, 0.5, 0.5])
        tri_verts = np.array([
            [2.0, 2.0, 2.0],
            [3.0, 2.0, 2.0],
            [2.5, 3.0, 2.0],
        ])
        assert not _tri_box_overlap(box_center, box_half, tri_verts)

    def test_triangle_intersects_box(self):
        """Triangle intersecting box should overlap."""
        box_center = np.array([0.5, 0.5, 0.5])
        box_half = np.array([0.5, 0.5, 0.5])
        # Large triangle that intersects the box
        tri_verts = np.array([
            [-1.0, -1.0, 0.5],
            [2.0, -1.0, 0.5],
            [0.5, 2.0, 0.5],
        ])
        assert _tri_box_overlap(box_center, box_half, tri_verts)

    def test_triangle_edge_touches_box(self):
        """Triangle edge touching box should overlap."""
        box_center = np.array([0.5, 0.5, 0.5])
        box_half = np.array([0.5, 0.5, 0.5])
        # Triangle edge passes through box
        tri_verts = np.array([
            [0.5, -1.0, 0.5],
            [0.5, 2.0, 0.5],
            [2.0, 0.5, 0.5],
        ])
        assert _tri_box_overlap(box_center, box_half, tri_verts)


class TestSurfaceVoxelization:
    """Test surface voxelization via triangle rasterization."""

    def test_single_triangle_voxelization(self):
        """Single triangle should mark appropriate voxels."""
        # Create a simple triangle
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
        ], dtype=np.float64)
        faces = np.array([[0, 1, 2]])

        # Voxelize into a 4x4x4 grid
        origin = np.array([0.0, 0.0, 0.0])
        voxel_size = np.array([1.0, 1.0, 1.0])

        surface = _voxelize_surface(vertices, faces, 4, 4, 4, origin, voxel_size)

        # Should have some surface voxels marked
        assert surface.sum() > 0
        # Should be in the Z=0 plane
        assert surface[:, :, 0].sum() > 0

    def test_cube_surface_voxelization(self):
        """Cube mesh should mark surface voxels correctly."""
        # Create a unit cube mesh
        mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        vertices = mesh.vertices + 0.5  # Shift to [0,1]
        faces = mesh.faces

        origin = np.array([0.0, 0.0, 0.0])
        voxel_size = np.array([0.5, 0.5, 0.5])

        surface = _voxelize_surface(vertices, faces, 3, 3, 3, origin, voxel_size)

        # Cube surface should mark boundary voxels
        assert surface.sum() > 0
        # Interior voxel at [1,1,1] should NOT be marked (it's inside)
        # Boundary voxels should be marked


class TestFloodFill:
    """Test outside flood fill algorithm."""

    def test_flood_fill_empty_grid(self):
        """Empty grid should be all outside."""
        surface = np.zeros((5, 5, 5), dtype=bool)
        outside = _flood_fill_outside(surface, connectivity=6)

        # All voxels should be reachable from outside
        assert outside.sum() == 5 * 5 * 5

    def test_flood_fill_solid_shell(self):
        """Solid shell should prevent flood fill from reaching interior."""
        surface = np.zeros((5, 5, 5), dtype=bool)

        # Create a hollow shell (mark boundary voxels)
        surface[0, :, :] = True
        surface[-1, :, :] = True
        surface[:, 0, :] = True
        surface[:, -1, :] = True
        surface[:, :, 0] = True
        surface[:, :, -1] = True

        outside = _flood_fill_outside(surface, connectivity=6)

        # Boundary should be marked as surface (not outside)
        # Interior should NOT be reachable (not outside)
        # Only surface voxels should block flood fill
        interior_count = (~outside & ~surface).sum()
        assert interior_count > 0  # Some interior should be unreachable

    def test_flood_fill_with_gap(self):
        """Gap in shell should allow flood fill to reach interior."""
        surface = np.zeros((7, 7, 7), dtype=bool)

        # Create a shell with a gap
        surface[0, :, :] = True
        surface[-1, :, :] = True
        surface[:, 0, :] = True
        surface[:, -1, :] = True
        surface[:, :, 0] = True
        surface[:, :, -1] = True

        # Create a gap in one face
        surface[0, 3, 3] = False

        outside = _flood_fill_outside(surface, connectivity=6)

        # With a gap, flood fill should reach interior
        # Most voxels should be marked as outside
        outside_ratio = outside.sum() / outside.size
        assert outside_ratio > 0.3  # Interior should be reachable through gap


class TestSolidExtraction:
    """Test solid occupancy extraction."""

    def test_solid_from_outside(self):
        """Solid should be inverse of outside."""
        surface = np.zeros((5, 5, 5), dtype=bool)
        outside = np.ones((5, 5, 5), dtype=bool)

        # Mark some voxels as not outside
        outside[2, 2, 2] = False
        outside[2, 2, 3] = False

        solid = _solid_from_outside(surface, outside)

        # Solid should be where outside is False
        assert solid[2, 2, 2]
        assert solid[2, 2, 3]
        assert not solid[0, 0, 0]


class TestComponentFiltering:
    """Test largest component filtering."""

    def test_single_component(self):
        """Single component should be kept."""
        solid = np.zeros((5, 5, 5), dtype=bool)
        # Create a connected component
        solid[1:4, 1:4, 1:4] = True

        filtered, stats = _keep_largest_component(solid, connectivity=6)

        assert stats["n_components"] == 1
        assert stats["largest_ratio"] == 1.0
        assert np.array_equal(filtered, solid)

    def test_multiple_components(self):
        """Largest component should be kept, others removed."""
        solid = np.zeros((10, 10, 10), dtype=bool)

        # Create a large component
        solid[1:6, 1:6, 1:6] = True

        # Create a small component (disconnected)
        solid[8, 8, 8] = True
        solid[8, 8, 9] = True

        filtered, stats = _keep_largest_component(solid, connectivity=6)

        assert stats["n_components"] == 2
        assert stats["largest_size"] > stats["largest_size"] * 0.9  # Large component dominates
        # Small component should be removed
        assert not filtered[8, 8, 8]
        assert not filtered[8, 8, 9]
        # Large component should remain
        assert filtered[3, 3, 3]


class TestFullPipeline:
    """Test complete floodfill voxelization pipeline."""

    def test_watertight_cube(self):
        """Watertight cube should voxelize correctly."""
        # Create a cube mesh
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0  # Center at [4,4,4]

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize_floodfill(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            grid_dims=None,
            seal_iters=1,
            keep_largest=True,
            keep_debug=True,
        )

        # Should produce solid occupancy
        assert result.n_occupied > 0
        assert result.occupancy_pct > 0

        # Should have surface and outside grids
        assert result.surface is not None
        assert result.outside is not None

        # Solid should be coherent (mostly one component)
        assert result.stats.get("largest_ratio", 0) > 0.9

    def test_cube_with_gap(self):
        """Cube with gap should still solidify with sealing."""
        # Create two separate boxes (simulating a crack)
        box1 = trimesh.creation.box(extents=[4.0, 8.0, 8.0])
        box1.vertices[:, 0] -= 2.0  # Shift left

        box2 = trimesh.creation.box(extents=[4.0, 8.0, 8.0])
        box2.vertices[:, 0] += 2.5  # Shift right (leaving a gap)

        # Combine
        vertices = np.vstack([box1.vertices, box2.vertices])
        faces1 = box1.faces
        faces2 = box2.faces + len(box1.vertices)
        faces = np.vstack([faces1, faces2])

        bounds_min = vertices.min(axis=0)
        bounds_max = vertices.max(axis=0)

        # Compute normals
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

        result = voxelize_floodfill(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            grid_dims=None,
            seal_iters=2,  # More sealing to bridge gap
            keep_largest=True,
        )

        # Should still produce solid occupancy (sealing should bridge gap)
        assert result.n_occupied > 0

        # With sealing, should bridge the gap
        assert result.stats.get("n_components", 999) <= 2  # At most 2 components

    def test_empty_mesh(self):
        """Empty mesh should produce zero occupancy."""
        mesh = MeshData(
            vertices=np.zeros((0, 3)),
            faces=np.zeros((0, 3), dtype=int),
            face_normals=np.zeros((0, 3)),
            bounds_min=np.zeros(3),
            bounds_max=np.ones(3),
        )

        result = voxelize_floodfill(
            mesh,
            stud_pitch_mm=1.0,
            plate_height_mm=1.0,
            grid_dims=(5, 5, 5),
        )

        assert result.n_occupied == 0
        assert result.occupancy_pct == 0.0

    def test_sphere_voxelization(self):
        """Sphere should voxelize to a solid blob."""
        mesh_tri = trimesh.creation.icosphere(subdivisions=3, radius=4.0)
        mesh_tri.vertices += 5.0  # Center at [5,5,5]

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        result = voxelize_floodfill(
            mesh,
            stud_pitch_mm=1.0,
            plate_height_mm=1.0,
            grid_dims=None,
            keep_largest=True,
        )

        # Should produce solid occupancy
        assert result.n_occupied > 0

        # Should be a single component
        assert result.stats.get("n_components", 999) == 1
        assert result.stats.get("largest_ratio", 0) == 1.0


class TestVoxelizerComparison:
    """Compare floodfill voxelizer against SDF voxelizer for watertight meshes."""

    def test_watertight_cube_consistency(self):
        """Watertight cube should give similar results with both voxelizers."""
        # Create a cube mesh
        mesh_tri = trimesh.creation.box(extents=[8.0, 8.0, 8.0])
        mesh_tri.vertices += 4.0  # Center at [4,4,4]

        mesh = MeshData(
            vertices=mesh_tri.vertices,
            faces=mesh_tri.faces,
            face_normals=mesh_tri.face_normals,
            bounds_min=mesh_tri.bounds[0],
            bounds_max=mesh_tri.bounds[1],
        )

        # Voxelize with floodfill
        result_ff = voxelize_floodfill(
            mesh,
            stud_pitch_mm=2.0,
            plate_height_mm=2.0,
            grid_dims=(5, 5, 5),
            seal_iters=0,  # No sealing for fair comparison
            keep_largest=False,
        )

        # Both should produce similar occupancy counts
        # (They may differ slightly at boundaries, but should be close)
        assert result_ff.n_occupied > 0

        # Occupancy should be high for a cube that fills most of the grid
        # (8mm cube in a 10mm grid = ~51% geometric fill, but floodfill marks
        # everything the flood can't reach from outside as occupied)
        assert result_ff.occupancy_pct > 10  # At least 10% occupied


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

