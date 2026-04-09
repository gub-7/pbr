"""Tests for TDD fixes in mesh loading: GridTransform and UV face-corner extraction."""

import numpy as np
import pytest

from rubric.io.mesh_load import GridTransform, MeshData, load_mesh, center_and_scale


class TestGridTransform:
    """Test GridTransform coordinate mapping."""

    def test_grid_transform_creation(self):
        """Test GridTransform can be created with origin and step."""
        origin = np.array([0.0, 0.0, 0.0])
        step = np.array([8.0, 8.0, 3.2])
        gt = GridTransform(origin_mm=origin, step_mm=step)
        
        assert np.allclose(gt.origin_mm, origin)
        assert np.allclose(gt.step_mm, step)

    def test_grid_cell_center_mm_origin(self):
        """Test grid cell center calculation at origin."""
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        # Cell (0, 0, 0) center should be at (4.0, 4.0, 1.6)
        center = gt.grid_cell_center_mm(0, 0, 0)
        expected = np.array([4.0, 4.0, 1.6])
        assert np.allclose(center, expected)

    def test_grid_cell_center_mm_offset(self):
        """Test grid cell center calculation with offset cells."""
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        # Cell (1, 2, 3) center
        center = gt.grid_cell_center_mm(1, 2, 3)
        expected = np.array([12.0, 20.0, 11.2])  # (1+0.5)*8, (2+0.5)*8, (3+0.5)*3.2
        assert np.allclose(center, expected)

    def test_grid_cell_center_mm_with_origin_offset(self):
        """Test grid cell center with non-zero origin."""
        gt = GridTransform(
            origin_mm=np.array([10.0, 20.0, 5.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        # Cell (0, 0, 0) center with offset origin
        center = gt.grid_cell_center_mm(0, 0, 0)
        expected = np.array([14.0, 24.0, 6.6])  # origin + 0.5*step
        assert np.allclose(center, expected)

    def test_grid_face_center_mm_top_face(self):
        """Test face center calculation for top (+Z) face."""
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        # Top face of cell (0, 0, 0)
        face_center = gt.grid_face_center_mm(0, 0, 0, (0, 0, 1))
        expected = np.array([4.0, 4.0, 3.2])  # cell center + 0.5*step in Z
        assert np.allclose(face_center, expected)

    def test_grid_face_center_mm_side_faces(self):
        """Test face center calculation for side faces."""
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        # +X face of cell (1, 1, 1)
        face_center = gt.grid_face_center_mm(1, 1, 1, (1, 0, 0))
        expected = np.array([16.0, 12.0, 4.8])  # cell center + 0.5*step in X
        assert np.allclose(face_center, expected)
        
        # -Y face of cell (1, 1, 1)
        face_center = gt.grid_face_center_mm(1, 1, 1, (0, -1, 0))
        expected = np.array([12.0, 8.0, 4.8])  # cell center - 0.5*step in Y
        assert np.allclose(face_center, expected)

    def test_grid_transform_consistency(self):
        """Test that multiple calls return consistent results."""
        gt = GridTransform(
            origin_mm=np.array([0.0, 0.0, 0.0]),
            step_mm=np.array([8.0, 8.0, 3.2])
        )
        
        center1 = gt.grid_cell_center_mm(5, 7, 3)
        center2 = gt.grid_cell_center_mm(5, 7, 3)
        assert np.allclose(center1, center2)


class TestMeshDataUVFaces:
    """Test MeshData UV face-corner extraction."""

    def test_mesh_data_has_uv_faces_field(self):
        """Test that MeshData has uv_faces field."""
        mesh = MeshData(
            vertices=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.zeros((1, 3)),
        )
        
        # Should have uv_faces field (even if None)
        assert hasattr(mesh, 'uv_faces')
        assert mesh.uv_faces is None

    def test_mesh_data_with_uv_faces(self):
        """Test MeshData with UV face-corner data."""
        uv_faces = np.array([
            [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
        ])
        
        mesh = MeshData(
            vertices=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.zeros((1, 3)),
            uv_faces=uv_faces,
            texture_image=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        
        assert mesh.uv_faces is not None
        assert mesh.uv_faces.shape == (1, 3, 2)
        assert mesh.has_texture  # Should be True with uv_faces and texture

    def test_mesh_data_has_texture_requires_uv_faces(self):
        """Test that has_texture checks for uv_faces, not uv."""
        # With legacy uv but no uv_faces
        mesh1 = MeshData(
            vertices=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.zeros((1, 3)),
            uv=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]),
            texture_image=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        assert not mesh1.has_texture  # uv_faces is None
        
        # With uv_faces
        mesh2 = MeshData(
            vertices=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]]),
            face_normals=np.zeros((1, 3)),
            uv_faces=np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]]),
            texture_image=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        assert mesh2.has_texture  # uv_faces is present


class TestUVFaceExtractionIntegration:
    """Integration tests for UV face-corner extraction from real meshes."""

    def test_load_textured_cube_extracts_uv_faces(self, textured_cube_path):
        """Test that loading a textured cube extracts uv_faces."""
        mesh = load_mesh(textured_cube_path)

        # If mesh has UVs, should have uv_faces extracted
        if mesh.uv is not None:
            assert mesh.uv_faces is not None
            assert mesh.uv_faces.ndim == 3
            assert mesh.uv_faces.shape[1] == 3  # 3 corners per face
            assert mesh.uv_faces.shape[2] == 2  # (u, v) coordinates

            # Number of UV faces should match number of mesh faces
            assert mesh.uv_faces.shape[0] == len(mesh.faces)
        else:
            # Mesh without UVs - this is OK, just log it
            import logging
            logging.info("Test mesh has no UVs - skipping uv_faces validation")

    def test_uv_faces_shape_consistency(self, textured_cube_path):
        """Test that uv_faces shape is consistent with faces."""
        mesh = load_mesh(textured_cube_path)
        
        if mesh.uv_faces is not None:
            n_faces = len(mesh.faces)
            assert mesh.uv_faces.shape == (n_faces, 3, 2)

    def test_center_and_scale_preserves_uv_faces(self, textured_cube_path):
        """Test that center_and_scale preserves uv_faces."""
        mesh = load_mesh(textured_cube_path)
        
        if mesh.uv_faces is not None:
            original_uv_faces = mesh.uv_faces.copy()
            
            # Scale mesh
            scaled_mesh, _ = center_and_scale(
                mesh,
                target_size_studs=32,
                stud_pitch_mm=8.0,
                plate_height_mm=3.2,
            )
            
            # uv_faces should be preserved (UVs don't change with scaling)
            assert scaled_mesh.uv_faces is not None
            assert np.allclose(scaled_mesh.uv_faces, original_uv_faces)


@pytest.fixture
def textured_cube_path(tmp_path):
    """Create a simple textured cube GLB for testing."""
    # Use existing test cube if available
    import os
    cube_path = "models/cube.glb"
    if os.path.exists(cube_path):
        return cube_path
    
    # Skip if no test cube available
    pytest.skip("Test cube not available")
