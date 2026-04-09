"""Shared test fixtures for Rubric test suite.

Provides programmatically generated test meshes (cube, sphere, textured cube)
so that tests run without any external files.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from rubric.catalog.catalog import Catalog, load_catalog
from rubric.io.mesh_load import MeshData


# ---------------------------------------------------------------------------
# Catalog fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def catalog_path(tmp_path: Path) -> Path:
    """Write a basic 1×1 catalog JSON and return its path."""
    data = {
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
                "cost": 0.4,
                "ldraw_id": "3024",
            },
        ],
    }
    p = tmp_path / "basic_1x1.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


@pytest.fixture
def catalog(catalog_path: Path) -> Catalog:
    """Load the basic 1×1 catalog."""
    return load_catalog(catalog_path)


# ---------------------------------------------------------------------------
# Mesh fixtures
# ---------------------------------------------------------------------------

def _make_cube_mesh(size_mm: float = 40.0) -> trimesh.Trimesh:
    """Create a watertight unit cube scaled to size_mm on each side."""
    mesh = trimesh.creation.box(extents=[size_mm, size_mm, size_mm])
    # Center at origin then shift to positive octant
    mesh.vertices -= mesh.bounds[0]
    return mesh


def _make_sphere_mesh(radius_mm: float = 20.0, subdivisions: int = 3) -> trimesh.Trimesh:
    """Create a watertight icosphere."""
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius_mm)
    # Shift to positive octant
    mesh.vertices -= mesh.bounds[0]
    return mesh


@pytest.fixture
def cube_obj_path(tmp_path: Path) -> Path:
    """Write a cube mesh to an OBJ file and return the path."""
    mesh = _make_cube_mesh(40.0)
    p = tmp_path / "cube.obj"
    mesh.export(str(p), file_type="obj")
    return p


@pytest.fixture
def cube_glb_path(tmp_path: Path) -> Path:
    """Write a cube mesh to a GLB file and return the path."""
    mesh = _make_cube_mesh(40.0)
    p = tmp_path / "cube.glb"
    mesh.export(str(p), file_type="glb")
    return p


@pytest.fixture
def sphere_obj_path(tmp_path: Path) -> Path:
    """Write a sphere mesh to an OBJ file and return the path."""
    mesh = _make_sphere_mesh(20.0)
    p = tmp_path / "sphere.obj"
    mesh.export(str(p), file_type="obj")
    return p


@pytest.fixture
def cube_mesh_data() -> MeshData:
    """Return a MeshData for a 40mm cube (no texture)."""
    mesh = _make_cube_mesh(40.0)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    return MeshData(
        vertices=verts,
        faces=faces,
        face_normals=normals,
        bounds_min=verts.min(axis=0),
        bounds_max=verts.max(axis=0),
    )


@pytest.fixture
def sphere_mesh_data() -> MeshData:
    """Return a MeshData for a 40mm diameter sphere (no texture)."""
    mesh = _make_sphere_mesh(20.0)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    return MeshData(
        vertices=verts,
        faces=faces,
        face_normals=normals,
        bounds_min=verts.min(axis=0),
        bounds_max=verts.max(axis=0),
    )


@pytest.fixture
def textured_cube_mesh_data(tmp_path: Path) -> MeshData:
    """Return a MeshData for a cube with a synthetic rainbow texture.

    Creates a 64×64 RGB texture with horizontal rainbow gradient and
    assigns UV coordinates to the cube faces.
    """
    mesh = _make_cube_mesh(40.0)

    # Create a 64x64 rainbow texture
    tex_size = 64
    texture = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    for col in range(tex_size):
        # Hue varies across columns (simple RGB gradient)
        t = col / (tex_size - 1)
        if t < 1 / 3:
            r = int(255 * (1 - 3 * t))
            g = int(255 * 3 * t)
            b = 0
        elif t < 2 / 3:
            r = 0
            g = int(255 * (2 - 3 * t))
            b = int(255 * (3 * t - 1))
        else:
            r = int(255 * (3 * t - 2))
            g = 0
            b = int(255 * (3 - 3 * t))
        texture[:, col] = [r, g, b]

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)

    # Generate simple UV mapping: project XY to [0,1]
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extent = bmax - bmin
    extent[extent < 1e-10] = 1.0  # avoid division by zero
    uv = np.zeros((len(verts), 2), dtype=np.float64)
    uv[:, 0] = (verts[:, 0] - bmin[0]) / extent[0]
    uv[:, 1] = (verts[:, 1] - bmin[1]) / extent[1]
    # Build per-face-corner UVs (handles UV seams correctly)
    uv_faces = uv[faces]  # (F, 3, 2)

    return MeshData(
        vertices=verts,
        faces=faces,
        face_normals=normals,
        uv=uv,
        uv_faces=uv_faces,
        texture_image=texture,
        bounds_min=bmin,
        bounds_max=bmax,
    )

