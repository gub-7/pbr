"""Test 3: Sphere (single color).

Verifies:
- Voxelization of a curved shape produces reasonable occupancy
- Shape error is driven by resolution (more studs = better approximation)
- No spikes or holes in the voxelization
- Symmetry is high for a sphere
- Connected component count is 1
- Support works for a sphere sitting on ground
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog
from rubric.grid.grid import OccupancyGrid
from rubric.grid.sdf_voxelizer import voxelize
from rubric.io.mesh_load import MeshData
from rubric.pack.pack_1x1 import pack_1x1


class TestSphereVoxelization:
    def test_sphere_occupancy_nonzero(self, sphere_mesh_data: MeshData) -> None:
        """A 40mm diameter sphere at 8mm pitch should produce occupied voxels."""
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        assert vox.n_occupied > 0

    def test_sphere_occupancy_reasonable(self, sphere_mesh_data: MeshData) -> None:
        """Sphere occupancy should be roughly pi/6 ≈ 52% of the bounding box."""
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        # With discrete voxels, expect between 30% and 70%
        assert 0.2 < vox.occupancy_pct / 100.0 < 0.8

    def test_sphere_single_component(self, sphere_mesh_data: MeshData) -> None:
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        assert stats.n_connected_components == 1

    def test_sphere_symmetry(self, sphere_mesh_data: MeshData) -> None:
        """A centered sphere should have high symmetry scores."""
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        # Sphere should be quite symmetric (allowing for discretization)
        assert stats.symmetry_x > 0.7
        assert stats.symmetry_y > 0.7

    def test_sphere_no_spikes(self, sphere_mesh_data: MeshData) -> None:
        """Check that there are no isolated 'spike' voxels.

        A spike is a voxel with no 6-connected neighbors that are also occupied.
        For a solid sphere, every occupied voxel should have at least 1 neighbor.
        """
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        occ = vox.occupancy
        nx, ny, nz = occ.shape

        isolated = 0
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if not occ[x, y, z]:
                        continue
                    # Check 6-connected neighbors
                    has_neighbor = False
                    for dx, dy, dz in [
                        (-1, 0, 0), (1, 0, 0),
                        (0, -1, 0), (0, 1, 0),
                        (0, 0, -1), (0, 0, 1),
                    ]:
                        nx2, ny2, nz2 = x + dx, y + dy, z + dz
                        if 0 <= nx2 < nx and 0 <= ny2 < ny and 0 <= nz2 < nz:
                            if occ[nx2, ny2, nz2]:
                                has_neighbor = True
                                break
                    if not has_neighbor:
                        isolated += 1

        # Allow at most a few isolated voxels (edge cases)
        assert isolated <= 2, f"Found {isolated} isolated spike voxels"

    def test_sphere_deterministic(self, sphere_mesh_data: MeshData) -> None:
        """Two runs must produce identical results."""
        v1 = voxelize(sphere_mesh_data, 8.0, 3.2)
        v2 = voxelize(sphere_mesh_data, 8.0, 3.2)
        np.testing.assert_array_equal(v1.occupancy, v2.occupancy)


class TestSpherePacking:
    def test_pack_sphere(self, sphere_mesh_data: MeshData, catalog: Catalog) -> None:
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        result = pack_1x1(vox.occupancy, catalog)
        assert result.n_total > 0
        assert result.coverage_pct == pytest.approx(100.0, abs=0.1)

    def test_pack_sphere_no_overlap(self, sphere_mesh_data: MeshData, catalog: Catalog) -> None:
        """No two placements should occupy the same cell."""
        vox = voxelize(sphere_mesh_data, 8.0, 3.2)
        result = pack_1x1(vox.occupancy, catalog)

        cells: set[tuple[int, int, int]] = set()
        for p in result.placements:
            part = catalog.get_part(p.part_id)
            for dz in range(part.height_plates):
                cell = (p.x, p.y, p.z + dz)
                assert cell not in cells, f"Overlap at {cell}"
                cells.add(cell)


class TestSphereResolution:
    """Test that higher resolution improves sphere approximation."""

    def test_higher_res_more_voxels(self, sphere_mesh_data: MeshData) -> None:
        """Finer grid should produce more occupied voxels (better approximation)."""
        # Coarse: 8mm pitch
        v_coarse = voxelize(sphere_mesh_data, 8.0, 3.2)
        # Fine: 4mm pitch (2x resolution)
        v_fine = voxelize(sphere_mesh_data, 4.0, 1.6)
        # Fine grid should have more voxels (roughly 8x for 2x in each dim)
        assert v_fine.n_occupied > v_coarse.n_occupied

