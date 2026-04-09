"""Test 1: Unit cube, no texture.

Verifies:
- Catalog loads and validates correctly
- Mesh loading works for OBJ and GLB
- Voxelization produces correct occupancy for a simple box
- Packing fills the cube with bricks and plates
- Grid stats are sane (symmetry ~1, 1 component, all supported)
- LDraw export produces a valid file
- BOM is correct
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog, load_catalog
from rubric.io.mesh_load import MeshData, load_mesh, center_and_scale
from rubric.grid.voxelizer import voxelize
from rubric.grid.grid import OccupancyGrid
from rubric.pack.pack_1x1 import pack_1x1
from rubric.export.ldraw import export_ldr
from rubric.export.bom import compute_bom, export_bom_csv, bom_summary


# ── Catalog tests ───────────────────────────────────────────────────

class TestCatalog:
    def test_load_basic_catalog(self, catalog_path: Path) -> None:
        cat = load_catalog(catalog_path)
        assert len(cat.parts) == 2
        assert cat.quantum.dx_stud == 1
        assert cat.quantum.dy_stud == 1
        assert cat.quantum.dz_plate == 1

    def test_catalog_part_lookup(self, catalog: Catalog) -> None:
        brick = catalog.get_part("brick_1x1x1")
        assert brick.height_plates == 3
        assert brick.size_studs == (1, 1)
        assert brick.ldraw_id == "3005"

        plate = catalog.get_part("plate_1x1x1")
        assert plate.height_plates == 1
        assert plate.ldraw_id == "3024"

    def test_catalog_unknown_part_raises(self, catalog: Catalog) -> None:
        with pytest.raises(KeyError):
            catalog.get_part("nonexistent_part")

    def test_catalog_stud_pitch(self, catalog: Catalog) -> None:
        assert catalog.stud_pitch_mm == 8.0
        assert catalog.plate_height_mm == 3.2

    def test_catalog_rejects_empty(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.json"
        p.write_text('{"parts": []}', encoding="utf-8")
        with pytest.raises(ValueError, match="at least one part"):
            load_catalog(p)

    def test_catalog_rejects_duplicate_ids(self, tmp_path: Path) -> None:
        import json
        data = {
            "parts": [
                {"id": "a", "type": "brick", "size_studs": [1, 1], "height_plates": 3},
                {"id": "a", "type": "plate", "size_studs": [1, 1], "height_plates": 1},
            ]
        }
        p = tmp_path / "dup.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_catalog(p)


# ── Mesh loading tests ──────────────────────────────────────────────

class TestMeshLoad:
    def test_load_obj(self, cube_obj_path: Path) -> None:
        mesh = load_mesh(cube_obj_path)
        assert mesh.vertices.shape[1] == 3
        assert mesh.faces.shape[1] == 3
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0

    def test_load_glb(self, cube_glb_path: Path) -> None:
        mesh = load_mesh(cube_glb_path)
        assert mesh.vertices.shape[1] == 3
        assert len(mesh.vertices) > 0

    def test_mesh_extents(self, cube_mesh_data: MeshData) -> None:
        # 40mm cube
        ext = cube_mesh_data.extents
        np.testing.assert_allclose(ext, [40.0, 40.0, 40.0], atol=0.1)

    def test_center_and_scale(self, cube_mesh_data: MeshData) -> None:
        scaled, info = center_and_scale(cube_mesh_data, 10, 8.0, 3.2)
        # Longest dim should map to ~10 studs * 8mm = 80mm
        assert scaled.bounds_min[0] == pytest.approx(0.0, abs=0.01)
        assert scaled.bounds_min[1] == pytest.approx(0.0, abs=0.01)
        assert scaled.bounds_min[2] == pytest.approx(0.0, abs=0.01)
        assert info["scale_factor"] > 0

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_mesh("/nonexistent/mesh.obj")

    def test_no_texture(self, cube_mesh_data: MeshData) -> None:
        assert not cube_mesh_data.has_texture


# ── Voxelization tests ──────────────────────────────────────────────

class TestVoxelizeCube:
    def test_cube_occupancy_nonzero(self, cube_mesh_data: MeshData) -> None:
        """A 40mm cube at 8mm pitch should produce a 5×5×N grid with high fill."""
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        assert vox.n_occupied > 0
        assert vox.occupancy.shape[0] == 5  # 40/8
        assert vox.occupancy.shape[1] == 5

    def test_cube_occupancy_nearly_full(self, cube_mesh_data: MeshData) -> None:
        """A cube should fill nearly all voxels (minus boundary effects)."""
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        total = vox.occupancy.size
        # Expect at least 50% fill for a cube (boundary voxels may miss)
        assert vox.n_occupied / total > 0.5

    def test_explicit_grid_dims(self, cube_mesh_data: MeshData) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill", grid_dims=(5, 5, 13))
        assert vox.grid_dims == (5, 5, 13)

    def test_deterministic(self, cube_mesh_data: MeshData) -> None:
        """Two runs with same input must produce identical output."""
        v1 = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        v2 = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        np.testing.assert_array_equal(v1.occupancy, v2.occupancy)


# ── Grid analysis tests ─────────────────────────────────────────────

class TestGridAnalysis:
    def test_cube_symmetry(self, cube_mesh_data: MeshData) -> None:
        """A centered cube should have near-perfect symmetry."""
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        # Cube is symmetric
        assert stats.symmetry_x > 0.8
        assert stats.symmetry_y > 0.8

    def test_cube_single_component(self, cube_mesh_data: MeshData) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        assert stats.n_connected_components == 1

    def test_cube_all_supported(self, cube_mesh_data: MeshData) -> None:
        """A solid cube sitting on the ground should be fully supported."""
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        # After voxelization of a cube sitting on ground, all should be supported
        assert stats.n_unsupported == 0

    def test_debug_slices(self, cube_mesh_data: MeshData) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        grid = OccupancyGrid(occ=vox.occupancy)
        slices = grid.debug_slices()
        assert len(slices) == 5  # 3 XY + 1 XZ + 1 YZ
        for name, s in slices.items():
            assert s.ndim == 2

    def test_summary_string(self, cube_mesh_data: MeshData) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        grid = OccupancyGrid(occ=vox.occupancy)
        summary = grid.summary()
        assert "Grid:" in summary
        assert "Occupied:" in summary

    def test_support_columns(self) -> None:
        """Test that support columns are added for floating voxels."""
        occ = np.zeros((3, 3, 5), dtype=bool)
        # Place a floating block at z=3,4
        occ[1, 1, 3] = True
        occ[1, 1, 4] = True
        grid = OccupancyGrid(occ=occ)
        stats = grid.compute_stats()
        assert stats.n_unsupported > 0

        added = grid.add_support_columns()
        assert added > 0

        stats2 = grid.compute_stats()
        assert stats2.n_unsupported == 0


# ── Packing tests ───────────────────────────────────────────────────

class TestPack1x1Cube:
    def test_pack_cube(self, cube_mesh_data: MeshData, catalog: Catalog) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)
        assert result.n_total > 0
        assert result.coverage_pct == pytest.approx(100.0, abs=0.1)

    def test_pack_uses_bricks_and_plates(self, cube_mesh_data: MeshData, catalog: Catalog) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)
        # A cube should have some bricks (runs of 3+ plates)
        assert result.n_bricks > 0 or result.n_plates > 0

    def test_pack_no_overlap(self, cube_mesh_data: MeshData, catalog: Catalog) -> None:
        """Verify no two placements occupy the same voxel."""
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)

        occupied_cells: set[tuple[int, int, int]] = set()
        for p in result.placements:
            part = catalog.get_part(p.part_id)
            for dz in range(part.height_plates):
                cell = (p.x, p.y, p.z + dz)
                assert cell not in occupied_cells, f"Overlap at {cell}"
                occupied_cells.add(cell)

    def test_pack_maximizes_bricks(self, catalog: Catalog) -> None:
        """A column of 7 plates should become 2 bricks + 1 plate."""
        occ = np.zeros((1, 1, 7), dtype=bool)
        occ[0, 0, :] = True
        result = pack_1x1(occ, catalog)
        assert result.n_bricks == 2  # 2 * 3 = 6 plates
        assert result.n_plates == 1  # 7 - 6 = 1 plate

    def test_pack_exact_brick_height(self, catalog: Catalog) -> None:
        """A column of 6 plates should become exactly 2 bricks, 0 plates."""
        occ = np.zeros((1, 1, 6), dtype=bool)
        occ[0, 0, :] = True
        result = pack_1x1(occ, catalog)
        assert result.n_bricks == 2
        assert result.n_plates == 0

    def test_pack_single_plate(self, catalog: Catalog) -> None:
        """A single occupied cell should become 1 plate."""
        occ = np.zeros((1, 1, 1), dtype=bool)
        occ[0, 0, 0] = True
        result = pack_1x1(occ, catalog)
        assert result.n_bricks == 0
        assert result.n_plates == 1


# ── LDraw export tests ──────────────────────────────────────────────

class TestLDrawExport:
    def test_export_cube(self, cube_mesh_data: MeshData, catalog: Catalog, tmp_path: Path) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)

        ldr_path = export_ldr(
            result.placements, catalog,
            tmp_path / "model.ldr",
            model_name="Test Cube",
        )
        assert ldr_path.exists()
        content = ldr_path.read_text(encoding="utf-8")
        assert "Test Cube" in content
        assert "3005.dat" in content or "3024.dat" in content

    def test_export_with_steps(self, cube_mesh_data: MeshData, catalog: Catalog, tmp_path: Path) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)

        ldr_path = export_ldr(
            result.placements, catalog,
            tmp_path / "stepped.ldr",
            step_every_z=3,
        )
        content = ldr_path.read_text(encoding="utf-8")
        assert "0 STEP" in content

    def test_ldraw_coordinates(self, catalog: Catalog, tmp_path: Path) -> None:
        """Verify LDraw coordinate mapping for a single brick at (0,0,0)."""
        from rubric.pack.pack_1x1 import Placement

        placements = [Placement("brick_1x1x1", 0, 0, 0, 0, 15)]
        ldr_path = export_ldr(placements, catalog, tmp_path / "single.ldr")
        content = ldr_path.read_text(encoding="utf-8")

        # Expected: 1 15 10 -24 10 1 0 0 0 1 0 0 0 1 3005.dat
        # X = 0*20+10 = 10, Y = -(0+3)*8 = -24, Z = 0*20+10 = 10
        # Accept both integer and float formatting
        assert ("1 15 10 -24 10 1 0 0 0 1 0 0 0 1 3005.dat" in content or
                "1 15 10.0 -24 10.0 1 0 0 0 1 0 0 0 1 3005.dat" in content)

    def test_ldraw_coordinate_offset(self, catalog: Catalog, tmp_path: Path) -> None:
        """Verify LDraw coordinates for a brick at (2, 3, 6)."""
        from rubric.pack.pack_1x1 import Placement

        placements = [Placement("brick_1x1x1", 2, 3, 6, 0, 4)]
        ldr_path = export_ldr(placements, catalog, tmp_path / "offset.ldr")
        content = ldr_path.read_text(encoding="utf-8")

        # X = 2*20+10 = 50, Y = -(6+3)*8 = -72, Z = 3*20+10 = 70
        # Accept both integer and float formatting
        assert ("1 4 50 -72 70 1 0 0 0 1 0 0 0 1 3005.dat" in content or
                "1 4 50.0 -72 70.0 1 0 0 0 1 0 0 0 1 3005.dat" in content)


# ── BOM tests ───────────────────────────────────────────────────────

class TestBom:
    def test_bom_cube(self, cube_mesh_data: MeshData, catalog: Catalog) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)
        bom = compute_bom(result.placements, catalog)
        assert bom.total_parts == result.n_total
        assert bom.total_parts > 0

    def test_bom_csv_export(self, cube_mesh_data: MeshData, catalog: Catalog, tmp_path: Path) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)
        bom = compute_bom(result.placements, catalog)
        csv_path = export_bom_csv(bom, tmp_path / "bom.csv")
        assert csv_path.exists()
        content = csv_path.read_text(encoding="utf-8")
        assert "Part ID" in content
        assert "TOTAL" in content

    def test_bom_summary(self, cube_mesh_data: MeshData, catalog: Catalog) -> None:
        vox = voxelize(cube_mesh_data, 8.0, 3.2, backend="floodfill")
        result = pack_1x1(vox.occupancy, catalog)
        bom = compute_bom(result.placements, catalog)
        summary = bom_summary(bom)
        assert "Total parts" in summary

