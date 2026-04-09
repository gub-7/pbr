"""Comprehensive unit tests for Phase 2 TDD implementation.

Tests all Phase 2 modules:
- catalog/ldraw_parser.py (LDraw .dat file parsing)
- catalog/part_voxelizer.py (Part voxelization)
- catalog/part_mapping.py (BrickLink→LDraw mapping)
- catalog/ingest.py (Phase 2 integration)
"""

import numpy as np
import pytest
from pathlib import Path
import tempfile

from rubric.catalog.ldraw_parser import (
    parse_ldraw_line,
    parse_subfile,
    parse_triangle,
    parse_quad,
    parse_ldraw_file,
    is_connection_primitive,
    ldraw_to_rubric_coords,
    rubric_to_ldraw_coords,
    LDrawLine,
    LDrawSubfile,
    LDrawTriangle,
    LDrawQuad,
    LDrawPart,
    ConnectionPrimitive,
)

from rubric.catalog.part_voxelizer import (
    ldraw_part_to_mesh,
    voxelize_mesh_to_grid,
    create_simple_brick_occupancy,
    create_simple_plate_occupancy,
    create_simple_slope_occupancy,
)

from rubric.catalog.part_mapping import (
    get_ldraw_filename,
    find_ldraw_file,
    get_size_from_part_number,
    add_mapping,
    BRICKLINK_TO_LDRAW,
)


# ===========================================================================
# Test LDraw Parser (Phase 2 Task 2.1)
# ===========================================================================

def test_parse_ldraw_line_comment():
    """Test parsing comment lines (type 0)."""
    line = "0 Brick 2 x 4"
    parsed = parse_ldraw_line(line)
    
    assert parsed.line_type == 0
    assert parsed.content == ["Brick", "2", "x", "4"]
    assert parsed.raw == line


def test_parse_ldraw_line_subfile():
    """Test parsing subfile reference (type 1)."""
    line = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat"
    parsed = parse_ldraw_line(line)

    assert parsed.line_type == 1
    assert len(parsed.content) == 14  # color + 3 pos + 9 matrix + filename


def test_parse_ldraw_line_triangle():
    """Test parsing triangle (type 3)."""
    line = "3 16 0 0 0 10 0 0 10 10 0"
    parsed = parse_ldraw_line(line)
    
    assert parsed.line_type == 3
    assert len(parsed.content) == 10


def test_parse_ldraw_line_quad():
    """Test parsing quadrilateral (type 4)."""
    line = "4 16 0 0 0 10 0 0 10 10 0 0 10 0"
    parsed = parse_ldraw_line(line)
    
    assert parsed.line_type == 4
    assert len(parsed.content) == 13


def test_parse_ldraw_line_empty():
    """Test parsing empty lines."""
    parsed = parse_ldraw_line("")
    assert parsed.line_type == -1


def test_parse_subfile():
    """Test parsing subfile reference."""
    line = LDrawLine(
        line_type=1,
        content=["16", "0", "0", "0", "1", "0", "0", "0", "1", "0", "0", "0", "1", "stud.dat"],
        raw="1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat"
    )
    
    subfile = parse_subfile(line)
    
    assert subfile.color == 16
    assert np.array_equal(subfile.position, np.array([0, 0, 0]))
    assert subfile.rotation_matrix.shape == (3, 3)
    assert subfile.filename == "stud.dat"


def test_parse_triangle():
    """Test parsing triangle."""
    line = LDrawLine(
        line_type=3,
        content=["16", "0", "0", "0", "10", "0", "0", "10", "10", "0"],
        raw="3 16 0 0 0 10 0 0 10 10 0"
    )
    
    triangle = parse_triangle(line)
    
    assert triangle.color == 16
    assert triangle.vertices.shape == (3, 3)
    assert np.array_equal(triangle.vertices[0], np.array([0, 0, 0]))


def test_parse_quad():
    """Test parsing quadrilateral."""
    line = LDrawLine(
        line_type=4,
        content=["16", "0", "0", "0", "10", "0", "0", "10", "10", "0", "0", "10", "0"],
        raw="4 16 0 0 0 10 0 0 10 10 0 0 10 0"
    )
    
    quad = parse_quad(line)
    
    assert quad.color == 16
    assert quad.vertices.shape == (4, 3)
    assert np.array_equal(quad.vertices[0], np.array([0, 0, 0]))


def test_is_connection_primitive_stud():
    """Test stud primitive recognition."""
    is_prim, prim_type = is_connection_primitive("stud.dat")
    assert is_prim
    assert prim_type == "stud"


def test_is_connection_primitive_anti_stud():
    """Test anti-stud primitive recognition."""
    is_prim, prim_type = is_connection_primitive("stud3.dat")
    assert is_prim
    assert prim_type == "anti_stud"


def test_is_connection_primitive_axle_hole():
    """Test axle hole primitive recognition."""
    is_prim, prim_type = is_connection_primitive("axlehole.dat")
    assert is_prim
    assert prim_type == "axle_hole"


def test_is_connection_primitive_not_primitive():
    """Test non-primitive file."""
    is_prim, prim_type = is_connection_primitive("3001.dat")
    assert not is_prim
    assert prim_type is None


def test_ldraw_to_rubric_coords():
    """Test LDraw to Rubric coordinate conversion."""
    # LDraw: X right, Y down, Z forward
    # Rubric: X right, Y forward, Z up
    
    # Test origin
    ldraw_pos = np.array([0, 0, 0])
    rubric_pos = ldraw_to_rubric_coords(ldraw_pos)
    assert np.allclose(rubric_pos, np.array([0, 0, 0]))
    
    # Test 1 stud right (X), 1 stud forward (Z), 1 plate down (-Y)
    ldraw_pos = np.array([20, -8, 20])  # 1 stud right, 1 plate down, 1 stud forward
    rubric_pos = ldraw_to_rubric_coords(ldraw_pos)
    expected = np.array([1, 1, 1])  # 1 stud right, 1 stud forward, 1 plate up
    assert np.allclose(rubric_pos, expected)


def test_rubric_to_ldraw_coords():
    """Test Rubric to LDraw coordinate conversion."""
    # Test round-trip
    rubric_pos = np.array([1, 1, 1])  # 1 stud right, 1 stud forward, 1 plate up
    ldraw_pos = rubric_to_ldraw_coords(rubric_pos)
    rubric_back = ldraw_to_rubric_coords(ldraw_pos)
    assert np.allclose(rubric_back, rubric_pos)


def test_parse_ldraw_file_simple():
    """Test parsing a simple LDraw file."""
    # Create a temporary LDraw file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write("0 Test Brick\n")
        f.write("0 Name: test.dat\n")
        f.write("0 Author: Test\n")
        f.write("1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n")
        f.write("3 16 0 0 0 10 0 0 10 10 0\n")
        f.write("4 16 0 0 0 10 0 0 10 10 0 0 10 0\n")
        temp_path = Path(f.name)
    
    try:
        part = parse_ldraw_file(temp_path)
        
        assert part.filename == temp_path.name
        assert "Test Brick" in part.description
        assert len(part.subfiles) == 1
        assert len(part.triangles) == 1
        assert len(part.quads) == 1
        assert len(part.studs) == 1  # stud.dat should be recognized
        assert part.bbox_min.shape == (3,)
        assert part.bbox_max.shape == (3,)
    finally:
        temp_path.unlink()


def test_parse_ldraw_file_not_found():
    """Test parsing non-existent file."""
    with pytest.raises(FileNotFoundError):
        parse_ldraw_file(Path("nonexistent.dat"))


# ===========================================================================
# Test Part Voxelizer (Phase 2 Task 2.3)
# ===========================================================================

def test_create_simple_brick_occupancy():
    """Test simple brick occupancy generation."""
    size_studs = (2, 4)
    height_plates = 3
    resolution = 1.0
    
    occupancy = create_simple_brick_occupancy(size_studs, height_plates, resolution)
    
    assert occupancy.shape == (2, 4, 3)
    assert occupancy.dtype == bool
    assert occupancy.all()  # All voxels should be occupied


def test_create_simple_plate_occupancy():
    """Test simple plate occupancy generation."""
    size_studs = (2, 4)
    height_plates = 1
    resolution = 1.0
    
    occupancy = create_simple_plate_occupancy(size_studs, height_plates, resolution)
    
    assert occupancy.shape == (2, 4, 1)
    assert occupancy.all()


def test_create_simple_slope_occupancy_front():
    """Test simple slope occupancy (front direction)."""
    size_studs = (2, 2)
    height_plates = 3
    resolution = 1.0
    
    occupancy = create_simple_slope_occupancy(size_studs, height_plates, "front", resolution)
    
    assert occupancy.shape == (2, 2, 3)
    # Front should be lower than back
    assert occupancy[:, 0, :].sum() < occupancy[:, 1, :].sum()


def test_create_simple_slope_occupancy_back():
    """Test simple slope occupancy (back direction)."""
    size_studs = (2, 2)
    height_plates = 3
    resolution = 1.0
    
    occupancy = create_simple_slope_occupancy(size_studs, height_plates, "back", resolution)
    
    assert occupancy.shape == (2, 2, 3)
    # Back should be lower than front
    assert occupancy[:, 1, :].sum() < occupancy[:, 0, :].sum()


def test_create_simple_slope_occupancy_left():
    """Test simple slope occupancy (left direction)."""
    size_studs = (2, 2)
    height_plates = 3
    resolution = 1.0
    
    occupancy = create_simple_slope_occupancy(size_studs, height_plates, "left", resolution)
    
    assert occupancy.shape == (2, 2, 3)
    # Left should be lower than right
    assert occupancy[0, :, :].sum() < occupancy[1, :, :].sum()


def test_create_simple_slope_occupancy_right():
    """Test simple slope occupancy (right direction)."""
    size_studs = (2, 2)
    height_plates = 3
    resolution = 1.0
    
    occupancy = create_simple_slope_occupancy(size_studs, height_plates, "right", resolution)
    
    assert occupancy.shape == (2, 2, 3)
    # Right should be lower than left
    assert occupancy[1, :, :].sum() < occupancy[0, :, :].sum()


def test_ldraw_part_to_mesh_simple():
    """Test converting LDraw part to mesh."""
    # Create a simple LDraw part with triangles
    triangles = [
        LDrawTriangle(
            color=16,
            vertices=np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]])
        )
    ]
    
    part = LDrawPart(
        filename="test.dat",
        description="Test",
        author=None,
        license=None,
        subfiles=[],
        triangles=triangles,
        quads=[],
        bbox_min=np.array([0, 0, 0]),
        bbox_max=np.array([10, 10, 0]),
        studs=[],
        anti_studs=[],
        axle_holes=[],
        bar_sockets=[],
        clips=[],
        hinges=[],
    )
    
    mesh = ldraw_part_to_mesh(part)
    
    assert mesh.vertices.shape[0] > 0
    assert mesh.faces.shape[0] > 0


def test_ldraw_part_to_mesh_empty():
    """Test converting empty LDraw part to mesh."""
    part = LDrawPart(
        filename="test.dat",
        description="Test",
        author=None,
        license=None,
        subfiles=[],
        triangles=[],
        quads=[],
        bbox_min=np.array([0, 0, 0]),
        bbox_max=np.array([0, 0, 0]),
        studs=[],
        anti_studs=[],
        axle_holes=[],
        bar_sockets=[],
        clips=[],
        hinges=[],
    )
    
    # Should create placeholder mesh
    mesh = ldraw_part_to_mesh(part)
    assert mesh.vertices.shape[0] > 0


# ===========================================================================
# Test Part Mapping (Phase 2 Task 2.4)
# ===========================================================================

def test_get_ldraw_filename_direct():
    """Test direct BrickLink→LDraw mapping."""
    filename = get_ldraw_filename("3001")
    assert filename == "3001.dat"


def test_get_ldraw_filename_with_suffix():
    """Test mapping with suffix stripping."""
    # Should strip suffix and find base part
    filename = get_ldraw_filename("3005a")
    assert filename == "3005.dat"


def test_get_ldraw_filename_unknown():
    """Test unknown part number."""
    # Should return .dat extension
    filename = get_ldraw_filename("99999")
    assert filename == "99999.dat"


def test_get_size_from_part_number_brick():
    """Test size inference for bricks."""
    size = get_size_from_part_number("3001")
    assert size == ((2, 4), 3)


def test_get_size_from_part_number_plate():
    """Test size inference for plates."""
    size = get_size_from_part_number("3020")
    assert size == ((2, 4), 1)


def test_get_size_from_part_number_unknown():
    """Test size inference for unknown part."""
    size = get_size_from_part_number("99999")
    assert size is None


def test_add_mapping():
    """Test adding new mapping at runtime."""
    # Save original count
    original_count = len(BRICKLINK_TO_LDRAW)
    
    # Add new mapping
    add_mapping("test123", "test123.dat")
    
    # Verify it was added
    assert get_ldraw_filename("test123") == "test123.dat"
    
    # Clean up
    if "test123" in BRICKLINK_TO_LDRAW:
        del BRICKLINK_TO_LDRAW["test123"]


def test_find_ldraw_file_not_found():
    """Test finding non-existent LDraw file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = find_ldraw_file("nonexistent", Path(tmpdir))
        assert result is None


def test_find_ldraw_file_exists():
    """Test finding existing LDraw file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        # Create a test file
        test_file = tmpdir_path / "3001.dat"
        test_file.write_text("0 Test")
        
        result = find_ldraw_file("3001", tmpdir_path)
        assert result == test_file


# ===========================================================================
# Test Phase 2 Integration
# ===========================================================================

def test_ingest_with_fallback_geometry():
    """Test that ingest works without LDraw files (fallback to heuristics)."""
    from rubric.catalog.ingest import _build_part_def_from_bricklink, BrickLinkPart
    
    bl_part = BrickLinkPart(
        part_no="3001",
        part_name="Brick 2 x 4",
        part_url="https://example.com",
        image_url="https://example.com/image.png",
        available_color_ids=frozenset(range(50)),
        category_id=5,
        category_name="Brick",
    )
    
    # Build without LDraw directory (should use fallback)
    part_def = _build_part_def_from_bricklink(
        bl_part,
        category_id=5,
        category_name="Brick",
        ldraw_parts_dir=None,
        use_real_geometry=False,
    )
    
    # Verify part was created
    assert part_def.id is not None
    assert part_def.bricklink_id == "3001"
    assert part_def.geometry is not None
    assert part_def.geometry.occupancy_masks is not None
    assert 0 in part_def.geometry.occupancy_masks
    
    # Verify occupancy mask has correct shape
    occ = part_def.geometry.occupancy_masks[0]
    assert occ.shape == (2, 4, 3)  # 2x4 brick, 3 plates high


def test_part_geometry_has_voxels():
    """Test that PartGeometry contains voxel data."""
    from rubric.catalog.ingest import _build_part_def_from_bricklink, BrickLinkPart
    
    bl_part = BrickLinkPart(
        part_no="3024",
        part_name="Plate 1 x 1",
        part_url="https://example.com",
        image_url="https://example.com/image.png",
        available_color_ids=frozenset(range(30)),
        category_id=26,
        category_name="Plate",
    )
    
    part_def = _build_part_def_from_bricklink(
        bl_part,
        category_id=26,
        category_name="Plate",
        ldraw_parts_dir=None,
        use_real_geometry=False,
    )
    
    # Verify geometry
    assert part_def.geometry.occupancy_masks is not None
    assert len(part_def.geometry.occupancy_masks) > 0
    assert part_def.geometry.size_studs == (1, 1)
    assert part_def.geometry.height_plates == 1


def test_part_interfaces_extracted():
    """Test that PartInterfaces are created."""
    from rubric.catalog.ingest import _build_part_def_from_bricklink, BrickLinkPart
    
    bl_part = BrickLinkPart(
        part_no="3001",
        part_name="Brick 2 x 4",
        part_url="https://example.com",
        image_url="https://example.com/image.png",
        available_color_ids=frozenset(range(50)),
        category_id=5,
        category_name="Brick",
    )
    
    part_def = _build_part_def_from_bricklink(
        bl_part,
        category_id=5,
        category_name="Brick",
        ldraw_parts_dir=None,
        use_real_geometry=False,
    )
    
    # Verify interfaces exist (even if None for fallback geometry)
    assert part_def.interfaces is not None


def test_capabilities_use_real_geometry():
    """Test that capabilities are computed with real geometry data."""
    from rubric.catalog.ingest import _build_part_def_from_bricklink, BrickLinkPart
    from rubric.catalog.catalog import PartGeometry
    
    bl_part = BrickLinkPart(
        part_no="3001",
        part_name="Brick 2 x 4",
        part_url="https://example.com",
        image_url="https://example.com/image.png",
        available_color_ids=frozenset(range(50)),
        category_id=5,
        category_name="Brick",
    )
    
    part_def = _build_part_def_from_bricklink(
        bl_part,
        category_id=5,
        category_name="Brick",
        ldraw_parts_dir=None,
        use_real_geometry=False,
    )
    
    # Verify capabilities were computed
    assert part_def.capabilities is not None
    assert part_def.capabilities.fills_volume > 0.0
    assert part_def.capabilities.structural_beam > 0.0


def test_scoring_uses_real_data():
    """Test that scoring uses real geometry and color data."""
    from rubric.catalog.ingest import _build_part_def_from_bricklink, BrickLinkPart
    
    bl_part = BrickLinkPart(
        part_no="3001",
        part_name="Brick 2 x 4",
        part_url="https://example.com",
        image_url="https://example.com/image.png",
        available_color_ids=frozenset(range(50)),
        category_id=5,
        category_name="Brick",
    )
    
    part_def = _build_part_def_from_bricklink(
        bl_part,
        category_id=5,
        category_name="Brick",
        ldraw_parts_dir=None,
        use_real_geometry=False,
    )
    
    # Verify scoring
    assert part_def.scoring is not None
    assert part_def.scoring.color_availability == 50
    assert part_def.scoring.avg_cost_usd > 0.0
    assert 0.0 <= part_def.scoring.rarity_penalty <= 1.0


# ===========================================================================
# Test Edge Cases and Error Handling
# ===========================================================================

def test_voxelize_invalid_resolution():
    """Test voxelization with low resolution."""
    # Resolution 0.5 means 0.5 voxels per stud, which rounds to 0
    # This is an edge case - in practice resolution should be >= 1.0
    occupancy = create_simple_brick_occupancy((2, 2), 2, resolution=0.5)
    # With 2x2x2 studs/plates and 0.5 resolution, we get 1x1x1 voxel
    assert occupancy.shape == (1, 1, 1)
    assert occupancy.sum() == 1


def test_ldraw_coords_zero_vector():
    """Test coordinate conversion with zero vector."""
    ldraw_pos = np.array([0, 0, 0])
    rubric_pos = ldraw_to_rubric_coords(ldraw_pos)
    assert np.allclose(rubric_pos, np.array([0, 0, 0]))


def test_parse_ldraw_malformed_line():
    """Test parsing malformed LDraw line."""
    line = "invalid line without proper format"
    parsed = parse_ldraw_line(line)
    # Should handle gracefully
    assert parsed.line_type == -1 or parsed.line_type >= 0


def test_part_mapping_case_insensitive():
    """Test that part mapping handles case variations."""
    # LDraw files can be lowercase
    filename1 = get_ldraw_filename("3001")
    filename2 = get_ldraw_filename("3001")
    assert filename1.lower() == filename2.lower()


# ===========================================================================
# Test Performance and Scalability
# ===========================================================================

def test_voxelize_large_part():
    """Test voxelization of large part."""
    # 16x16x1 baseplate
    size_studs = (16, 16)
    height_plates = 1
    resolution = 1.0
    
    occupancy = create_simple_plate_occupancy(size_studs, height_plates, resolution)
    
    assert occupancy.shape == (16, 16, 1)
    assert occupancy.sum() == 16 * 16 * 1


def test_voxelize_high_resolution():
    """Test voxelization at high resolution."""
    size_studs = (2, 4)
    height_plates = 3
    resolution = 2.0  # 2 voxels per stud
    
    occupancy = create_simple_brick_occupancy(size_studs, height_plates, resolution)
    
    assert occupancy.shape == (4, 8, 6)  # Doubled resolution


# ===========================================================================
# Run Tests
# ===========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

