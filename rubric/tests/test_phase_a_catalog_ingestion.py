"""Phase A: Catalog Ingestion Tests.

Tests for the BrickLink data ingestion pipeline:
- BrickLinkPart / CompiledCatalog dataclasses
- Size inference from part numbers and categories
- Part type inference from categories
- PartDef construction from BrickLink data
- CSV discovery, loading, and parsing
- Full ingestion pipeline (ingest_bricklink_data)
- Color mapping integration (BrickLink -> LDraw)
- Phase category definitions and coverage
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from rubric.catalog.ingest import (
    BrickLinkPart,
    CompiledCatalog,
    _BRICK_HEIGHT_CATEGORIES,
    _CATEGORY_TYPE_MAP,
    _KNOWN_SIZES,
    _PHASE1_CATEGORIES,
    _PHASE2_CATEGORIES,
    _PHASE3_CATEGORIES,
    _PLATE_HEIGHT_CATEGORIES,
    _TECHNIC_CATEGORIES,
    _build_part_def_from_bricklink,
    _discover_category_csv,
    _infer_part_type_from_category,
    _infer_size_from_part_number,
    _load_category_csv,
    compile_catalog_from_bricklink,
    ingest_bricklink_data,
)
from rubric.catalog.color_mapping import (
    bl_to_ldraw,
    translate_bl_set_to_ldraw,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_category_csv(
    data_dir: Path,
    category_id: int,
    category_name: str,
    parts: list[dict[str, str]],
) -> Path:
    """Write a BrickLink-style category CSV for testing.

    Parameters
    ----------
    data_dir : Path
        Directory to write the CSV into.
    category_id : int
        BrickLink category ID.
    category_name : str
        BrickLink category name.
    parts : list[dict[str, str]]
        List of row dicts with keys like ``part_no``, ``part_name``,
        ``available_color_ids``.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    csv_path = data_dir / f"category_{category_id}_{category_name}.csv"
    fieldnames = ["part_no", "part_name", "part_url", "image_url", "available_color_ids"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for part in parts:
            row = {fn: part.get(fn, "") for fn in fieldnames}
            writer.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# BrickLinkPart dataclass
# ---------------------------------------------------------------------------

class TestBrickLinkPart:
    """Tests for the BrickLinkPart dataclass."""

    def test_basic_construction(self):
        """BrickLinkPart can be constructed with required fields."""
        part = BrickLinkPart(part_no="3005", part_name="Brick 1 x 1")
        assert part.part_no == "3005"
        assert part.part_name == "Brick 1 x 1"
        assert part.available_color_ids == frozenset()
        assert part.category_id == 0

    def test_with_colors(self):
        """BrickLinkPart stores available colors as frozenset."""
        colors = frozenset({1, 5, 7, 11})
        part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            available_color_ids=colors,
        )
        assert part.available_color_ids == colors
        assert 5 in part.available_color_ids

    def test_with_category(self):
        """BrickLinkPart stores category information."""
        part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        assert part.category_id == 5
        assert part.category_name == "Brick"


# ---------------------------------------------------------------------------
# CompiledCatalog dataclass
# ---------------------------------------------------------------------------

class TestCompiledCatalog:
    """Tests for the CompiledCatalog dataclass."""

    def test_empty_catalog(self):
        """Empty CompiledCatalog has correct defaults."""
        cat = CompiledCatalog()
        assert cat.parts == {}
        assert cat.by_category == {}
        assert cat.by_capability == {}
        assert cat.by_size == {}
        assert cat.colors == {}
        assert cat.source_categories == []

    def test_catalog_with_parts(self):
        """CompiledCatalog can store parts by ID."""
        cat = CompiledCatalog()
        # Just verify the dict interface works
        cat.parts["test_brick"] = "placeholder"
        assert "test_brick" in cat.parts


# ---------------------------------------------------------------------------
# Size inference
# ---------------------------------------------------------------------------

class TestInferSizeFromPartNumber:
    """Tests for _infer_size_from_part_number."""

    def test_known_brick_1x1(self):
        """Part 3005 (Brick 1x1) returns correct size."""
        size, height = _infer_size_from_part_number("3005", 5)
        assert size == (1, 1)
        assert height == 3

    def test_known_brick_2x4(self):
        """Part 3001 (Brick 2x4) returns correct size."""
        size, height = _infer_size_from_part_number("3001", 5)
        assert size == (2, 4)
        assert height == 3

    def test_known_plate_1x1(self):
        """Part 3024 (Plate 1x1) returns correct size."""
        size, height = _infer_size_from_part_number("3024", 26)
        assert size == (1, 1)
        assert height == 1

    def test_known_plate_2x4(self):
        """Part 3020 (Plate 2x4) returns correct size."""
        size, height = _infer_size_from_part_number("3020", 26)
        assert size == (2, 4)
        assert height == 1

    def test_known_tile_1x2(self):
        """Part 3069 (Tile 1x2) returns correct size."""
        size, height = _infer_size_from_part_number("3069", 37)
        assert size == (1, 2)
        assert height == 1

    def test_known_slope_45_2x2(self):
        """Part 3039 (Slope 45 2x2) returns correct size."""
        size, height = _infer_size_from_part_number("3039", 31)
        assert size == (2, 2)
        assert height == 3

    def test_variant_suffix_stripped(self):
        """Part variants like '3069b' resolve to base part '3069'."""
        size, height = _infer_size_from_part_number("3069b", 37)
        assert size == (1, 2)
        assert height == 1

    def test_old_suffix_stripped(self):
        """Part variants like '3023old' resolve to base part."""
        size, height = _infer_size_from_part_number("3023old", 26)
        assert size == (1, 2)
        assert height == 1

    def test_fallback_plate_category(self):
        """Unknown part in plate category defaults to (1,1) height 1."""
        size, height = _infer_size_from_part_number("99999", 26)
        assert size == (1, 1)
        assert height == 1

    def test_fallback_brick_category(self):
        """Unknown part in brick category defaults to (1,1) height 3."""
        size, height = _infer_size_from_part_number("99999", 5)
        assert size == (1, 1)
        assert height == 3

    def test_fallback_technic_category(self):
        """Unknown part in technic category defaults to (1,1) height 1."""
        size, height = _infer_size_from_part_number("99999", 135)
        assert size == (1, 1)
        assert height == 1

    def test_fallback_cone_category(self):
        """Unknown part in cone category defaults to (1,1) height 3."""
        size, height = _infer_size_from_part_number("99999", 21)
        assert size == (1, 1)
        assert height == 3

    def test_fallback_cylinder_category(self):
        """Unknown part in cylinder category defaults to (1,1) height 3."""
        size, height = _infer_size_from_part_number("99999", 11)
        assert size == (1, 1)
        assert height == 3

    def test_fallback_support_category(self):
        """Unknown part in support category defaults to (1,1) height 6."""
        size, height = _infer_size_from_part_number("99999", 105)
        assert size == (1, 1)
        assert height == 6

    def test_fallback_turntable_category(self):
        """Unknown part in turntable category defaults to (2,2) height 1."""
        size, height = _infer_size_from_part_number("99999", 40)
        assert size == (2, 2)
        assert height == 1

    def test_fallback_unknown_category(self):
        """Unknown part in unknown category defaults to (1,1) height 1."""
        size, height = _infer_size_from_part_number("99999", 9999)
        assert size == (1, 1)
        assert height == 1


# ---------------------------------------------------------------------------
# Part type inference
# ---------------------------------------------------------------------------

class TestInferPartTypeFromCategory:
    """Tests for _infer_part_type_from_category."""

    def test_brick_category(self):
        assert _infer_part_type_from_category(5) == "brick"

    def test_brick_modified_category(self):
        assert _infer_part_type_from_category(7) == "brick_modified"

    def test_plate_category(self):
        assert _infer_part_type_from_category(26) == "plate"

    def test_tile_category(self):
        assert _infer_part_type_from_category(37) == "tile"

    def test_slope_category(self):
        assert _infer_part_type_from_category(31) == "slope"

    def test_slope_curved_category(self):
        assert _infer_part_type_from_category(438) == "slope_curved"

    def test_slope_inverted_category(self):
        assert _infer_part_type_from_category(32) == "slope_inverted"

    def test_wedge_category(self):
        assert _infer_part_type_from_category(42) == "wedge"

    def test_arch_category(self):
        assert _infer_part_type_from_category(6) == "arch"

    def test_hinge_category(self):
        assert _infer_part_type_from_category(22) == "hinge"

    def test_bracket_category(self):
        assert _infer_part_type_from_category(4) == "bracket"

    def test_technic_brick_category(self):
        assert _infer_part_type_from_category(135) == "technic_brick"

    def test_technic_pin_category(self):
        assert _infer_part_type_from_category(139) == "technic_pin"

    def test_unknown_category_returns_other(self):
        assert _infer_part_type_from_category(9999) == "other"


# ---------------------------------------------------------------------------
# CSV discovery
# ---------------------------------------------------------------------------

class TestDiscoverCategoryCSV:
    """Tests for _discover_category_csv."""

    def test_exact_match(self, tmp_path: Path):
        """Finds CSV with exact category_ID_Name.csv pattern."""
        csv_path = tmp_path / "category_5_Brick.csv"
        csv_path.write_text("header\n", encoding="utf-8")

        result = _discover_category_csv(tmp_path, 5, "Brick")
        assert result == csv_path

    def test_glob_fallback(self, tmp_path: Path):
        """Falls back to glob pattern category_ID_*.csv."""
        csv_path = tmp_path / "category_5_Brick_Extra.csv"
        csv_path.write_text("header\n", encoding="utf-8")

        result = _discover_category_csv(tmp_path, 5, "Brick")
        assert result == csv_path

    def test_not_found(self, tmp_path: Path):
        """Returns None when no matching CSV exists."""
        result = _discover_category_csv(tmp_path, 5, "Brick")
        assert result is None


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

class TestLoadCategoryCSV:
    """Tests for _load_category_csv."""

    def test_load_basic_csv(self, tmp_path: Path):
        """Loads parts from a well-formed CSV."""
        csv_path = _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "3005", "part_name": "Brick 1 x 1"},
                {"part_no": "3004", "part_name": "Brick 1 x 2"},
            ],
        )
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert len(parts) == 2
        assert parts[0].part_no == "3005"
        assert parts[0].part_name == "Brick 1 x 1"
        assert parts[0].category_id == 5
        assert parts[0].category_name == "Brick"

    def test_load_csv_with_colors(self, tmp_path: Path):
        """Parses comma-separated available_color_ids."""
        csv_path = _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {
                    "part_no": "3005",
                    "part_name": "Brick 1 x 1",
                    "available_color_ids": "1,5,7,11",
                },
            ],
        )
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert len(parts) == 1
        assert parts[0].available_color_ids == frozenset({1, 5, 7, 11})

    def test_load_csv_skips_empty_part_no(self, tmp_path: Path):
        """Rows with empty part_no are skipped."""
        csv_path = _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "", "part_name": "Ghost Part"},
                {"part_no": "3005", "part_name": "Brick 1 x 1"},
            ],
        )
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert len(parts) == 1
        assert parts[0].part_no == "3005"

    def test_load_csv_handles_invalid_colors(self, tmp_path: Path):
        """Invalid color values result in empty frozenset."""
        csv_path = _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {
                    "part_no": "3005",
                    "part_name": "Brick 1 x 1",
                    "available_color_ids": "not,a,number",
                },
            ],
        )
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert len(parts) == 1
        assert parts[0].available_color_ids == frozenset()

    def test_load_csv_alternate_headers(self, tmp_path: Path):
        """Supports alternate header names (Number, Name)."""
        csv_path = tmp_path / "category_5_Brick.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Number", "Name", "Colors"])
            writer.writeheader()
            writer.writerow({"Number": "3005", "Name": "Brick 1 x 1", "Colors": "1,5"})
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert len(parts) == 1
        assert parts[0].part_no == "3005"
        assert parts[0].part_name == "Brick 1 x 1"

    def test_load_nonexistent_csv(self, tmp_path: Path):
        """Loading a nonexistent CSV returns empty list (no crash)."""
        csv_path = tmp_path / "nonexistent.csv"
        parts = _load_category_csv(csv_path, 5, "Brick")
        assert parts == []


# ---------------------------------------------------------------------------
# PartDef construction
# ---------------------------------------------------------------------------

class TestBuildPartDefFromBrickLink:
    """Tests for _build_part_def_from_bricklink."""

    def test_basic_brick(self):
        """Builds a PartDef for a standard 1x1 brick."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            available_color_ids=frozenset({1, 5, 11}),
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.id == "3005_brick"
        assert part_def.type == "brick"
        assert part_def.size_studs == (1, 1)
        assert part_def.height_plates == 3
        assert part_def.bricklink_id == "3005"
        assert part_def.name == "Brick 1 x 1"
        assert part_def.category_id == 5

    def test_plate_part(self):
        """Builds a PartDef for a standard 1x2 plate."""
        bl_part = BrickLinkPart(
            part_no="3023",
            part_name="Plate 1 x 2",
            available_color_ids=frozenset({1, 11}),
            category_id=26,
            category_name="Plate",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 26, "Plate", use_real_geometry=False,
        )
        assert part_def.id == "3023_plate"
        assert part_def.type == "plate"
        assert part_def.size_studs == (1, 2)
        assert part_def.height_plates == 1

    def test_slope_part(self):
        """Builds a PartDef for a slope with slope_angle and slope_direction."""
        bl_part = BrickLinkPart(
            part_no="3039",
            part_name="Slope 45 2 x 2",
            available_color_ids=frozenset({1}),
            category_id=31,
            category_name="Slope",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 31, "Slope", use_real_geometry=False,
        )
        assert part_def.type == "slope"
        assert part_def.slope_angle == 45.0
        assert part_def.slope_direction == "front"

    def test_slope_inverted_part(self):
        """Builds a PartDef for an inverted slope with correct direction."""
        bl_part = BrickLinkPart(
            part_no="3660",
            part_name="Slope, Inverted 45 2 x 2",
            available_color_ids=frozenset({1}),
            category_id=32,
            category_name="Slope, Inverted",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 32, "Slope, Inverted", use_real_geometry=False,
        )
        assert part_def.type == "slope_inverted"
        assert part_def.slope_angle == 45.0
        assert part_def.slope_direction == "back"

    def test_technic_part_has_technic_family(self):
        """Technic parts have system_family='technic'."""
        bl_part = BrickLinkPart(
            part_no="3700",
            part_name="Technic, Brick 1 x 2 with Hole",
            available_color_ids=frozenset({1}),
            category_id=135,
            category_name="Technic, Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 135, "Technic, Brick", use_real_geometry=False,
        )
        assert part_def.system_family == "technic"

    def test_standard_part_has_standard_family(self):
        """Standard parts have system_family='standard'."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.system_family == "standard"

    def test_geometry_is_populated(self):
        """PartDef has non-None geometry with occupancy masks."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.geometry is not None
        assert part_def.geometry.occupancy_masks is not None
        assert 0 in part_def.geometry.occupancy_masks

    def test_interfaces_are_populated(self):
        """PartDef has non-None interfaces with stud positions."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.interfaces is not None
        assert part_def.interfaces.stud_positions is not None
        assert len(part_def.interfaces.stud_positions) > 0

    def test_capabilities_are_populated(self):
        """PartDef has non-None capabilities."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.capabilities is not None
        assert part_def.capabilities.fills_volume > 0.0

    def test_scoring_is_populated(self):
        """PartDef has non-None scoring with reasonable values."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            available_color_ids=frozenset({1, 5, 7, 11}),
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.scoring is not None
        assert part_def.scoring.avg_cost_usd > 0.0
        assert part_def.scoring.clutch_confidence > 0.0

    def test_available_colors_are_ldraw_codes(self):
        """available_colors contains LDraw codes, not BrickLink IDs."""
        # BL color 1 = White = LDraw 15
        # BL color 11 = Black = LDraw 0
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            available_color_ids=frozenset({1, 11}),
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.available_colors is not None
        # LDraw 15 (White) should be present (from BL 1)
        assert 15 in part_def.available_colors
        # LDraw 0 (Black) should be present (from BL 11)
        assert 0 in part_def.available_colors

    def test_square_part_has_single_rotation(self):
        """Square parts (1x1) have rotation (0,) only."""
        bl_part = BrickLinkPart(
            part_no="3005",
            part_name="Brick 1 x 1",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.rotations == (0,)

    def test_rectangular_part_has_four_rotations(self):
        """Rectangular parts (e.g. 1x2) have rotations (0, 90, 180, 270)."""
        bl_part = BrickLinkPart(
            part_no="3004",
            part_name="Brick 1 x 2",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        assert part_def.rotations == (0, 90, 180, 270)

    def test_occupancy_mask_shape_matches_size(self):
        """Occupancy mask at rotation 0 has shape matching part size."""
        bl_part = BrickLinkPart(
            part_no="3001",
            part_name="Brick 2 x 4",
            category_id=5,
            category_name="Brick",
        )
        part_def = _build_part_def_from_bricklink(
            bl_part, 5, "Brick", use_real_geometry=False,
        )
        mask_0 = part_def.geometry.occupancy_masks[0]
        assert mask_0.shape[0] == 2  # width
        assert mask_0.shape[1] == 4  # depth
        assert mask_0.shape[2] == 3  # height (brick = 3 plates)


# ---------------------------------------------------------------------------
# Color mapping integration
# ---------------------------------------------------------------------------

class TestColorMappingIntegration:
    """Tests for BrickLink -> LDraw color translation at ingestion time."""

    def test_bl_to_ldraw_white(self):
        """BrickLink White (1) maps to LDraw White (15)."""
        assert bl_to_ldraw(1) == 15

    def test_bl_to_ldraw_black(self):
        """BrickLink Black (11) maps to LDraw Black (0)."""
        assert bl_to_ldraw(11) == 0

    def test_bl_to_ldraw_red(self):
        """BrickLink Red (5) maps to LDraw Red (4)."""
        assert bl_to_ldraw(5) == 4

    def test_bl_to_ldraw_unknown(self):
        """Unknown BrickLink color returns None."""
        assert bl_to_ldraw(99999) is None

    def test_translate_set(self):
        """translate_bl_set_to_ldraw converts a set of BL IDs to LDraw codes."""
        bl_ids = frozenset({1, 5, 11})  # White, Red, Black
        ldraw_codes = translate_bl_set_to_ldraw(bl_ids)
        assert 15 in ldraw_codes  # White
        assert 4 in ldraw_codes   # Red
        assert 0 in ldraw_codes   # Black

    def test_translate_set_drops_unknown(self):
        """Unknown BrickLink IDs are silently dropped."""
        bl_ids = frozenset({1, 99999})
        ldraw_codes = translate_bl_set_to_ldraw(bl_ids)
        assert 15 in ldraw_codes
        assert len(ldraw_codes) == 1

    def test_translate_empty_set(self):
        """Empty input returns empty frozenset."""
        result = translate_bl_set_to_ldraw(frozenset())
        assert result == frozenset()


# ---------------------------------------------------------------------------
# Full ingestion pipeline
# ---------------------------------------------------------------------------

class TestIngestBrickLinkData:
    """Tests for ingest_bricklink_data end-to-end."""

    def test_ingest_single_category(self, tmp_path: Path):
        """Ingests a single brick category CSV into a CompiledCatalog."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "3005", "part_name": "Brick 1 x 1", "available_color_ids": "1,11"},
                {"part_no": "3004", "part_name": "Brick 1 x 2", "available_color_ids": "1,5"},
            ],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert len(catalog.parts) == 2
        assert 5 in catalog.source_categories

    def test_ingest_multiple_categories(self, tmp_path: Path):
        """Ingests multiple category CSVs."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        _write_category_csv(
            tmp_path, 26, "Plate",
            [{"part_no": "3024", "part_name": "Plate 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert len(catalog.parts) == 2
        assert 5 in catalog.by_category
        assert 26 in catalog.by_category

    def test_ingest_populates_by_category(self, tmp_path: Path):
        """by_category index maps category IDs to part lists."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "3005", "part_name": "Brick 1 x 1"},
                {"part_no": "3004", "part_name": "Brick 1 x 2"},
            ],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert 5 in catalog.by_category
        assert len(catalog.by_category[5]) == 2

    def test_ingest_missing_csv_skips_category(self, tmp_path: Path):
        """Categories without CSV files are silently skipped."""
        # Only provide brick CSV; plate category will be missing
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        # Should have parts from brick category only
        assert len(catalog.parts) >= 1
        # No crash, no error

    def test_ingest_empty_data_dir(self, tmp_path: Path):
        """Ingesting from empty directory produces empty catalog."""
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert len(catalog.parts) == 0

    def test_ingest_phase2_categories(self, tmp_path: Path):
        """Phase 2 includes vehicle/shell categories."""
        _write_category_csv(
            tmp_path, 479, "Cockpit",
            [{"part_no": "30620", "part_name": "Cockpit 6 x 4"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase2"])
        assert len(catalog.parts) == 1
        assert 479 in catalog.source_categories

    def test_ingest_phase3_via_allow_mechanics(self, tmp_path: Path):
        """allow_mechanics=True includes Phase 3 categories."""
        _write_category_csv(
            tmp_path, 136, "Technic, Gear",
            [{"part_no": "3648", "part_name": "Technic, Gear 24 Tooth"}],
        )
        catalog = ingest_bricklink_data(
            tmp_path, phases=["phase1"], allow_mechanics=True,
        )
        assert 136 in catalog.source_categories

    def test_ingest_default_phases(self, tmp_path: Path):
        """Default phases is ['phase1'] when None."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=None)
        assert 5 in catalog.source_categories
        # Phase 2 categories should NOT be included
        assert 479 not in catalog.source_categories

    def test_ingest_source_categories_sorted(self, tmp_path: Path):
        """source_categories is sorted ascending."""
        _write_category_csv(
            tmp_path, 26, "Plate",
            [{"part_no": "3024", "part_name": "Plate 1 x 1"}],
        )
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert catalog.source_categories == sorted(catalog.source_categories)

    def test_part_ids_are_unique(self, tmp_path: Path):
        """All ingested part IDs are unique."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "3005", "part_name": "Brick 1 x 1"},
                {"part_no": "3004", "part_name": "Brick 1 x 2"},
                {"part_no": "3001", "part_name": "Brick 2 x 4"},
            ],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        ids = list(catalog.parts.keys())
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# compile_catalog_from_bricklink convenience wrapper
# ---------------------------------------------------------------------------

class TestCompileCatalogFromBrickLink:
    """Tests for compile_catalog_from_bricklink."""

    def test_wrapper_delegates_to_ingest(self, tmp_path: Path):
        """compile_catalog_from_bricklink produces same result as ingest."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        catalog = compile_catalog_from_bricklink(tmp_path, phases=["phase1"])
        assert isinstance(catalog, CompiledCatalog)
        assert len(catalog.parts) == 1


# ---------------------------------------------------------------------------
# Phase category definitions
# ---------------------------------------------------------------------------

class TestPhaseCategoryDefinitions:
    """Tests for _PHASE1/2/3_CATEGORIES coverage and consistency."""

    def test_phase1_has_core_structural_categories(self):
        """Phase 1 includes Brick, Plate, Tile, Slope."""
        assert 5 in _PHASE1_CATEGORIES   # Brick
        assert 26 in _PHASE1_CATEGORIES  # Plate
        assert 37 in _PHASE1_CATEGORIES  # Tile
        assert 31 in _PHASE1_CATEGORIES  # Slope

    def test_phase1_has_technic_categories(self):
        """Phase 1 includes Technic Brick, Pin, Axle, Liftarm."""
        assert 135 in _PHASE1_CATEGORIES  # Technic, Brick
        assert 139 in _PHASE1_CATEGORIES  # Technic, Pin
        assert 134 in _PHASE1_CATEGORIES  # Technic, Axle
        assert 137 in _PHASE1_CATEGORIES  # Technic, Liftarm

    def test_phase2_has_vehicle_categories(self):
        """Phase 2 includes vehicle/shell categories."""
        assert 479 in _PHASE2_CATEGORIES  # Cockpit
        assert 115 in _PHASE2_CATEGORIES  # Windscreen
        assert 114 in _PHASE2_CATEGORIES  # Wing
        assert 131 in _PHASE2_CATEGORIES  # Vehicle, Base

    def test_phase3_has_mechanical_categories(self):
        """Phase 3 includes mechanical categories."""
        assert 136 in _PHASE3_CATEGORIES  # Technic, Gear
        assert 138 in _PHASE3_CATEGORIES  # Technic, Link / Chain
        assert 159 in _PHASE3_CATEGORIES  # Pneumatic

    def test_all_phase_categories_in_type_map(self):
        """Every phase category has a corresponding type in _CATEGORY_TYPE_MAP."""
        all_phase_cats = set(_PHASE1_CATEGORIES) | set(_PHASE2_CATEGORIES) | set(_PHASE3_CATEGORIES)
        for cat_id in all_phase_cats:
            assert cat_id in _CATEGORY_TYPE_MAP, (
                f"Category {cat_id} in phase definitions but not in _CATEGORY_TYPE_MAP"
            )

    def test_no_phase_overlap(self):
        """Phase 1, 2, 3 category sets do not overlap."""
        p1 = set(_PHASE1_CATEGORIES)
        p2 = set(_PHASE2_CATEGORIES)
        p3 = set(_PHASE3_CATEGORIES)
        assert p1.isdisjoint(p2), f"Phase 1 & 2 overlap: {p1 & p2}"
        assert p1.isdisjoint(p3), f"Phase 1 & 3 overlap: {p1 & p3}"
        assert p2.isdisjoint(p3), f"Phase 2 & 3 overlap: {p2 & p3}"


# ---------------------------------------------------------------------------
# _KNOWN_SIZES coverage
# ---------------------------------------------------------------------------

class TestKnownSizes:
    """Tests for _KNOWN_SIZES dictionary."""

    def test_known_sizes_not_empty(self):
        """_KNOWN_SIZES has a substantial number of entries."""
        assert len(_KNOWN_SIZES) > 200

    def test_all_sizes_are_positive(self):
        """Every entry has positive stud dimensions and height."""
        for part_no, (studs, height) in _KNOWN_SIZES.items():
            assert studs[0] > 0, f"Part {part_no}: width must be positive"
            assert studs[1] > 0, f"Part {part_no}: depth must be positive"
            assert height > 0, f"Part {part_no}: height must be positive"

    def test_standard_brick_sizes(self):
        """Spot-check standard brick sizes."""
        assert _KNOWN_SIZES["3005"] == ((1, 1), 3)   # 1x1 brick
        assert _KNOWN_SIZES["3004"] == ((1, 2), 3)   # 1x2 brick
        assert _KNOWN_SIZES["3003"] == ((2, 2), 3)   # 2x2 brick
        assert _KNOWN_SIZES["3001"] == ((2, 4), 3)   # 2x4 brick

    def test_standard_plate_sizes(self):
        """Spot-check standard plate sizes."""
        assert _KNOWN_SIZES["3024"] == ((1, 1), 1)   # 1x1 plate
        assert _KNOWN_SIZES["3023"] == ((1, 2), 1)   # 1x2 plate
        assert _KNOWN_SIZES["3022"] == ((2, 2), 1)   # 2x2 plate
        assert _KNOWN_SIZES["3020"] == ((2, 4), 1)   # 2x4 plate

    def test_standard_tile_sizes(self):
        """Spot-check standard tile sizes."""
        assert _KNOWN_SIZES["3070"] == ((1, 1), 1)   # 1x1 tile
        assert _KNOWN_SIZES["3069"] == ((1, 2), 1)   # 1x2 tile
        assert _KNOWN_SIZES["3068"] == ((2, 2), 1)   # 2x2 tile

    def test_standard_slope_sizes(self):
        """Spot-check standard slope sizes."""
        assert _KNOWN_SIZES["3040"] == ((1, 2), 3)   # Slope 45 1x2
        assert _KNOWN_SIZES["3039"] == ((2, 2), 3)   # Slope 45 2x2
        assert _KNOWN_SIZES["3037"] == ((2, 4), 3)   # Slope 45 2x4


# ---------------------------------------------------------------------------
# Category constant sets
# ---------------------------------------------------------------------------

class TestCategoryConstants:
    """Tests for category constant frozensets."""

    def test_plate_height_categories(self):
        """Plate-height categories include plate, tile, etc."""
        assert 26 in _PLATE_HEIGHT_CATEGORIES  # Plate
        assert 37 in _PLATE_HEIGHT_CATEGORIES  # Tile
        assert 116 in _PLATE_HEIGHT_CATEGORIES  # Dish

    def test_brick_height_categories(self):
        """Brick-height categories include brick, slope, etc."""
        assert 5 in _BRICK_HEIGHT_CATEGORIES   # Brick
        assert 31 in _BRICK_HEIGHT_CATEGORIES  # Slope
        assert 42 in _BRICK_HEIGHT_CATEGORIES  # Wedge

    def test_technic_categories(self):
        """Technic categories include technic brick, pin, axle, etc."""
        assert 135 in _TECHNIC_CATEGORIES  # Technic, Brick
        assert 139 in _TECHNIC_CATEGORIES  # Technic, Pin
        assert 134 in _TECHNIC_CATEGORIES  # Technic, Axle
        assert 137 in _TECHNIC_CATEGORIES  # Technic, Liftarm

    def test_no_overlap_plate_brick(self):
        """Plate and brick height categories don't overlap."""
        assert _PLATE_HEIGHT_CATEGORIES.isdisjoint(_BRICK_HEIGHT_CATEGORIES)


# ---------------------------------------------------------------------------
# Integration: end-to-end with real-ish data
# ---------------------------------------------------------------------------

class TestIngestionIntegration:
    """Integration tests combining multiple ingestion components."""

    def test_full_pipeline_produces_valid_part_defs(self, tmp_path: Path):
        """Full pipeline produces PartDefs with all required fields."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [
                {"part_no": "3005", "part_name": "Brick 1 x 1", "available_color_ids": "1,5,7,11"},
                {"part_no": "3001", "part_name": "Brick 2 x 4", "available_color_ids": "1,11"},
            ],
        )
        _write_category_csv(
            tmp_path, 26, "Plate",
            [
                {"part_no": "3024", "part_name": "Plate 1 x 1", "available_color_ids": "1"},
            ],
        )

        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        assert len(catalog.parts) == 3

        for part_id, part_def in catalog.parts.items():
            # Every part should have basic fields
            assert part_def.id, f"Part {part_id} has empty id"
            assert part_def.type, f"Part {part_id} has empty type"
            assert part_def.size_studs[0] > 0, f"Part {part_id} has zero width"
            assert part_def.size_studs[1] > 0, f"Part {part_id} has zero depth"
            assert part_def.height_plates > 0, f"Part {part_id} has zero height"
            assert part_def.geometry is not None, f"Part {part_id} has no geometry"
            assert part_def.interfaces is not None, f"Part {part_id} has no interfaces"
            assert part_def.capabilities is not None, f"Part {part_id} has no capabilities"
            assert part_def.scoring is not None, f"Part {part_id} has no scoring"

    def test_brick_has_structural_capability(self, tmp_path: Path):
        """Bricks should have high structural_beam capability."""
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        part = list(catalog.parts.values())[0]
        assert part.capabilities.structural_beam > 0.5

    def test_tile_has_surface_smoother_capability(self, tmp_path: Path):
        """Tiles should have high surface_smoother capability."""
        _write_category_csv(
            tmp_path, 37, "Tile",
            [{"part_no": "3070", "part_name": "Tile 1 x 1"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        part = list(catalog.parts.values())[0]
        assert part.capabilities.surface_smoother > 0.5

    def test_bracket_has_snot_anchor_capability(self, tmp_path: Path):
        """Brackets should have snot_anchor capability."""
        _write_category_csv(
            tmp_path, 4, "Bracket",
            [{"part_no": "99781", "part_name": "Bracket 1 x 2 - 1 x 2"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        part = list(catalog.parts.values())[0]
        assert part.capabilities.snot_anchor is True

    def test_hinge_has_rotational_joint_capability(self, tmp_path: Path):
        """Hinges should have rotational_joint capability."""
        _write_category_csv(
            tmp_path, 22, "Hinge",
            [{"part_no": "3937", "part_name": "Hinge Brick 1 x 2 Base"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        part = list(catalog.parts.values())[0]
        assert part.capabilities.rotational_joint is True

    def test_colors_converted_at_ingestion_time(self, tmp_path: Path):
        """BrickLink color IDs are converted to LDraw codes during ingestion."""
        # BL 1=White(LDraw 15), BL 5=Red(LDraw 4), BL 11=Black(LDraw 0)
        _write_category_csv(
            tmp_path, 5, "Brick",
            [{"part_no": "3005", "part_name": "Brick 1 x 1", "available_color_ids": "1,5,11"}],
        )
        catalog = ingest_bricklink_data(tmp_path, phases=["phase1"])
        part = list(catalog.parts.values())[0]
        assert part.available_colors is not None
        assert 15 in part.available_colors  # White (LDraw)
        assert 4 in part.available_colors   # Red (LDraw)
        assert 0 in part.available_colors   # Black (LDraw)

