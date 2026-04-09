"""Phase B: Color Expansion Tests.

Tests for the expanded LEGO color palette, corrected BL->LDraw mappings,
and CLI color weight flag wiring.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from rubric.catalog.color_mapping import (
    _BL_TO_LDRAW,
    bl_to_ldraw,
    ldraw_to_bl,
    translate_bl_set_to_ldraw,
)
from rubric.color.quantize import (
    Palette,
    _perceptual_color_score,
    _lab_to_lch,
    _rgb_to_lab_approx,
    resolve_palette_path,
)


# ---------------------------------------------------------------------------
# Expanded palette loading
# ---------------------------------------------------------------------------

class TestExpandedPaletteLoading:
    """Tests for the expanded palette JSON file."""

    def test_expanded_palette_loads(self):
        """Expanded palette loads without errors."""
        path = resolve_palette_path("lego_official_expanded")
        palette = Palette.load(path)
        assert len(palette.colors) >= 90

    def test_expanded_palette_has_97_colors(self):
        """Expanded palette has exactly 97 colors."""
        path = resolve_palette_path("lego_official_expanded")
        palette = Palette.load(path)
        assert len(palette.colors) == 97

    def test_no_duplicate_ldraw_codes(self):
        """All LDraw codes in expanded palette are unique."""
        path = resolve_palette_path("lego_official_expanded")
        palette = Palette.load(path)
        codes = [c.ldraw_code for c in palette.colors]
        dupes = {k: v for k, v in Counter(codes).items() if v > 1}
        assert not dupes, f"Duplicate LDraw codes: {dupes}"

    def test_no_duplicate_names(self):
        """All color names in expanded palette are unique."""
        path = resolve_palette_path("lego_official_expanded")
        palette = Palette.load(path)
        names = [c.name for c in palette.colors]
        dupes = {k: v for k, v in Counter(names).items() if v > 1}
        assert not dupes, f"Duplicate names: {dupes}"

    def test_basic_palette_still_loads(self):
        """Basic palette still loads correctly."""
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        assert len(palette.colors) == 44

    def test_expanded_palette_contains_all_basic_colors(self):
        """Expanded palette is a superset of basic palette (by LDraw code)."""
        basic = Palette.load(resolve_palette_path("lego_official_basic"))
        expanded = Palette.load(resolve_palette_path("lego_official_expanded"))
        basic_codes = {c.ldraw_code for c in basic.colors}
        expanded_codes = {c.ldraw_code for c in expanded.colors}
        missing = basic_codes - expanded_codes
        assert not missing, f"Basic palette LDraw codes missing from expanded: {missing}"


# ---------------------------------------------------------------------------
# Expanded palette color categories
# ---------------------------------------------------------------------------

class TestExpandedPaletteCategories:
    """Tests for color category coverage in expanded palette."""

    @pytest.fixture
    def palette(self):
        return Palette.load(resolve_palette_path("lego_official_expanded"))

    def test_has_solid_colors(self, palette):
        """Palette has at least 60 solid colors."""
        # Solid colors have IDs < 1000
        solid = [c for c in palette.colors if c.id < 1000]
        assert len(solid) >= 60

    def test_has_transparent_colors(self, palette):
        """Palette has transparent colors."""
        trans_names = [c.name for c in palette.colors if "Trans-" in c.name]
        assert len(trans_names) >= 10

    def test_has_metallic_colors(self, palette):
        """Palette has metallic/pearl colors."""
        metal_names = [c.name for c in palette.colors
                      if any(kw in c.name for kw in ("Pearl", "Metallic", "Flat Silver", "Flat Dark Gold", "Copper", "Chrome"))]
        assert len(metal_names) >= 8

    def test_has_azure_colors(self, palette):
        """Palette has Dark Azure and Medium Azure."""
        names = {c.name for c in palette.colors}
        assert "Dark Azure" in names
        assert "Medium Azure" in names

    def test_has_lavender_colors(self, palette):
        """Palette has Lavender and Medium Lavender."""
        names = {c.name for c in palette.colors}
        assert "Lavender" in names
        assert "Medium Lavender" in names

    def test_has_coral(self, palette):
        """Palette has Coral."""
        names = {c.name for c in palette.colors}
        assert "Coral" in names

    def test_has_olive_green(self, palette):
        """Palette has Olive Green."""
        names = {c.name for c in palette.colors}
        assert "Olive Green" in names

    def test_has_dark_brown(self, palette):
        """Palette has Dark Brown."""
        names = {c.name for c in palette.colors}
        assert "Dark Brown" in names

    def test_has_sand_purple(self, palette):
        """Palette has Sand Purple."""
        names = {c.name for c in palette.colors}
        assert "Sand Purple" in names


# ---------------------------------------------------------------------------
# Corrected BL -> LDraw mappings
# ---------------------------------------------------------------------------

class TestCorrectedBLMappings:
    """Tests for the corrected BrickLink -> LDraw color mappings."""

    def test_mapping_count(self):
        """Mapping has 163 entries."""
        assert len(_BL_TO_LDRAW) == 163

    def test_white(self):
        assert bl_to_ldraw(1) == 15

    def test_black(self):
        assert bl_to_ldraw(11) == 0

    def test_red(self):
        assert bl_to_ldraw(5) == 4

    def test_light_blue_fixed(self):
        """BL 62 (Light Blue) correctly maps to LDraw 9."""
        assert bl_to_ldraw(62) == 9

    def test_violet_fixed(self):
        """BL 43 (Violet) correctly maps to LDraw 110."""
        assert bl_to_ldraw(43) == 110

    def test_medium_violet_fixed(self):
        """BL 73 (Medium Violet) correctly maps to LDraw 112."""
        assert bl_to_ldraw(73) == 112

    def test_sand_red_fixed(self):
        """BL 58 (Sand Red) correctly maps to LDraw 335."""
        assert bl_to_ldraw(58) == 335

    def test_very_light_bluish_gray_fixed(self):
        """BL 99 (Very Light Bluish Gray) correctly maps to LDraw 151."""
        assert bl_to_ldraw(99) == 151

    def test_aqua_fixed(self):
        """BL 41 (Aqua) correctly maps to LDraw 118."""
        assert bl_to_ldraw(41) == 118

    def test_flat_silver_fixed(self):
        """BL 95 (Flat Silver) correctly maps to LDraw 179."""
        assert bl_to_ldraw(95) == 179

    def test_copper_fixed(self):
        """BL 84 (Copper) correctly maps to LDraw 134."""
        assert bl_to_ldraw(84) == 134

    def test_medium_azure_fixed(self):
        """BL 156 (Medium Azure) correctly maps to LDraw 322."""
        assert bl_to_ldraw(156) == 322

    def test_bright_light_blue_fixed(self):
        """BL 105 (Bright Light Blue) correctly maps to LDraw 212."""
        assert bl_to_ldraw(105) == 212

    def test_trans_orange_fixed(self):
        """BL 98 (Trans-Orange) correctly maps to LDraw 182."""
        assert bl_to_ldraw(98) == 182

    def test_coral_new(self):
        """BL 220 (Coral) maps to LDraw 353."""
        assert bl_to_ldraw(220) == 353

    def test_dark_brown_new(self):
        """BL 120 (Dark Brown) maps to LDraw 308."""
        assert bl_to_ldraw(120) == 308

    def test_pearl_gold_new(self):
        """BL 115 (Pearl Gold) maps to LDraw 297."""
        assert bl_to_ldraw(115) == 297

    def test_trans_black_new(self):
        """BL 251 (Trans-Black) maps to LDraw 39."""
        assert bl_to_ldraw(251) == 39

    def test_dark_nougat_new(self):
        """BL 225 (Dark Nougat) maps to LDraw 1067."""
        assert bl_to_ldraw(225) == 1067

    def test_medium_brown_new(self):
        """BL 240 (Medium Brown) maps to LDraw 370."""
        assert bl_to_ldraw(240) == 370


# ---------------------------------------------------------------------------
# Palette reachability: all palette LDraw codes can be reached via BL mapping
# ---------------------------------------------------------------------------

class TestPaletteReachability:
    """Tests that all expanded palette LDraw codes are reachable via BL->LDraw."""

    def test_all_palette_colors_reachable(self):
        """Every LDraw code in the expanded palette can be produced by _BL_TO_LDRAW."""
        path = resolve_palette_path("lego_official_expanded")
        palette = Palette.load(path)
        palette_ldraw = {c.ldraw_code for c in palette.colors}
        mapping_ldraw = set(_BL_TO_LDRAW.values())
        unreachable = palette_ldraw - mapping_ldraw
        assert not unreachable, (
            f"Palette LDraw codes not reachable via BL->LDraw mapping: "
            f"{unreachable}"
        )


# ---------------------------------------------------------------------------
# Color weight parameters
# ---------------------------------------------------------------------------

class TestColorWeightParameters:
    """Tests for color weight parameter wiring."""

    @pytest.fixture
    def palette(self):
        return Palette.load(resolve_palette_path("lego_official_expanded"))

    def test_perceptual_score_accepts_weights(self):
        """_perceptual_color_score accepts hue_weight, lightness_weight, chroma_weight."""
        # Pure red in LCh
        L, C, h = 53.2, 80.0, 40.0
        # Compare with default weights
        score_default = _perceptual_color_score(L, C, h, 50.0, 70.0, 45.0)
        # Compare with doubled hue weight
        score_hue2x = _perceptual_color_score(
            L, C, h, 50.0, 70.0, 45.0, hue_weight=2.0,
        )
        # Hue penalty should increase with higher weight
        assert score_hue2x > score_default

    def test_lightness_weight_affects_neutral_scoring(self):
        """Lightness weight affects neutral (gray) color scoring."""
        # Gray color (low chroma)
        L, C, h = 50.0, 3.0, 0.0
        score_default = _perceptual_color_score(L, C, h, 70.0, 2.0, 0.0)
        score_light2x = _perceptual_color_score(
            L, C, h, 70.0, 2.0, 0.0, lightness_weight=2.0,
        )
        # Lightness penalty should increase with higher weight
        assert score_light2x > score_default

    def test_chroma_weight_affects_chromatic_scoring(self):
        """Chroma weight affects chromatic color scoring."""
        # Vivid blue
        L, C, h = 50.0, 80.0, 260.0
        score_default = _perceptual_color_score(L, C, h, 50.0, 40.0, 260.0)
        score_chroma2x = _perceptual_color_score(
            L, C, h, 50.0, 40.0, 260.0, chroma_weight=2.0,
        )
        # Chroma penalty should increase with higher weight
        assert score_chroma2x > score_default

    def test_nearest_batch_accepts_weights(self, palette):
        """nearest_batch accepts weight parameters."""
        rgbs = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        # Should not raise
        result = palette.nearest_batch(
            rgbs,
            hue_weight=2.0,
            lightness_weight=0.5,
            chroma_weight=1.0,
        )
        assert len(result) == 2

    def test_default_weights_match_no_weights(self, palette):
        """Default weight values (1.0) produce same results as no weights."""
        rgbs = np.array(
            [[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]],
            dtype=np.uint8,
        )
        result_default = palette.nearest_batch(rgbs)
        result_explicit = palette.nearest_batch(
            rgbs, hue_weight=1.0, lightness_weight=1.0, chroma_weight=1.0,
        )
        for a, b in zip(result_default, result_explicit):
            assert a.ldraw_code == b.ldraw_code

    def test_high_hue_weight_preserves_hue(self, palette):
        """High hue weight should prioritize hue matching over other factors."""
        # Pure red
        rgbs = np.array([[200, 30, 30]], dtype=np.uint8)
        result_high_hue = palette.nearest_batch(rgbs, hue_weight=5.0)
        # Should match a red-family color
        matched = result_high_hue[0]
        assert "Red" in matched.name or matched.rgb[0] > matched.rgb[1]

    def test_high_lightness_weight_preserves_brightness(self, palette):
        """High lightness weight should prioritize brightness matching."""
        # Very dark color
        rgbs = np.array([[30, 30, 30]], dtype=np.uint8)
        result_high_light = palette.nearest_batch(rgbs, lightness_weight=5.0)
        matched = result_high_light[0]
        # Should match a dark color
        assert sum(matched.rgb) < 200  # Dark color


# ---------------------------------------------------------------------------
# Color matching accuracy with expanded palette
# ---------------------------------------------------------------------------

class TestExpandedPaletteMatching:
    """Tests for color matching quality with the expanded palette."""

    @pytest.fixture
    def palette(self):
        return Palette.load(resolve_palette_path("lego_official_expanded"))

    def test_pure_red_matches_red(self, palette):
        """Pure red matches Red or similar."""
        rgbs = np.array([[255, 0, 0]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert result[0].name in ("Red", "Dark Red", "Coral")

    def test_pure_blue_matches_blue(self, palette):
        """Pure blue matches Blue or similar."""
        rgbs = np.array([[0, 0, 255]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert "Blue" in result[0].name or "Violet" in result[0].name or "Purple" in result[0].name

    def test_pure_green_matches_green(self, palette):
        """Pure green matches Green or similar."""
        rgbs = np.array([[0, 255, 0]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert "Green" in result[0].name or "Lime" in result[0].name

    def test_white_matches_white(self, palette):
        """White matches White."""
        rgbs = np.array([[255, 255, 255]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert result[0].name == "White"

    def test_black_matches_black(self, palette):
        """Black matches Black."""
        rgbs = np.array([[0, 0, 0]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert result[0].name == "Black"

    def test_medium_gray_matches_gray(self, palette):
        """Medium gray matches a gray color."""
        rgbs = np.array([[128, 128, 128]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert "Gray" in result[0].name or "Silver" in result[0].name

    def test_orange_matches_orange(self, palette):
        """Orange matches Orange or similar."""
        rgbs = np.array([[255, 165, 0]], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert "Orange" in result[0].name or "Yellow" in result[0].name

    def test_batch_returns_correct_count(self, palette):
        """Batch matching returns one result per input."""
        rgbs = np.array([
            [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255],
        ], dtype=np.uint8)
        result = palette.nearest_batch(rgbs)
        assert len(result) == 6

    def test_empty_batch_returns_empty(self, palette):
        """Empty input returns empty list."""
        rgbs = np.array([], dtype=np.uint8).reshape(0, 3)
        result = palette.nearest_batch(rgbs)
        assert result == []


# ---------------------------------------------------------------------------
# translate_bl_set_to_ldraw with corrected mappings
# ---------------------------------------------------------------------------

class TestTranslateWithCorrectedMappings:
    """Tests for set translation with corrected BL->LDraw mappings."""

    def test_translate_common_solid_colors(self):
        """Common solid colors translate correctly."""
        bl_ids = frozenset({1, 5, 7, 11, 62, 43, 73})
        ldraw_codes = translate_bl_set_to_ldraw(bl_ids)
        assert 15 in ldraw_codes   # White
        assert 4 in ldraw_codes    # Red
        assert 1 in ldraw_codes    # Blue
        assert 0 in ldraw_codes    # Black
        assert 9 in ldraw_codes    # Light Blue (fixed)
        assert 110 in ldraw_codes  # Violet (fixed)
        assert 112 in ldraw_codes  # Medium Violet (fixed)

    def test_translate_new_colors(self):
        """Newly added color mappings translate correctly."""
        bl_ids = frozenset({220, 225, 240, 251})
        ldraw_codes = translate_bl_set_to_ldraw(bl_ids)
        assert 353 in ldraw_codes   # Coral
        assert 1067 in ldraw_codes  # Dark Nougat
        assert 370 in ldraw_codes   # Medium Brown
        assert 39 in ldraw_codes    # Trans-Black

    def test_translate_transparent_colors(self):
        """Transparent colors translate correctly."""
        bl_ids = frozenset({12, 17, 14, 19, 98, 251})
        ldraw_codes = translate_bl_set_to_ldraw(bl_ids)
        assert 47 in ldraw_codes   # Trans-Clear
        assert 36 in ldraw_codes   # Trans-Red
        assert 33 in ldraw_codes   # Trans-Dark Blue
        assert 46 in ldraw_codes   # Trans-Yellow
        assert 182 in ldraw_codes  # Trans-Orange (fixed)
        assert 39 in ldraw_codes   # Trans-Black (new)

    def test_reverse_lookup_works(self):
        """ldraw_to_bl returns correct BL ID for key colors."""
        assert ldraw_to_bl(15) == 1    # White
        assert ldraw_to_bl(0) == 11    # Black
        assert ldraw_to_bl(4) == 5     # Red
        assert ldraw_to_bl(9) == 62    # Light Blue
        assert ldraw_to_bl(353) == 220  # Coral

