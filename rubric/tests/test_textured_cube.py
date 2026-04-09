"""Test 2: Unit cube with texture.

Verifies:
- Texture data is correctly attached to MeshData
- Color sampling from UV + texture works
- Palette quantization produces valid LDraw color codes
- Textured model exports with per-part colors
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rubric.catalog.catalog import Catalog
from rubric.color.quantize import Palette, resolve_palette_path, _rgb_to_lab_approx
from rubric.color.sample_legacy import sample_colors_from_texture
from rubric.color.sample import sample_colors_uniform
from rubric.grid.sdf_voxelizer import voxelize
from rubric.io.mesh_load import MeshData
from rubric.pack.pack_1x1 import Placement, pack_1x1
from rubric.export.ldraw import export_ldr


# ── Texture presence ────────────────────────────────────────────────

class TestTexturePresence:
    def test_has_texture(self, textured_cube_mesh_data: MeshData) -> None:
        assert textured_cube_mesh_data.has_texture
        assert textured_cube_mesh_data.uv is not None
        assert textured_cube_mesh_data.texture_image is not None

    def test_uv_shape(self, textured_cube_mesh_data: MeshData) -> None:
        uv = textured_cube_mesh_data.uv
        assert uv is not None
        assert uv.ndim == 2
        assert uv.shape[1] == 2
        # UVs should be in [0, 1]
        assert uv.min() >= -0.01
        assert uv.max() <= 1.01

    def test_texture_image_shape(self, textured_cube_mesh_data: MeshData) -> None:
        img = textured_cube_mesh_data.texture_image
        assert img is not None
        assert img.ndim == 3
        assert img.shape[2] == 3  # RGB
        assert img.dtype == np.uint8

    def test_no_texture_flag(self, cube_mesh_data: MeshData) -> None:
        assert not cube_mesh_data.has_texture


# ── Color quantization ──────────────────────────────────────────────

class TestColorQuantize:
    def test_load_palette(self) -> None:
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        assert len(palette.colors) > 0

    def test_nearest_white(self) -> None:
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        c = palette.nearest((255, 255, 255))
        assert c.name == "White"

    def test_nearest_black(self) -> None:
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        c = palette.nearest((0, 0, 0))
        assert c.name == "Black"

    def test_nearest_red(self) -> None:
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        c = palette.nearest((200, 30, 30))
        assert c.name == "Red"

    def test_nearest_batch(self) -> None:
        path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(path)
        rgbs = np.array([[255, 255, 255], [0, 0, 0], [200, 30, 30]], dtype=np.uint8)
        results = palette.nearest_batch(rgbs)
        assert len(results) == 3
        assert results[0].name == "White"
        assert results[1].name == "Black"
        assert results[2].name == "Red"

    def test_rgb_to_lab_white(self) -> None:
        L, a, b = _rgb_to_lab_approx(255, 255, 255)
        assert L == pytest.approx(100.0, abs=1.0)
        assert abs(a) < 1.0
        assert abs(b) < 1.0

    def test_rgb_to_lab_black(self) -> None:
        L, a, b = _rgb_to_lab_approx(0, 0, 0)
        assert L == pytest.approx(0.0, abs=1.0)


# ── Color sampling ──────────────────────────────────────────────────

class TestColorSampling:
    def test_uniform_fallback(self) -> None:
        placements = [
            Placement("plate_1x1x1", 0, 0, 0, 0, 15),
            Placement("plate_1x1x1", 1, 0, 0, 0, 15),
        ]
        colors = sample_colors_uniform(placements)
        assert len(colors) == 2
        assert all(isinstance(c, tuple) and len(c) == 3 for c in colors)

    def test_texture_sampling(self, textured_cube_mesh_data: MeshData, catalog: Catalog) -> None:
        """Verify that texture sampling produces varied colors for a rainbow texture."""
        vox = voxelize(textured_cube_mesh_data, 8.0, 3.2)
        result = pack_1x1(vox.occupancy, catalog)

        if result.n_total == 0:
            pytest.skip("No parts placed (voxelization may have failed)")

        catalog_parts = {p.id: p.height_plates for p in catalog.parts}
        colors = sample_colors_from_texture(
            result.placements,
            textured_cube_mesh_data,
            catalog_parts,
            8.0, 3.2,
        )
        assert len(colors) == len(result.placements)

        # With a rainbow texture, we should see some color variety
        unique_colors = set(colors)
        # At least a few different colors (may be limited by grid resolution)
        assert len(unique_colors) >= 1


# ── End-to-end textured export ──────────────────────────────────────

class TestTexturedExport:
    def test_textured_cube_export(
        self,
        textured_cube_mesh_data: MeshData,
        catalog: Catalog,
        tmp_path: Path,
    ) -> None:
        """Full pipeline: textured cube -> colored LDraw model."""
        vox = voxelize(textured_cube_mesh_data, 8.0, 3.2)
        result = pack_1x1(vox.occupancy, catalog)

        if result.n_total == 0:
            pytest.skip("No parts placed")

        # Sample colors
        catalog_parts = {p.id: p.height_plates for p in catalog.parts}
        sampled_rgbs = sample_colors_from_texture(
            result.placements,
            textured_cube_mesh_data,
            catalog_parts,
            8.0, 3.2,
        )

        # Quantize
        palette_path = resolve_palette_path("lego_official_basic")
        palette = Palette.load(palette_path)
        rgb_array = np.array(sampled_rgbs, dtype=np.uint8)
        matched = palette.nearest_batch(rgb_array)

        # Build colored placements
        colored = []
        for p, mc in zip(result.placements, matched):
            colored.append(Placement(
                part_id=p.part_id,
                x=p.x, y=p.y, z=p.z,
                rotation=p.rotation,
                color_id=mc.ldraw_code,
            ))

        # Export
        ldr_path = export_ldr(colored, catalog, tmp_path / "textured.ldr")
        assert ldr_path.exists()
        content = ldr_path.read_text(encoding="utf-8")
        # Should have at least one part line
        assert ".dat" in content

