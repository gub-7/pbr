#!/usr/bin/env python3
"""Convert a GLB file into a clean single-mesh GLB suitable for rubric.

Combines all geometries, bakes per-material textures into a single atlas,
and exports a unified mesh with correct UV mapping.

Usage:
    python convert_glb.py input.glb [-o output.glb] [--output-dir DIR]
                                    [--max-texture-size N] [-q]
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


# ---------------------------------------------------------------------------
# GLB binary helpers
# ---------------------------------------------------------------------------

def _parse_glb_chunks(raw: bytes) -> tuple[dict, bytes | None]:
    """Parse a GLB file into its JSON chunk and optional BIN chunk."""
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError("Not a valid GLB file")

    offset = 12
    json_data: dict = {}
    bin_data: bytes | None = None

    while offset < length:
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_bytes = raw[offset : offset + chunk_length]
        offset += chunk_length

        if chunk_type == 0x4E4F534A:  # JSON
            json_data = json.loads(chunk_bytes)
        elif chunk_type == 0x004E4942:  # BIN
            bin_data = bytes(chunk_bytes)

    return json_data, bin_data


# ---------------------------------------------------------------------------
# Texture extraction
# ---------------------------------------------------------------------------

def extract_textures_from_glb(raw: bytes) -> dict[int, Image.Image]:
    """Extract all textures from raw GLB bytes, keyed by image index."""
    gltf, bin_data = _parse_glb_chunks(raw)
    textures: dict[int, Image.Image] = {}

    images = gltf.get("images", [])
    buffer_views = gltf.get("bufferViews", [])

    for idx, image_def in enumerate(images):
        bv_index = image_def.get("bufferView")
        if bv_index is None or bin_data is None:
            continue
        bv = buffer_views[bv_index]
        start = bv.get("byteOffset", 0)
        end = start + bv["byteLength"]
        try:
            img = Image.open(io.BytesIO(bin_data[start:end])).convert("RGBA")
            textures[idx] = img
        except Exception:
            continue

    return textures


def get_material_textures(
    scene: trimesh.Scene,
    textures: dict[int, Image.Image],
) -> dict[str, Image.Image | None]:
    """Map each material name to its base-color texture image (or *None*)."""
    mapping: dict[str, Image.Image | None] = {}

    gltf, _ = _parse_glb_chunks(
        scene.export(file_type="glb")  # type: ignore[arg-type]
    )
    gltf_materials = gltf.get("materials", [])
    gltf_textures = gltf.get("textures", [])

    for mat_def in gltf_materials:
        name = mat_def.get("name", "")
        tex_image: Image.Image | None = None

        # Standard PBR
        pbr = mat_def.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture")
        if bct is not None:
            tex_idx = bct.get("index", -1)
            if 0 <= tex_idx < len(gltf_textures):
                img_idx = gltf_textures[tex_idx].get("source", -1)
                tex_image = textures.get(img_idx)

        # KHR_materials_pbrSpecularGlossiness fallback
        if tex_image is None:
            extensions = mat_def.get("extensions", {})
            spec_gloss = extensions.get(
                "KHR_materials_pbrSpecularGlossiness", {}
            )
            diff_tex = spec_gloss.get("diffuseTexture")
            if diff_tex is not None:
                tex_idx = diff_tex.get("index", -1)
                if 0 <= tex_idx < len(gltf_textures):
                    img_idx = gltf_textures[tex_idx].get("source", -1)
                    tex_image = textures.get(img_idx)

        mapping[name] = tex_image

    return mapping


# ---------------------------------------------------------------------------
# Atlas creation
# ---------------------------------------------------------------------------

def create_texture_atlas(
    geometries: list[trimesh.Trimesh],
    material_textures: dict[str, Image.Image | None],
    max_texture_size: int = 2048,
) -> tuple[np.ndarray, Image.Image]:
    """Build a texture atlas and return (merged_uvs, atlas_image).

    Each geometry's UVs are remapped into its own tile within the atlas.
    If a material has no texture, a solid-colour tile is generated from the
    material's vertex colours (or white as a last resort).
    """
    n = len(geometries)
    if n == 0:
        blank = Image.new("RGBA", (64, 64), (255, 255, 255, 255))
        return np.empty((0, 2), dtype=np.float64), blank

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    tile_size = min(max_texture_size // max(cols, rows), max_texture_size)
    tile_size = max(tile_size, 64)

    atlas_w = cols * tile_size
    atlas_h = rows * tile_size
    atlas = Image.new("RGBA", (atlas_w, atlas_h), (255, 255, 255, 255))

    all_uvs: list[np.ndarray] = []

    for i, geom in enumerate(geometries):
        col = i % cols
        row = i // cols

        # Resolve texture for this geometry's material
        mat_name = ""
        if hasattr(geom, "visual") and hasattr(geom.visual, "material"):
            mat = geom.visual.material
            mat_name = getattr(mat, "name", "") or ""

        tex_image = material_textures.get(mat_name)

        if tex_image is not None:
            tile = tex_image.resize(
                (tile_size, tile_size), Image.Resampling.LANCZOS
            )
        else:
            # Solid-colour fallback from vertex colours or material diffuse
            colour = (200, 200, 200, 255)
            if hasattr(geom, "visual"):
                vis = geom.visual
                if hasattr(vis, "vertex_colors") and vis.vertex_colors is not None:
                    vc = np.array(vis.vertex_colors)
                    if vc.ndim == 2 and vc.shape[0] > 0:
                        mean = vc[:, :4].mean(axis=0).astype(int)
                        colour = tuple(mean.tolist())
                if hasattr(vis, "material"):
                    diff = getattr(vis.material, "diffuse", None)
                    if diff is not None:
                        diff = np.array(diff).flatten()[:4].astype(int)
                        colour = tuple(diff.tolist())
            tile = Image.new("RGBA", (tile_size, tile_size), colour)

        atlas.paste(tile, (col * tile_size, row * tile_size))

        # Remap UVs into the atlas tile
        if (
            hasattr(geom, "visual")
            and hasattr(geom.visual, "uv")
            and geom.visual.uv is not None
            and len(geom.visual.uv) > 0
        ):
            uv = np.array(geom.visual.uv, dtype=np.float64)
        else:
            uv = np.full((len(geom.vertices), 2), 0.5)

        # Clamp to [0, 1]
        uv = np.clip(uv, 0.0, 1.0)

        # Map into atlas tile
        uv[:, 0] = (col + uv[:, 0]) / cols
        uv[:, 1] = (row + (1.0 - uv[:, 1])) / rows  # flip V
        # Flip back for trimesh convention
        uv[:, 1] = 1.0 - uv[:, 1]

        all_uvs.append(uv)

    merged_uvs = np.vstack(all_uvs) if all_uvs else np.empty((0, 2))
    return merged_uvs, atlas


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def convert_glb(
    input_path: str | Path,
    output_path: str | Path,
    *,
    max_texture_size: int = 2048,
    verbose: bool = True,
) -> bool:
    """Convert a GLB to a single-mesh, single-atlas GLB for rubric.

    Returns *True* on success, *False* on failure.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    if not input_path.exists():
        print(f"Error: {input_path} not found", file=sys.stderr)
        return False

    # Step 1 — Read raw GLB bytes and extract embedded textures
    log(f"Step 1/8: Reading {input_path} …")
    raw = input_path.read_bytes()
    textures = extract_textures_from_glb(raw)
    log(f"  Found {len(textures)} embedded texture(s)")

    # Step 2 — Load scene via trimesh
    log("Step 2/8: Loading scene …")
    try:
        scene = trimesh.load(str(input_path), file_type="glb", force="scene")
    except Exception as exc:
        print(f"Error loading scene: {exc}", file=sys.stderr)
        return False

    if not isinstance(scene, trimesh.Scene):
        print("Error: could not load as trimesh.Scene", file=sys.stderr)
        return False

    # Step 3 — Collect individual geometries
    log("Step 3/8: Collecting geometries …")
    geometries: list[trimesh.Trimesh] = []
    for name, geom in scene.geometry.items():
        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
            # Apply the scene-graph transform so geometry is in world space
            try:
                transform = scene.graph.get(name)[0]  # type: ignore[index]
                geom = geom.apply_transform(transform)
            except (KeyError, TypeError, IndexError):
                pass
            geometries.append(geom)

    if not geometries:
        print("Error: no valid geometries found in scene", file=sys.stderr)
        return False
    log(f"  Found {len(geometries)} geometry/geometries")

    # Step 4 — Map materials to textures
    log("Step 4/8: Mapping material textures …")
    material_textures = get_material_textures(scene, textures)
    log(f"  Mapped {len(material_textures)} material(s)")

    # Step 5 — Build texture atlas
    log("Step 5/8: Creating texture atlas …")
    merged_uvs, atlas = create_texture_atlas(
        geometries, material_textures, max_texture_size=max_texture_size,
    )
    log(f"  Atlas size: {atlas.size[0]}×{atlas.size[1]}")

    # Step 6 — Merge all geometries into one mesh
    log("Step 6/8: Merging geometries …")
    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    vertex_offset = 0
    for geom in geometries:
        all_vertices.append(np.array(geom.vertices))
        all_faces.append(np.array(geom.faces) + vertex_offset)
        vertex_offset += len(geom.vertices)

    merged_vertices = np.vstack(all_vertices)
    merged_faces = np.vstack(all_faces)

    merged_mesh = trimesh.Trimesh(
        vertices=merged_vertices,
        faces=merged_faces,
        process=False,
    )

    # Step 7 — Apply atlas texture and UVs
    log("Step 7/8: Applying atlas texture …")
    if len(merged_uvs) == len(merged_vertices):
        material = trimesh.visual.texture.SimpleMaterial(image=atlas)
        merged_mesh.visual = trimesh.visual.TextureVisuals(
            uv=merged_uvs, material=material,
        )
    else:
        log("  Warning: UV count mismatch — exporting with vertex colours")
        merged_mesh.visual = trimesh.visual.ColorVisuals(
            mesh=merged_mesh,
            vertex_colors=np.full(
                (len(merged_vertices), 4), 200, dtype=np.uint8,
            ),
        )

    # Step 8 — Export
    log(f"Step 8/8: Exporting to {output_path} …")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_mesh.export(str(output_path), file_type="glb")

    # Verification
    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        log(f"  ✓ Wrote {output_path} ({size_mb:.1f} MB)")
        log(f"    Vertices : {len(merged_vertices):,}")
        log(f"    Faces    : {len(merged_faces):,}")
        return True

    print("Error: output file was not created", file=sys.stderr)
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a GLB file into a clean single-mesh GLB for rubric.",
    )
    parser.add_argument("input", help="Input GLB file path")
    parser.add_argument(
        "-o", "--output",
        help="Output GLB file path (default: <input>_converted.glb)",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for the output file (overrides -o directory)",
    )
    parser.add_argument(
        "--max-texture-size",
        type=int,
        default=2048,
        help="Maximum atlas tile dimension in pixels (default: 2048)",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()
    input_path = Path(args.input)

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(
            f"{input_path.stem}_converted{input_path.suffix}"
        )

    if args.output_dir:
        output_path = Path(args.output_dir) / output_path.name

    ok = convert_glb(
        input_path,
        output_path,
        max_texture_size=args.max_texture_size,
        verbose=not args.quiet,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

