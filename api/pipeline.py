"""Pipeline wrapper for programmatic access to Rubric conversion."""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger("rubric.api")


def run_pipeline(
    mesh_path: str,
    catalog_path: str,
    output_dir: str,
    studs: int = 32,
    rotate_x: float = 0.0,
    rotate_y: float = 0.0,
    rotate_z: float = 0.0,
    max_studs: int = 200,
    max_plates: int = 600,
    max_voxels: int = 10_000_000,
    packer: str = "auto",
    enable_slopes: bool = True,
    enable_hollowing: bool = False,
    support_mode: str = "none",
    build_policy: str = "balanced",
    allow_repairs: bool = True,
    voxelizer: str = "auto",
    verbose: bool = False,
) -> dict:
    """
    Run the Rubric pipeline programmatically.

    Args:
        mesh_path: Path to input mesh file (.glb, .gltf, .obj)
        catalog_path: Path to catalog JSON file
        output_dir: Output directory for results
        studs: Target size in studs (longest dimension)
        rotate_x: Rotation around X axis in degrees
        rotate_y: Rotation around Y axis in degrees
        rotate_z: Rotation around Z axis in degrees
        max_studs: Maximum studs in any XY dimension
        max_plates: Maximum plates in Z dimension
        max_voxels: Maximum total voxels
        packer: Packing algorithm (auto, 1x1, general, multipass)
        enable_slopes: Enable slope placement
        enable_hollowing: Enable intelligent hollowing
        support_mode: Support mode (none, columns)
        build_policy: Buildability policy (relaxed, balanced, strict)
        allow_repairs: Enable automatic buildability repairs
        voxelizer: Voxelizer backend (auto, sdf, floodfill)
        verbose: Enable verbose logging

    Returns:
        Dictionary with pipeline results and metadata
    """
    import time
    import numpy as np

    from rubric.catalog.catalog import load_catalog
    from rubric.io.mesh_load import load_mesh, center_and_scale
    from rubric.grid.voxelizer import voxelize
    from rubric.grid.grid import OccupancyGrid
    from rubric.pack.pack_1x1 import pack_1x1
    from rubric.pack.pack_general import pack_general
    from rubric.color.quantize import Palette, resolve_palette_path
    from rubric.export.ldraw import export_ldr
    from rubric.export.bom import compute_bom, export_bom_csv, bom_summary

    # Setup logging
    if verbose:
        logging.basicConfig(level=logging.INFO)
    else:
        logging.basicConfig(level=logging.WARNING)

    t0 = time.perf_counter()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        # ── 1. Load catalog ─────────────────────────────────────────────
        logger.info(f"Loading catalog: {catalog_path}")
        catalog = load_catalog(catalog_path)
        logger.info(
            f"Catalog: {len(catalog.parts)} parts, quantum dx={catalog.quantum.dx_stud} "
            f"dy={catalog.quantum.dy_stud} dz={catalog.quantum.dz_plate}"
        )

        stud_pitch = catalog.stud_pitch_mm
        plate_height = catalog.plate_height_mm

        # ── 2. Load mesh ────────────────────────────────────────────────
        logger.info(f"Loading mesh: {mesh_path}")
        rotate_deg = (rotate_x, rotate_y, rotate_z)
        if any(rotate_deg):
            logger.info(
                f"Input rotation: X={rotate_x:.1f}°, Y={rotate_y:.1f}°, Z={rotate_z:.1f}°"
            )
        mesh = load_mesh(mesh_path, texture_dir=None, rotate_deg=rotate_deg)

        # ── 3. Scale to target size ─────────────────────────────────────
        target_studs = min(studs, max_studs)
        logger.info(f"Target size: {target_studs} studs (max dimension)")
        mesh, scale_info = center_and_scale(mesh, target_studs, stud_pitch, plate_height)

        grid_x, grid_y = scale_info["grid_dims_studs"]
        grid_z = min(scale_info["grid_dim_plates"], max_plates)

        total_voxels = grid_x * grid_y * grid_z
        logger.info(f"Grid dimensions: {grid_x} × {grid_y} × {grid_z} = {total_voxels:,} voxels")

        if total_voxels > max_voxels:
            raise ValueError(
                f"Grid would have {total_voxels:,} voxels, exceeding max {max_voxels:,}"
            )

        # ── 4. Voxelize ─────────────────────────────────────────────────
        logger.info(f"Voxelizing with backend: {voxelizer}")
        voxel_result = voxelize(
            mesh,
            grid_dims=(grid_x, grid_y, grid_z),
            backend=voxelizer,
            seal_iters=1,
        )

        # ── 5. Create occupancy grid ────────────────────────────────────
        logger.info("Creating occupancy grid")
        grid = OccupancyGrid.from_voxel_result(
            voxel_result,
            quantum=catalog.quantum,
        )

        # ── 6. Pack ─────────────────────────────────────────────────────
        logger.info(f"Packing with algorithm: {packer}")

        # Determine packer
        if packer == "auto":
            has_only_1x1 = all(
                p.footprint_studs == (1, 1) for p in catalog.parts.values()
            )
            packer = "1x1" if has_only_1x1 else "multipass"

        if packer == "1x1":
            pack_result = pack_1x1(grid, catalog)
        elif packer == "multipass":
            from rubric.pack.pack_multipass import pack_multipass, MultipassConfig

            config = MultipassConfig(
                enable_phase1_bricks=True,
                enable_phase2_color=True,
                enable_phase3_overhang=True,
                enable_phase4_slopes=enable_slopes,
                enable_phase5_consolidation=True,
                enable_phase6_buildability=True,
            )
            pack_result = pack_multipass(grid, catalog, config=config)
        else:
            pack_result = pack_general(
                grid,
                catalog,
                allow_hollowing=enable_hollowing,
            )

        logger.info(f"Packed {len(pack_result.placements)} parts")

        # ── 7. Color assignment ─────────────────────────────────────────
        logger.info("Assigning colors")

        # Load palette
        palette_path = resolve_palette_path(catalog_path)
        palette = Palette.load(palette_path)

        # Filter by supported colors if specified
        if catalog.supported_color_names:
            palette = palette.filter_by_names(catalog.supported_color_names)
            logger.info(f"Using {len(palette.colors)} colors from catalog")

        # Sample colors from mesh
        from rubric.color.sample import sample_colors_for_placements

        colors_rgb = sample_colors_for_placements(
            mesh, pack_result.placements, catalog, stud_pitch, plate_height
        )

        # Quantize to palette
        from rubric.color.quantize import quantize_colors

        colors_lego = quantize_colors(colors_rgb, palette)

        # ── 8. Export LDraw ─────────────────────────────────────────────
        logger.info("Exporting LDraw file")
        ldr_path = output_path / "model.ldr"
        export_ldr(
            pack_result.placements,
            colors_lego,
            catalog,
            str(ldr_path),
        )

        # ── 9. Export BOM ───────────────────────────────────────────────
        logger.info("Generating bill of materials")
        bom = compute_bom(pack_result.placements, colors_lego, catalog)
        bom_path = output_path / "bom.csv"
        export_bom_csv(bom, str(bom_path))

        summary = bom_summary(bom)
        logger.info(f"BOM: {summary['total_parts']} parts, {summary['unique_part_colors']} unique part-color combinations")

        # ── 10. Export metadata ─────────────────────────────────────────
        import json

        metadata = {
            "mesh_path": mesh_path,
            "catalog_path": catalog_path,
            "parameters": {
                "studs": studs,
                "rotate_x": rotate_x,
                "rotate_y": rotate_y,
                "rotate_z": rotate_z,
                "packer": packer,
                "voxelizer": voxelizer,
            },
            "grid": {
                "dimensions_studs": [grid_x, grid_y],
                "dimension_plates": grid_z,
                "total_voxels": total_voxels,
            },
            "results": {
                "part_count": len(pack_result.placements),
                "bom_summary": summary,
            },
            "processing_time_seconds": time.perf_counter() - t0,
        }

        metadata_path = output_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Pipeline complete in {time.perf_counter() - t0:.2f}s")

        return metadata

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

