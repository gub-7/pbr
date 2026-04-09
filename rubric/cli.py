"""Rubric CLI: convert a 3D mesh into a buildable LEGO model.

Usage examples:
    rubric --mesh model.glb --catalog catalogs/basic_1x1.json
    rubric --mesh model.obj --catalog catalogs/basic_1x1.json --studs 48 -v
    rubric --mesh model.glb --catalog catalogs/basic_1x1.json --studs 64 -o my_model/
    rubric --mesh model.obj --catalog catalogs/basic_1x1.json --rotate-y 90 --studs 32
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

logger = logging.getLogger("rubric")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rubric",
        description="Convert a 3D mesh into a buildable LEGO model.",
        epilog="For more information, see the documentation at https://github.com/yourproject/rubric",
    )

    # ═══════════════════════════════════════════════════════════════
    # Required Arguments
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--mesh",
        required=True,
        type=str,
        help="Path to input mesh file (.glb, .gltf, .obj)",
    )
    p.add_argument(
        "--catalog",
        required=False,
        type=str,
        default="catalogs/default_comprehensive.json",
        help="Path to part catalog JSON file, or 'auto' to generate from BrickLink data (default: catalogs/default_comprehensive.json)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Output Options
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default="output",
        help="Output directory (default: output/)",
    )


    # ═══════════════════════════════════════════════════════════════
    # Build Mode
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--mode",
        type=str,
        default="sculpture",
        choices=["sculpture", "vehicle", "architecture", "mechanical", "display"],
        help="Build mode: sculpture (default), vehicle, architecture, mechanical, display",
    )

    # ═══════════════════════════════════════════════════════════════
    # New Pipeline Options (TDD §20.2)
    # ═══════════════════════════════════════════════════════════════
    pipeline_group = p.add_argument_group("New Pipeline Options")

    pipeline_group.add_argument(
        "--legacy-packer",
        action="store_true",
        default=False,
        help="Use legacy multipass packer instead of new optimization pipeline",
    )

    pipeline_group.add_argument(
        "--allow-technic",
        action="store_true",
        default=False,
        dest="allow_technic",
        help="Allow Technic parts (beams, connectors, pins, axles) in the build",
    )
    pipeline_group.add_argument(
        "--no-technic",
        action="store_false",
        dest="allow_technic",
        help="Disallow Technic parts (default)",
    )

    pipeline_group.add_argument(
        "--allow-snot",
        action="store_true",
        default=True,
        dest="allow_snot",
        help="Allow SNOT (Studs Not On Top) parts like brackets (default: True)",
    )
    pipeline_group.add_argument(
        "--no-snot",
        action="store_false",
        dest="allow_snot",
        help="Disallow SNOT parts",
    )

    pipeline_group.add_argument(
        "--allow-side-studs",
        action="store_true",
        default=True,
        dest="allow_side_studs",
        help="Allow parts with side studs (default: True)",
    )
    pipeline_group.add_argument(
        "--no-side-studs",
        action="store_false",
        dest="allow_side_studs",
        help="Disallow side-stud parts",
    )

    pipeline_group.add_argument(
        "--allow-modified",
        action="store_true",
        default=True,
        dest="allow_modified",
        help="Allow modified bricks/plates (default: True)",
    )
    pipeline_group.add_argument(
        "--no-modified",
        action="store_false",
        dest="allow_modified",
        help="Disallow modified parts",
    )

    pipeline_group.add_argument(
        "--allow-macro-shells",
        action="store_true",
        default=True,
        dest="allow_macro_shells",
        help="Allow large shell parts (panels, hulls, cockpits) (default: True)",
    )
    pipeline_group.add_argument(
        "--no-macro-shells",
        action="store_false",
        dest="allow_macro_shells",
        help="Disallow large shell parts",
    )

    pipeline_group.add_argument(
        "--structural-mode",
        type=str,
        default="standard_enhanced",
        choices=["brick_only", "standard_enhanced", "full"],
        help="Structural mode: brick_only (standard bricks/plates only), "
             "standard_enhanced (+ brackets, hinges, modified), "
             "full (+ Technic beams, connectors) (default: standard_enhanced)",
    )

    pipeline_group.add_argument(
        "--scale-mode",
        type=str,
        default="fixed",
        choices=["fixed", "range", "macro_aware"],
        help="Scale search mode: fixed (single scale), range (evaluate range), "
             "macro_aware (detect resonant scales) (default: fixed)",
    )
    pipeline_group.add_argument(
        "--scale-min",
        type=int,
        default=None,
        help="Minimum scale in studs (for range/macro_aware modes)",
    )
    pipeline_group.add_argument(
        "--scale-max",
        type=int,
        default=None,
        help="Maximum scale in studs (for range/macro_aware modes)",
    )

    pipeline_group.add_argument(
        "--max-cost",
        type=float,
        default=None,
        dest="max_part_cost_usd",
        help="Maximum cost per part in USD (exclude expensive parts)",
    )
    pipeline_group.add_argument(
        "--max-rarity",
        type=float,
        default=None,
        dest="max_rarity_penalty",
        help="Maximum rarity penalty (0.0-1.0, exclude rare parts)",
    )

    pipeline_group.add_argument(
        "--solver-time-limit",
        type=float,
        default=300.0,
        help="Time limit for solver in seconds (default: 300)",
    )

    pipeline_group.add_argument(
        "--exclude-categories",
        type=str,
        default=None,
        help="Comma-separated BrickLink category IDs to exclude (e.g. '167,273,444')",
    )
    pipeline_group.add_argument(
        "--exclude-tags",
        type=str,
        default=None,
        help="Comma-separated capability tags to exclude (e.g. 'decorative_only,textile_only')",
    )

    pipeline_group.add_argument(
        "--catalog-path",
        type=str,
        default=None,
        help="Path to pre-compiled catalog (overrides --catalog)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Size Control
    # ═══════════════════════════════════════════════════════════════
    size_group = p.add_mutually_exclusive_group()
    size_group.add_argument(
        "--studs",
        type=int,
        default=None,
        help="Target size in studs (longest dimension). Default: 32 if not specified.",
    )
    size_group.add_argument(
        "--target-studs-x",
        type=int,
        default=None,
        help="Target model width in studs along X axis",
    )
    size_group.add_argument(
        "--target-studs-y",
        type=int,
        default=None,
        help="Target model depth in studs along Y axis",
    )

    p.add_argument(
        "--max-studs",
        type=int,
        default=200,
        help="Maximum studs in any XY dimension (default: 200)",
    )
    p.add_argument(
        "--max-plates",
        type=int,
        default=600,
        help="Maximum plates in Z dimension (default: 600)",
    )
    p.add_argument(
        "--max-voxels",
        type=int,
        default=10_000_000,
        help="Maximum total voxels to prevent excessive memory/time (default: 10M)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Mesh Transformations
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--rotate-x",
        type=float,
        default=0.0,
        help="Rotate input mesh around X axis (degrees)",
    )
    p.add_argument(
        "--rotate-y",
        type=float,
        default=0.0,
        help="Rotate input mesh around Y axis (degrees)",
    )
    p.add_argument(
        "--rotate-z",
        type=float,
        default=0.0,
        help="Rotate input mesh around Z axis (degrees)",
    )
    p.add_argument(
        "--texture-dir",
        type=str,
        default=None,
        help="Directory to search for texture images (OBJ workflow)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Voxelization Options
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--voxelizer",
        type=str,
        default="auto",
        choices=["auto", "sdf", "floodfill"],
        help="Voxelizer backend: auto (default, watertight\u2192sdf, else\u2192floodfill), "
        "sdf (fast but needs watertight), floodfill (robust)",
    )
    p.add_argument(
        "--seal-iters",
        type=int,
        default=1,
        help="[Floodfill] Morphological closing iterations to seal cracks (default: 1)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Packing Algorithm
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--packer",
        type=str,
        default="auto",
        choices=["auto", "1x1", "general", "multipass"],
        help="Packing algorithm: auto (default, selects based on catalog), "
        "1x1 (fast, perfect geometry), general (legacy largest-first), "
        "multipass (optimal geometry + efficiency)",
    )
    p.add_argument(
        "--enable-slopes",
        action="store_true",
        default=True,
        help="[Multipass] Enable slope placement on angled surfaces (default: True)",
    )
    p.add_argument(
        "--no-slopes",
        dest="enable_slopes",
        action="store_false",
        help="[Multipass] Disable slope placement",
    )
    p.add_argument(
        "--enable-hollowing",
        action="store_true",
        default=False,
        help="[Multipass] Enable intelligent interior hollowing (default: False)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Hollowing Options (Phase 1.5)
    # ═══════════════════════════════════════════════════════════════
    hollow_group = p.add_argument_group("Hollowing Options")

    hollow_group.add_argument(
        "--hollow-shell-thickness",
        type=int,
        default=2,
        help="Minimum thickness of external shell in voxels (default: 2). "
             "Higher values = thicker shell = more structural strength.",
    )

    hollow_group.add_argument(
        "--hollow-no-supports",
        dest="hollow_enable_supports",
        action="store_false",
        default=True,
        help="Disable vertical support columns in hollowed interior (default: enabled)",
    )

    hollow_group.add_argument(
        "--hollow-support-spacing",
        type=int,
        default=4,
        help="Place support columns every N studs (default: 4). "
             "Lower values = more supports = stronger but more parts.",
    )

    hollow_group.add_argument(
        "--hollow-support-min-height",
        type=int,
        default=6,
        help="Only add supports if interior height >= this plates (default: 6). "
             "Prevents unnecessary supports in shallow models.",
    )

    # ═══════════════════════════════════════════════════════════════
    # Buildability Options
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--support-mode",
        type=str,
        default="none",
        choices=["none", "columns"],
        help="Support mode: none (no scaffolding, default) or columns (add support columns to ground)",
    )
    p.add_argument(
        "--build-policy",
        type=str,
        default="balanced",
        choices=["relaxed", "balanced", "strict"],
        help="Buildability policy: relaxed, balanced (default), or strict",
    )
    p.add_argument(
        "--repairs",
        action="store_true",
        default=None,
        dest="allow_repairs",
        help="Enable automatic buildability repairs",
    )
    p.add_argument(
        "--no-repairs",
        action="store_false",
        dest="allow_repairs",
        help="Disable automatic buildability repairs",
    )

    # ═══════════════════════════════════════════════════════════════
    # LDraw Export Options
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--step-every-z",
        type=int,
        default=3,
        help="Insert LDraw STEP every N plate layers (default: 3, 0=no steps)",
    )


    # ═══════════════════════════════════════════════════════════════
    # Instructions Options
    # ═══════════════════════════════════════════════════════════════
    instr_group = p.add_argument_group("Instructions Options")

    instr_group.add_argument(
        "--include-instructions",
        action="store_true",
        default=False,
        help="Generate a PDF booklet with step-by-step build instructions",
    )

    instr_group.add_argument(
        "--cover-image",
        type=str,
        default=None,
        help="Path to an image for the instruction booklet cover. "
             "When provided, the cover page is split between this image "
             "and a 3D render of the model.",
    )

    instr_group.add_argument(
        "--instructions-min-parts",
        type=int,
        default=8,
        help="Minimum parts per build step (default: 8)",
    )

    instr_group.add_argument(
        "--instructions-max-parts",
        type=int,
        default=25,
        help="Maximum parts per build step (default: 25)",
    )

    # ═══════════════════════════════════════════════════════════════
    # Color Matching Options
    # ═══════════════════════════════════════════════════════════════
    color_group = p.add_argument_group("Color Matching Options")

    color_group.add_argument(
        "--color-gray-threshold",
        type=float,
        default=None,
        help="Chroma threshold below which colors are treated as neutral/gray (default: 10.0). "
             "Lower values = fewer colors treated as gray. Higher values = more colors treated as gray.",
    )

    color_group.add_argument(
        "--color-gray-threshold-range",
        type=str,
        default=None,
        metavar="START:END:STEP",
        help="Generate multiple outputs with gray threshold values from START to END by STEP. "
             "Example: --color-gray-threshold-range 5:20:5 generates outputs with thresholds [5, 10, 15, 20]. "
             "Outputs saved to OUTPUT_DIR/threshold_5/, OUTPUT_DIR/threshold_10/, etc.",
    )

    color_group.add_argument(
        "--color-hue-weight",
        type=float,
        default=None,
        help="Multiplier for hue importance in chromatic color matching (default: 1.0). "
             "Higher values = hue matters more. Lower values = hue matters less.",
    )

    color_group.add_argument(
        "--color-lightness-weight",
        type=float,
        default=None,
        help="Multiplier for lightness importance in chromatic color matching (default: 1.0). "
             "Higher values = lightness matters more. Lower values = lightness matters less.",
    )

    color_group.add_argument(
        "--color-chroma-weight",
        type=float,
        default=None,
        help="Multiplier for chroma/saturation importance in chromatic color matching (default: 1.0). "
             "Higher values = saturation matters more. Lower values = saturation matters less.",
    )

    color_group.add_argument(
        "--color-method",
        type=str,
        choices=["perceptual", "simple"],
        default="perceptual",
        help="Color matching method: 'perceptual' uses chroma-aware weighting (default), "
             "'simple' uses basic Lab distance.",
    )

    # ═══════════════════════════════════════════════════════════════
    # Debug Options
    # ═══════════════════════════════════════════════════════════════
    p.add_argument(
        "--dump-stats",
        action="store_true",
        default=False,
        help="Write grid statistics JSON to output directory",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose (DEBUG) logging",
    )

    return p


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_range_spec(spec: str) -> list[float]:
    """Parse a range specification like '5:20:5' into [5.0, 10.0, 15.0, 20.0].

    Parameters
    ----------
    spec : str
        Range specification in format 'START:END:STEP'

    Returns
    -------
    list[float]
        List of values from START to END (inclusive) by STEP

    Raises
    ------
    ValueError
        If spec is not in correct format or values are invalid
    """
    parts = spec.split(':')
    if len(parts) != 3:
        raise ValueError(
            f"Range spec must be 'START:END:STEP', got '{spec}'"
        )

    try:
        start = float(parts[0])
        end = float(parts[1])
        step = float(parts[2])
    except ValueError as e:
        raise ValueError(
            f"Range spec values must be numeric, got '{spec}': {e}"
        ) from e

    if step <= 0:
        raise ValueError(f"STEP must be positive, got {step}")
    if start > end:
        raise ValueError(f"START must be <= END, got {start} > {end}")

    # Generate values from start to end (inclusive) by step
    values = []
    current = start
    while current <= end + 1e-9:  # Small epsilon for float comparison
        values.append(round(current, 2))  # Round to 2 decimals
        current += step

    return values


def _determine_target_studs(
    args: argparse.Namespace,
    mesh_extents: tuple[float, float, float],
    stud_pitch: float,
) -> int:
    """Determine the target stud count for the longest dimension."""
    if args.studs is not None:
        return args.studs
    if args.target_studs_x is not None:
        return args.target_studs_x
    if args.target_studs_y is not None:
        return args.target_studs_y

    # Auto-scale: default to 32 studs (small but fast for testing)
    default = 32
    logger.info("No target size specified; using default %d studs", default)
    return min(default, args.max_studs)


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the Rubric CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)

    t0 = time.perf_counter()
    logger.info("Rubric v1 -- 3D mesh to LEGO converter")

    try:
        import numpy as np

        from rubric.build.buildability import BuildPolicy, analyze_buildability, repair_model
        from rubric.catalog.catalog import load_catalog
        from rubric.io.mesh_load import load_mesh, center_and_scale
        from rubric.grid.voxelizer import voxelize
        from rubric.grid.grid import OccupancyGrid
        from rubric.pack.pack_1x1 import pack_1x1, PackResult
        from rubric.pack.pack_general import pack_general, Placement
        from rubric.color.quantize import Palette, resolve_palette_path
        from rubric.export.ldraw import export_ldr
        from rubric.export.bom import compute_bom, export_bom_csv, bom_summary

        # ── 1. Load catalog ─────────────────────────────────────────────
        if args.catalog == "auto":
            from rubric.catalog.ingest import ingest_bricklink_data
            from pathlib import Path as _Path
            data_dir = _Path("utils/brick_data")
            if not data_dir.exists():
                data_dir = _Path(__file__).parent.parent / "utils" / "brick_data"
            logger.info("Auto-generating catalog from BrickLink data: %s", data_dir)
            compiled = ingest_bricklink_data(data_dir, phases=["phase1"])
            # Convert CompiledCatalog to Catalog via JSON round-trip
            import tempfile as _tempfile
            from rubric.catalog.ingest import CompiledCatalog
            parts_list = []
            for pid, pdef in compiled.parts.items():
                entry = {
                    "id": pdef.id,
                    "type": pdef.type,
                    "size_studs": list(pdef.size_studs),
                    "height_plates": pdef.height_plates,
                    "rotations": list(pdef.rotations),
                    "cost": pdef.cost,
                    "ldraw_id": pdef.ldraw_id,
                }
                if pdef.size_studs[0] != pdef.size_studs[1]:
                    entry["ldraw_rot0_rotation_deg"] = 0
                parts_list.append(entry)
            # Ensure standard aliases exist for pack_multipass
            alias_map = {
                "3005_brick": "brick_1x1x1",
                "3024_plate": "plate_1x1x1",
                "3004_brick": "brick_1x2x1",
                "3023_plate": "plate_1x2x1",
                "3003_brick": "brick_2x2x1",
                "3022_plate": "plate_2x2x1",
                "3001_brick": "brick_2x4x1",
                "3020_plate": "plate_2x4x1",
            }
            existing_ids = {p["id"] for p in parts_list}
            for orig_id, alias_id in alias_map.items():
                if orig_id in existing_ids and alias_id not in existing_ids:
                    for p in parts_list:
                        if p["id"] == orig_id:
                            alias = dict(p)
                            alias["id"] = alias_id
                            parts_list.append(alias)
                            break
            cat_dict = {"parts": parts_list, "stud_pitch_mm": 8.0, "plate_height_mm": 3.2}
            with _tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
                import json as _json
                _json.dump(cat_dict, tmp)
                tmp_path = tmp.name
            catalog = load_catalog(tmp_path)
            import os as _os
            _os.unlink(tmp_path)
        else:
            logger.info("Loading catalog: %s", args.catalog)
            catalog = load_catalog(args.catalog)
        logger.info("Build mode: %s", args.mode)
        logger.info(
            "Catalog: %d parts, quantum dx=%d dy=%d dz=%d",
            len(catalog.parts),
            catalog.quantum.dx_stud,
            catalog.quantum.dy_stud,
            catalog.quantum.dz_plate,
        )

        stud_pitch = catalog.stud_pitch_mm
        plate_height = catalog.plate_height_mm

        # ── 2. Load mesh ────────────────────────────────────────────────
        logger.info("Loading mesh: %s", args.mesh)
        rotate_deg = (args.rotate_x, args.rotate_y, args.rotate_z)
        if any(rotate_deg):
            logger.info(
                "Input rotation: X=%.1f\u00b0, Y=%.1f\u00b0, Z=%.1f\u00b0 (applied before scaling)",
                args.rotate_x,
                args.rotate_y,
                args.rotate_z,
            )
        mesh = load_mesh(args.mesh, texture_dir=args.texture_dir, rotate_deg=rotate_deg)

        # ── 3. Scale to target size ─────────────────────────────────────
        target_studs = _determine_target_studs(args, tuple(mesh.extents), stud_pitch)
        target_studs = min(target_studs, args.max_studs)
        logger.info("Target size: %d studs (max dimension)", target_studs)
        mesh, scale_info = center_and_scale(mesh, target_studs, stud_pitch, plate_height)

        grid_x, grid_y = scale_info["grid_dims_studs"]
        grid_z = scale_info["grid_dim_plates"]

        # Clamp Z
        if grid_z > args.max_plates:
            logger.warning(
                "Grid Z (%d plates) exceeds max (%d); clamping",
                grid_z,
                args.max_plates,
            )
            grid_z = args.max_plates

        # ── 3b. Validate grid dimensions ────────────────────────────────
        total_voxels = grid_x * grid_y * grid_z

        # Early logging of grid dimensions for debugging
        logger.info(
            "Grid dimensions: %d \u00d7 %d \u00d7 %d = %s voxels",
            grid_x,
            grid_y,
            grid_z,
            f"{total_voxels:,}",
        )

        # Check for X/Y exceeding max_studs
        if grid_x > args.max_studs or grid_y > args.max_studs:
            logger.warning(
                "Grid X/Y dimensions (%d, %d) exceed --max-studs (%d)",
                grid_x,
                grid_y,
                args.max_studs,
            )
            logger.warning(
                "This may produce excessive parts and long processing times. "
                "Consider reducing --studs or increasing --max-studs."
            )

        # Check total voxel count against max_voxels limit
        if total_voxels > args.max_voxels:
            logger.error(
                "Grid too large: %d \u00d7 %d \u00d7 %d = %s voxels (max %s allowed)",
                grid_x,
                grid_y,
                grid_z,
                f"{total_voxels:,}",
                f"{args.max_voxels:,}",
            )
            logger.error(
                "This would cause excessive memory usage and processing time. "
                "Possible causes:"
            )
            logger.error("  - Mesh has wrong units (e.g., meters instead of mm)")
            logger.error("  - Mesh has outlier vertices far from main geometry")
            logger.error("  - --studs value is too large for mesh aspect ratio")
            logger.error("Solutions:")
            logger.error("  - Check mesh in Blender/MeshLab for scale and outliers")
            logger.error("  - Reduce --studs value (try --studs 32 or --studs 48)")
            logger.error("  - Use --target-studs-x or --target-studs-y for specific dimension")
            logger.error("  - Increase --max-voxels if you have sufficient RAM/time")
            return 1

        # Warning for large grids
        if total_voxels > 1_000_000:
            logger.warning(
                "Large grid (%s voxels) may take significant time and memory",
                f"{total_voxels:,}",
            )
            logger.warning("Processing will continue, but expect longer runtime...")

        # ── 4. Voxelize ─────────────────────────────────────────────────
        logger.info("Voxelizing: %d x %d x %d grid", grid_x, grid_y, grid_z)
        vox = voxelize(
            mesh,
            stud_pitch_mm=stud_pitch,
            plate_height_mm=plate_height,
            grid_dims=(grid_x, grid_y, grid_z),
            backend=args.voxelizer,
            # SDF backend options
            keep_sdf=False,
            # Floodfill backend options
            seal_iters=args.seal_iters,
            seal_connectivity=6,
            flood_connectivity=6,
            keep_largest=True,
            keep_debug=False,
        )

        logger.info("Voxelization backend used: %s", vox.backend_used)
        if vox.stats:
            logger.info("Voxelization stats: %s", vox.stats)

        if vox.n_occupied == 0:
            logger.error("Voxelization produced zero occupied voxels -- aborting")
            return 1

        # ── 5. Grid analysis ────────────────────────────────────────────
        grid = OccupancyGrid(occ=vox.occupancy)
        stats = grid.compute_stats()
        logger.info("Grid stats:\n%s", grid.summary())

        # Add support columns ONLY if explicitly requested
        if args.support_mode == "columns" and stats.n_unsupported > 0:
            added = grid.add_support_columns()
            logger.info("Added %d support voxels (support_mode=columns)", added)
            stats = grid.compute_stats()
        elif stats.n_unsupported > 0:
            logger.info(
                "Found %d unsupported voxels; support_mode=%s (no columns will be added)",
                stats.n_unsupported,
                args.support_mode,
            )

        # ── 5b. Create build policy (needed by multipass Phase 6) ───────
        if args.build_policy == "relaxed":
            policy = BuildPolicy.relaxed()
        elif args.build_policy == "strict":
            policy = BuildPolicy.strict()
        else:
            policy = BuildPolicy.balanced()

        # Apply CLI overrides to policy
        if args.allow_repairs is not None:
            policy = dataclasses.replace(policy, allow_repairs=args.allow_repairs)

        logger.info("Buildability policy: %s", args.build_policy)

        # ── 6. Pack ─────────────────────────────────────────────────────
        # Determine which packer to use based on catalog and CLI args
        catalog_part_ids = set(catalog.part_ids)
        only_1x1 = catalog_part_ids <= {"brick_1x1x1", "plate_1x1x1"}

        # Check for --packer flag (defaults to auto)
        packer_mode = getattr(args, "packer", "auto")

        # Track whether the multipass packer was used (it includes Phase 6
        # buildability internally, so we skip the separate step 7 repair).
        used_multipass = False

        # ── 6a. New optimization pipeline (unless --legacy-packer) ──────
        used_new_pipeline = False

        if not args.legacy_packer and packer_mode == "auto":
            try:
                from rubric.catalog.universe import (
                    build_solver_mode_from_args,
                    compile_universe_from_catalog,
                )
                from rubric.pack.pipeline import (
                    Pipeline,
                    PipelineConfig,
                    PipelineMode,
                )
                from rubric.solver.scale_search import ScaleSearchConfig, ScaleMode

                logger.info("Using new optimization pipeline")

                # Build SolverMode from CLI args
                solver_mode = build_solver_mode_from_args(args)
                logger.info(
                    "Solver mode: style=%s, technic=%s, snot=%s, structural=%s",
                    solver_mode.style,
                    solver_mode.allow_technic,
                    solver_mode.allow_snot,
                    solver_mode.structural_mode,
                )

                # Compile legal universe
                legal_universe = compile_universe_from_catalog(catalog, solver_mode)
                logger.info("Legal universe: %d parts", len(legal_universe.parts))

                # Build scale search config (if applicable)
                scale_config = None
                scale_mode_str = getattr(args, "scale_mode", "fixed")
                if scale_mode_str != "fixed":
                    scale_config = ScaleSearchConfig(
                        mode=ScaleMode(scale_mode_str),
                        fixed_studs=target_studs,
                        range_min=getattr(args, "scale_min", None),
                        range_max=getattr(args, "scale_max", None),
                    )

                # Build pipeline config
                pipeline_config = PipelineConfig(
                    mode=PipelineMode.NEW,
                    solver_mode=solver_mode,
                    enable_feature_grid=True,
                    scale_search_config=scale_config,
                    enable_master_solver=True,
                    enable_structural_feedback=True,
                    enable_lns=True,
                    enable_buildability_validation=True,
                    enable_fallback_to_legacy=True,
                    enable_fallback_to_greedy=True,
                    verbose=args.verbose,
                    time_limit_seconds=getattr(args, "solver_time_limit", 300.0),
                )

                # Run pipeline
                pipeline = Pipeline(pipeline_config)
                pipeline_result = pipeline.run(
                    target_grid=grid.occ,
                    legal_universe=legal_universe,
                    mesh_bounds_mm=tuple(mesh.extents) if hasattr(mesh, "extents") else None,
                )

                if pipeline_result.success and len(pipeline_result.placements) > 0:
                    used_new_pipeline = True
                    logger.info(
                        "New pipeline: %d parts, coverage=%.1f%%",
                        pipeline_result.num_parts,
                        pipeline_result.coverage_ratio * 100,
                    )

                    # Build a PackResult compatible with the rest of the CLI
                    n_bricks_new = 0
                    n_plates_new = 0
                    for p in pipeline_result.placements:
                        try:
                            pdef = catalog.get_part(p.part_id)
                            if pdef.height_plates >= 3:
                                n_bricks_new += 1
                            else:
                                n_plates_new += 1
                        except KeyError:
                            n_bricks_new += 1  # Assume brick if unknown

                    pack_result = PackResult(
                        placements=pipeline_result.placements,
                        n_bricks=n_bricks_new,
                        n_plates=n_plates_new,
                        n_total=pipeline_result.num_parts,
                        coverage_pct=pipeline_result.coverage_ratio * 100,
                    )

                    # Log pass details
                    for pass_res in pipeline_result.passes_executed:
                        logger.info(
                            "  %s %s: %s (%.2fs)",
                            "\u2713" if pass_res.success else "\u2717",
                            pass_res.pass_name,
                            pass_res.message,
                            pass_res.time_seconds,
                        )
                else:
                    logger.warning(
                        "New pipeline did not produce a valid solution; "
                        "falling back to legacy packer"
                    )
                    if pipeline_result.errors:
                        for err in pipeline_result.errors:
                            logger.warning("  Pipeline error: %s", err)

            except Exception as exc:
                logger.warning(
                    "New pipeline failed (%s); falling back to legacy packer",
                    exc,
                )

        # ── 6b. Legacy packer (fallback or explicit --legacy-packer) ────
        if not used_new_pipeline and (packer_mode == "1x1" or (packer_mode == "auto" and only_1x1)):
            logger.info("Using 1\u00d71-only packer (fast column-wise algorithm)")
            pack_result = pack_1x1(grid.occ, catalog)
            logger.info(
                "Packed: %d bricks + %d plates = %d parts (%.1f%% coverage)",
                pack_result.n_bricks,
                pack_result.n_plates,
                pack_result.n_total,
                pack_result.coverage_pct,
            )
        elif not used_new_pipeline and (packer_mode == "multipass" or (packer_mode == "auto" and len(catalog_part_ids) > 2)):
            logger.info("Using multi-pass V2 packer (optimal geometry + part efficiency)")
            from rubric.pack.pack_multipass import pack_multipass, MultipassConfig

            used_multipass = True

            # Get default color from catalog if available, otherwise use white (15)
            default_color = getattr(catalog, 'default_color', 15)

            # Create V2 config from CLI args
            # Note: Phases 2-4 are disabled for now as they need mesh/palette/etc
            # Phase 5 (consolidation) is what we want - it replaces 1x1s with larger parts
            mp_config = MultipassConfig(
                # Phase toggles
                enable_phase1_5_hollowing=args.enable_hollowing,
                enable_phase2_color=False,  # Skip color/split (needs mesh texture)
                enable_phase3_overhang=False,  # Skip overhang support (needs mesh)
                enable_phase4_slopes=args.enable_slopes if hasattr(args, 'enable_slopes') else False,
                enable_phase5_consolidation=True,  # Enable consolidation (this is what we want!)

                # Hollowing parameters (Phase 1.5)
                hollow_shell_thickness=args.hollow_shell_thickness,
                hollow_enable_supports=args.hollow_enable_supports,
                hollow_support_spacing=args.hollow_support_spacing,
                hollow_support_min_height=args.hollow_support_min_height,

                # Consolidation parameters (Phase 5)
                consolidation_strategy="greedy_largest",
                consolidation_min_gain=2,

                # General
                default_color=default_color,
                verbose=args.verbose,
            )

            # Run V2 pipeline (Phase 6 handles buildability using our policy)
            result = pack_multipass(
                occupancy=grid.occ,
                catalog=catalog,
                build_policy=policy,
                config=mp_config,
            )

            # Extract placements and compute stats
            final_placements = result.final_placements
            n_bricks = sum(1 for p in final_placements if catalog.get_part(p.part_id).height_plates >= 3)
            n_plates = sum(1 for p in final_placements if catalog.get_part(p.part_id).height_plates < 3)

            # Create PackResult compatible with rest of CLI
            pack_result = PackResult(
                placements=final_placements,
                n_bricks=n_bricks,
                n_plates=n_plates,
                n_total=len(final_placements),
                coverage_pct=result.phase_results[-1].coverage_pct if result.phase_results else 0.0,
            )

            logger.info(
                "Packed: %d parts (%.1f%% coverage)",
                pack_result.n_total,
                pack_result.coverage_pct,
            )
            logger.info("Part breakdown: %d bricks, %d plates", pack_result.n_bricks, pack_result.n_plates)
        elif not used_new_pipeline:
            logger.info("Using general multi-size packer (largest-first with hollowing)")
            pack_result = pack_general(
                grid.occ,
                catalog,
                default_color=15,
                shell_thickness=2,
                allow_hollowing=True,
                hollowing_stride=2,
            )
            logger.info(
                "Packed: %d parts (%.1f%% coverage, %.1f%% interior hollowed)",
                pack_result.n_total,
                pack_result.coverage_pct,
                pack_result.hollowing_pct,
            )
            logger.info("Part usage: %s", ", ".join(f"{k}={v}" for k, v in pack_result.part_counts.items()))

        # ── 7. Buildability analysis and repair ─────────────────────────
        # When multipass packer was used, Phase 6 already performed
        # buildability analysis and repair -- just log the final status.
        # When new pipeline was used, Pass 8 already handled buildability.
        # For other packers, run the full analysis + repair here.
        if used_new_pipeline:
            # New pipeline Pass 8 already handled buildability
            buildability_report = analyze_buildability(
                pack_result.placements,
                catalog,
                grid.shape,
                policy,
            )
            logger.info("Buildability (from new pipeline):\n%s", buildability_report.summary())
        elif used_multipass:
            # Phase 6 already handled buildability; log the result
            buildability_report = analyze_buildability(
                pack_result.placements,
                catalog,
                grid.shape,
                policy,
            )
            logger.info("Buildability (from Phase 6):\n%s", buildability_report.summary())
        else:
            # Analyze buildability
            buildability_report = analyze_buildability(
                pack_result.placements,
                catalog,
                grid.shape,
                policy,
            )

            logger.info("Buildability analysis:\n%s", buildability_report.summary())

            # Attempt repairs if needed and enabled
            if not buildability_report.is_buildable and policy.allow_repairs:
                logger.info("Attempting buildability repairs...")
                repaired_placements, final_report = repair_model(
                    pack_result.placements,
                    catalog,
                    grid.shape,
                    policy,
                    target_occ=grid.occ,
                )

                logger.info("After repair:\n%s", final_report.summary())

                # Update pack result with repaired placements
                if len(repaired_placements) > len(pack_result.placements):
                    logger.info("Added %d repair parts", len(repaired_placements) - len(pack_result.placements))
                    pack_result = dataclasses.replace(
                        pack_result,
                        placements=repaired_placements,
                        n_total=len(repaired_placements),
                    )

        # ── 8. Color assignment ─────────────────────────────────────────
        # Determine gray threshold values to iterate over
        gray_thresholds: list[float] = []
        if args.color_gray_threshold_range:
            # Parse range specification
            try:
                gray_thresholds = _parse_range_spec(args.color_gray_threshold_range)
                logger.info("Parameter sweep: gray_threshold values = %s", gray_thresholds)
            except ValueError as e:
                logger.error("Invalid --color-gray-threshold-range: %s", e)
                return 1
        elif args.color_gray_threshold is not None:
            gray_thresholds = [args.color_gray_threshold]
        else:
            # Use default threshold
            gray_thresholds = [10.0]

        # Sample colors once (same for all threshold iterations)
        catalog_parts = {p.id: p.height_plates for p in catalog.parts}

        if mesh.has_texture:
            from rubric.color.sample import sample_colors_from_texture
            from rubric.io.mesh_load import GridTransform

            # Create GridTransform for correct coordinate mapping
            grid_transform = GridTransform(
                origin_mm=np.array([0.0, 0.0, 0.0]), step_mm=np.array([stud_pitch, stud_pitch, plate_height])
            )

            sampled_rgbs, color_stats = sample_colors_from_texture(
                pack_result.placements,
                mesh,
                grid.occ,
                grid_transform,
                catalog_parts,
                sample_mode="visible_face",
                debug=args.verbose,
            )
            logger.info("Color sampling stats:\n%s", color_stats.summary())
        else:
            from rubric.color.sample import sample_colors_uniform

            sampled_rgbs = sample_colors_uniform(pack_result.placements)

        rgb_array = np.array(sampled_rgbs, dtype=np.uint8)

        # Iterate over gray threshold values
        for threshold_idx, gray_threshold in enumerate(gray_thresholds):
            if len(gray_thresholds) > 1:
                logger.info(
                    "Processing threshold %d/%d: gray_threshold=%.1f",
                    threshold_idx + 1,
                    len(gray_thresholds),
                    gray_threshold,
                )

            # Load palette with current threshold
            palette_path = resolve_palette_path(catalog.palette_name)
            palette = Palette.load(palette_path, c_neutral_threshold=gray_threshold)

            # Filter palette to only supported colors (if specified in catalog)
            if catalog.supported_color_names:
                palette = palette.filter_by_names(catalog.supported_color_names)
                if threshold_idx == 0:  # Only log once
                    logger.info("Using %d colors from catalog's supported_color_names", len(palette.colors))

            # Match colors using current threshold
            # Resolve color weight parameters (default to 1.0 if not specified)
            hue_w = args.color_hue_weight if args.color_hue_weight is not None else 1.0
            lightness_w = args.color_lightness_weight if args.color_lightness_weight is not None else 1.0
            chroma_w = args.color_chroma_weight if args.color_chroma_weight is not None else 1.0

            matched_colors = palette.nearest_batch(
                rgb_array,
                c_gray_threshold=gray_threshold,
                hue_weight=hue_w,
                lightness_weight=lightness_w,
                chroma_weight=chroma_w,
            )

            color_names = {c.ldraw_code: c.name for c in palette.colors}

            colored_placements: list[Placement] = []
            for p, pc in zip(pack_result.placements, matched_colors):
                colored_placements.append(
                    Placement(
                        part_id=p.part_id,
                        x=p.x,
                        y=p.y,
                        z=p.z,
                        rotation=p.rotation,
                        color_id=pc.ldraw_code,
                    )
                )

            # Determine output directory for this threshold
            base_output_dir = Path(args.output)
            if len(gray_thresholds) > 1:
                # Create subdirectory for each threshold value
                output_dir = base_output_dir / f"threshold_{gray_threshold:.1f}"
            else:
                output_dir = base_output_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            # ── 9. Export LDraw ─────────────────────────────────────────────
            ldr_path = export_ldr(
                colored_placements,
                catalog,
                output_dir / "model.ldr",
                model_name=Path(args.mesh).stem,
                step_every_z=args.step_every_z if args.step_every_z > 0 else None,
            )
            logger.info("LDraw model: %s", ldr_path)

            # ── 10. Export BOM ──────────────────────────────────────────────
            bom = compute_bom(colored_placements, catalog, color_names=color_names)
            bom_path = export_bom_csv(bom, output_dir / "bom.csv")
            logger.info("BOM: %s", bom_path)
            logger.info("\n%s", bom_summary(bom))

            # ── 11. Export metadata ─────────────────────────────────────────
            if args.dump_stats:
                from rubric.grid.debug import dump_stats_json

                # Write metadata for reproducibility
                scale_info_with_rotation = {
                    **scale_info,
                    "rotation_degrees_xyz": [args.rotate_x, args.rotate_y, args.rotate_z],
                    "rotation_order": "X->Y->Z",
                }
                dump_stats_json(stats, output_dir / "stats.json", extra=scale_info_with_rotation)

            metadata = {
                "input_mesh": str(Path(args.mesh).name),
                "rotation_degrees_xyz": [args.rotate_x, args.rotate_y, args.rotate_z],
                "rotation_order": "X->Y->Z",
                "target_studs": target_studs,
                "catalog": str(Path(args.catalog).name),
                "voxelizer_backend": vox.backend_used,
                "grid_dimensions": {
                    "studs": [grid_x, grid_y],
                    "plates": grid_z,
                },
                "color_parameters": {
                    "gray_threshold": gray_threshold,
                    "method": args.color_method,
                    "hue_weight": hue_w,
                    "lightness_weight": lightness_w,
                    "chroma_weight": chroma_w,
                },
            }
            metadata_path = output_dir / "metadata.json"
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
            logger.info("Metadata: %s", metadata_path)

            # ── 12. Generate build instructions ─────────────────────────────
            if args.include_instructions:
                from rubric.instructions.generate import generate_instructions

                logger.info("Generating build instructions PDF…")
                instructions_path = output_dir / "instructions.pdf"
                try:
                    generate_instructions(
                        placements=colored_placements,
                        catalog=catalog,
                        output_path=instructions_path,
                        model_name=Path(args.mesh).stem,
                        cover_image_path=args.cover_image,
                        step_render_resolution=(800, 600),
                        min_parts_per_step=args.instructions_min_parts,
                        max_parts_per_step=args.instructions_max_parts,
                    )
                    logger.info("Instructions PDF: %s", instructions_path)
                except Exception as e:
                    logger.error("Failed to generate instructions: %s", e)
                    logger.warning("Continuing without instructions PDF")

        # Generate sweep summary if multiple thresholds were processed
        if len(gray_thresholds) > 1:
            summary_path = base_output_dir / "sweep_summary.txt"
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("Parameter Sweep Summary\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Input mesh: {Path(args.mesh).name}\n")
                f.write(f"Catalog: {Path(args.catalog).name}\n")
                f.write(f"Target studs: {target_studs}\n\n")
                f.write(f"Gray threshold values tested: {gray_thresholds}\n\n")
                f.write("Output directories:\n")
                for threshold in gray_thresholds:
                    f.write(f"  - threshold_{threshold:.1f}/\n")
                f.write("\n")
                f.write("To compare results:\n")
                f.write("  1. Open each threshold_*/model.ldr in an LDraw viewer\n")
                f.write("  2. Compare color distribution in each threshold_*/bom.csv\n")
                f.write("  3. Review metadata in each threshold_*/metadata.json\n")
            logger.info("Sweep summary: %s", summary_path)

    except Exception:
        logger.exception("Pipeline failed")
        return 1

    elapsed = time.perf_counter() - t0
    logger.info("Done in %.2fs", elapsed)

    return 0


if __name__ == "__main__":
    sys.exit(main())

