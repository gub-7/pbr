#!/usr/bin/env python3
"""Generate a catalog JSON from BrickLink CSV data.

This script reads the scraped BrickLink CSV files in ``utils/brick_data/``
and produces a JSON catalog file that can be loaded by
``rubric.catalog.catalog.load_catalog``.

Usage
-----
    python -m rubric.scripts.generate_catalog
    python -m rubric.scripts.generate_catalog --phases phase1 -o catalogs/generated_phase1.json
    python -m rubric.scripts.generate_catalog --phases phase1,phase2 -o catalogs/generated_full.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure the project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rubric.catalog.ingest import (
    ingest_bricklink_data,
    CompiledCatalog,
    _PHASE1_CATEGORIES,
    _PHASE2_CATEGORIES,
    _PHASE3_CATEGORIES,
)

logger = logging.getLogger("rubric.scripts.generate_catalog")


def _compiled_catalog_to_json_dict(
    catalog: CompiledCatalog,
    *,
    stud_pitch_mm: float = 8.0,
    plate_height_mm: float = 3.2,
    palette_name: str = "lego_official_basic",
    include_technic: bool = True,
) -> dict:
    """Convert a ``CompiledCatalog`` into the JSON dict format expected by
    ``Catalog.from_dict`` / ``load_catalog``.
    """
    parts_json: list[dict] = []
    seen_ids: set[str] = set()

    for part_def in catalog.parts.values():
        if not include_technic and part_def.system_family == "technic":
            continue
        if part_def.id in seen_ids:
            continue
        seen_ids.add(part_def.id)

        is_square = part_def.size_studs[0] == part_def.size_studs[1]

        entry: dict = {
            "id": part_def.id,
            "type": part_def.type,
            "size_studs": list(part_def.size_studs),
            "height_plates": part_def.height_plates,
            "rotations": list(part_def.rotations),
            "cost": round(part_def.cost, 4),
            "ldraw_id": part_def.ldraw_id,
        }

        # Non-square parts need explicit ldraw_rot0_rotation_deg
        if not is_square:
            entry["ldraw_rot0_rotation_deg"] = 0

        if part_def.slope_angle is not None:
            entry["slope_angle"] = part_def.slope_angle
        if part_def.slope_direction is not None:
            entry["slope_direction"] = part_def.slope_direction

        parts_json.append(entry)

    # Sort by type then by volume (largest first)
    type_order = {
        "brick": 0, "brick_modified": 1, "brick_round": 2,
        "plate": 3, "plate_modified": 4, "plate_round": 5,
        "tile": 6, "tile_modified": 7, "tile_round": 8,
        "slope": 9, "slope_curved": 10, "slope_inverted": 11,
        "wedge": 12, "wedge_plate": 13,
        "arch": 14, "panel": 15, "bracket": 16, "hinge": 17,
    }
    parts_json.sort(key=lambda p: (
        type_order.get(p["type"], 99),
        -(p["size_studs"][0] * p["size_studs"][1] * p["height_plates"]),
        p["id"],
    ))

    # Ensure standard IDs exist for the multipass packer.
    # The packer requires brick_1x1x1 and plate_1x1x1 by those exact IDs.
    _STANDARD_ID_MAP = {
        "3005_brick": "brick_1x1x1",
        "3004_brick": "brick_1x2x1",
        "3003_brick": "brick_2x2x1",
        "3001_brick": "brick_2x4x1",
        "3024_plate": "plate_1x1x1",
        "3023_plate": "plate_1x2x1",
        "3022_plate": "plate_2x2x1",
        "3020_plate": "plate_2x4x1",
    }
    for entry in parts_json:
        if entry["id"] in _STANDARD_ID_MAP:
            entry["id"] = _STANDARD_ID_MAP[entry["id"]]

    return {
        "units": {
            "stud_pitch_mm": stud_pitch_mm,
            "plate_height_mm": plate_height_mm,
        },
        "colors": {
            "palette": palette_name,
        },
        "parts": parts_json,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_catalog",
        description="Generate a catalog JSON from BrickLink CSV data.",
    )
    parser.add_argument(
        "--data-dir", type=str, default="utils/brick_data",
        help="Path to brick_data directory (default: utils/brick_data)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="catalogs/generated_full.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--phases", type=str, default="phase1",
        help="Comma-separated phases (default: phase1)",
    )
    parser.add_argument(
        "--no-technic", action="store_true", default=False,
        help="Exclude Technic parts",
    )
    parser.add_argument(
        "--palette", type=str, default="lego_official_basic",
        help="Palette name (default: lego_official_basic)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", default=False)

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data directory not found: %s", data_dir)
        return 1

    phases = [p.strip() for p in args.phases.split(",")]
    logger.info("Phases: %s", phases)
    logger.info("Ingesting BrickLink data from %s ...", data_dir)

    catalog = ingest_bricklink_data(data_dir, phases=phases, use_real_geometry=False)
    logger.info("Ingested %d parts across %d categories", len(catalog.parts), len(catalog.by_category))

    for cat_id in sorted(catalog.by_category.keys()):
        parts_list = catalog.by_category[cat_id]
        cat_name = parts_list[0].category_name if parts_list else "?"
        logger.info("  Category %d (%s): %d parts", cat_id, cat_name, len(parts_list))

    json_dict = _compiled_catalog_to_json_dict(
        catalog, palette_name=args.palette, include_technic=not args.no_technic,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_dict, f, indent=2, ensure_ascii=False)

    logger.info("Wrote %d parts to %s", len(json_dict["parts"]), output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
