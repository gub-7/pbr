"""Bill of Materials (BOM) export: CSV and summary.

Produces a parts list grouped by (part_id, color) with counts and costs.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from rubric.catalog.catalog import Catalog
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BomEntry:
    """One row in the BOM."""

    part_id: str
    part_type: str
    ldraw_id: str
    color_id: int
    color_name: str
    count: int
    unit_cost: float
    total_cost: float


@dataclass
class Bom:
    """Complete bill of materials."""

    entries: list[BomEntry]
    total_parts: int
    total_cost: float
    unique_parts: int
    unique_colors: int


def compute_bom(
    placements: list[Placement],
    catalog: Catalog,
    color_names: dict[int, str] | None = None,
) -> Bom:
    """Compute BOM from placements.

    Parameters
    ----------
    placements : list[Placement]
        All placed parts.
    catalog : Catalog
        Runtime catalog for part metadata.
    color_names : dict, optional
        Mapping of LDraw color code -> human-readable name.

    Returns
    -------
    Bom
        The computed bill of materials.
    """
    if color_names is None:
        color_names = {}

    # Count by (part_id, color_id)
    counter: Counter[tuple[str, int]] = Counter()
    for p in placements:
        counter[(p.part_id, p.color_id)] += 1

    entries: list[BomEntry] = []
    for (part_id, color_id), count in sorted(counter.items()):
        part_def = catalog.get_part(part_id)
        entries.append(BomEntry(
            part_id=part_id,
            part_type=part_def.type,
            ldraw_id=part_def.ldraw_id,
            color_id=color_id,
            color_name=color_names.get(color_id, f"Color {color_id}"),
            count=count,
            unit_cost=part_def.cost,
            total_cost=part_def.cost * count,
        ))

    total_parts = sum(e.count for e in entries)
    total_cost = sum(e.total_cost for e in entries)
    unique_parts = len(set(e.part_id for e in entries))
    unique_colors = len(set(e.color_id for e in entries))

    return Bom(
        entries=entries,
        total_parts=total_parts,
        total_cost=total_cost,
        unique_parts=unique_parts,
        unique_colors=unique_colors,
    )


def export_bom_csv(bom: Bom, output_path: str | Path) -> Path:
    """Write BOM to a CSV file.

    Parameters
    ----------
    bom : Bom
        Computed bill of materials.
    output_path : str or Path
        Path to write the CSV file.

    Returns
    -------
    Path
        The path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Part ID", "Type", "LDraw ID", "Color Code",
            "Color Name", "Count", "Unit Cost", "Total Cost",
        ])
        for e in bom.entries:
            writer.writerow([
                e.part_id, e.part_type, e.ldraw_id, e.color_id,
                e.color_name, e.count, f"{e.unit_cost:.2f}", f"{e.total_cost:.2f}",
            ])
        # Summary row
        writer.writerow([])
        writer.writerow(["TOTAL", "", "", "", "", bom.total_parts, "", f"{bom.total_cost:.2f}"])
        writer.writerow(["Unique parts", bom.unique_parts])
        writer.writerow(["Unique colors", bom.unique_colors])

    logger.info("BOM exported: %s (%d entries)", output_path, len(bom.entries))
    return output_path


def bom_summary(bom: Bom) -> str:
    """Return a human-readable BOM summary string."""
    lines = [
        f"Bill of Materials:",
        f"  Total parts: {bom.total_parts:,}",
        f"  Unique part types: {bom.unique_parts}",
        f"  Unique colors: {bom.unique_colors}",
        f"  Estimated cost: {bom.total_cost:.1f}",
        "",
        "  Breakdown:",
    ]
    for e in bom.entries:
        lines.append(
            f"    {e.part_id} ({e.color_name}): {e.count:,} x {e.unit_cost:.2f} = {e.total_cost:.2f}"
        )
    return "\n".join(lines)

