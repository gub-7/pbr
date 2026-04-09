"""BrickLink to LDraw part number mapping.

**Phase 2 (TDD Task 2.4)**: Maps BrickLink part numbers to LDraw part files.

This mapping is necessary because:
- BrickLink uses part numbers like "3001", "3005"
- LDraw uses filenames like "3001.dat", "3005.dat"
- Some parts have different numbering schemes
- Some parts have multiple variants (a, b, c suffixes)

Sources:
- LDraw parts library (parts/ directory)
- BrickLink rebrickable.com mapping
- Manual corrections for known discrepancies
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core Mapping Database
# ---------------------------------------------------------------------------

# Common brick parts (verified mapping)
BRICKLINK_TO_LDRAW = {
    # 1×N bricks
    "3005": "3005.dat",    # 1×1 brick
    "3004": "3004.dat",    # 1×2 brick
    "3622": "3622.dat",    # 1×3 brick
    "3010": "3010.dat",    # 1×4 brick
    "3009": "3009.dat",    # 1×6 brick
    "3008": "3008.dat",    # 1×8 brick
    
    # 2×N bricks
    "3003": "3003.dat",    # 2×2 brick
    "3002": "3002.dat",    # 2×3 brick
    "3001": "3001.dat",    # 2×4 brick
    "2456": "2456.dat",    # 2×6 brick
    "3007": "3007.dat",    # 2×8 brick
    "6111": "6111.dat",    # 2×10 brick
    
    # 1×N plates
    "3024": "3024.dat",    # 1×1 plate
    "3023": "3023.dat",    # 1×2 plate
    "3623": "3623.dat",    # 1×3 plate
    "3710": "3710.dat",    # 1×4 plate
    "3666": "3666.dat",    # 1×6 plate
    "3460": "3460.dat",    # 1×8 plate
    
    # 2×N plates
    "3022": "3022.dat",    # 2×2 plate
    "3021": "3021.dat",    # 2×3 plate
    "3020": "3020.dat",    # 2×4 plate
    "3795": "3795.dat",    # 2×6 plate
    "3034": "3034.dat",    # 2×8 plate
    "3832": "3832.dat",    # 2×10 plate
    
    # 4×N plates
    "3031": "3031.dat",    # 4×4 plate
    "3032": "3032.dat",    # 4×6 plate
    "3035": "3035.dat",    # 4×8 plate
    "3030": "3030.dat",    # 4×10 plate
    
    # 6×N plates
    "3958": "3958.dat",    # 6×6 plate
    "3036": "3036.dat",    # 6×8 plate
    "3033": "3033.dat",    # 6×10 plate
    
    # 8×N plates
    "41539": "41539.dat",  # 8×8 plate
    "92438": "92438.dat",  # 8×16 plate
    
    # Tiles
    "3070b": "3070b.dat",  # 1×1 tile
    "3069b": "3069b.dat",  # 1×2 tile
    "63864": "63864.dat",  # 1×3 tile
    "2431": "2431.dat",    # 1×4 tile
    "6636": "6636.dat",    # 1×6 tile
    
    # Slopes
    "54200": "54200.dat",  # 1×1×2/3 slope
    "3040": "3040.dat",    # 1×2 slope 45°
    "3665": "3665.dat",    # 2×1 slope 45°
    "3039": "3039.dat",    # 2×2 slope 45°
    "3660": "3660.dat",    # 2×2 slope 45° inverted
    "3676": "3676.dat",    # 2×2 slope 45° corner
    "3048": "3048.dat",    # 1×2 slope 33°
    "3684": "3684.dat",    # 2×2 slope 33°
    "3747": "3747.dat",    # 2×4 slope 33°
    
    # Curved slopes
    "93273": "93273.dat",  # 2×4 curved slope
    "11477": "11477.dat",  # 2×2 curved slope
    
    # Brackets
    "3659": "3659.dat",    # 1×1 bracket
    "44728": "44728.dat",  # 1×2 bracket
    "2436": "2436.dat",    # 1×2 bracket 45°
    
    # Modified bricks
    "3005pr": "3005.dat",  # 1×1 brick (use base part)
    "87087": "87087.dat",  # 1×1 brick with stud on side
    "4070": "4070.dat",    # 1×1 brick with headlight
    "2877": "2877.dat",    # 1×2 brick with grille
    
    # Round bricks/plates
    "3062b": "3062b.dat",  # 1×1 round brick
    "6141": "6141.dat",    # 1×1 round plate
    "4073": "4073.dat",    # 1×1 round plate
    "85861": "85861.dat",  # 2×2 round brick
    "4032": "4032.dat",    # 2×2 round plate
    
    # Cylinders
    "3062": "3062.dat",    # 1×1 round brick
    "3941": "3941.dat",    # 2×2 round brick
    
    # Cones
    "4589": "4589.dat",    # 1×1 cone
    "3942c": "3942c.dat",  # 2×2 cone
    
    # Technic bricks
    "3700": "3700.dat",    # 1×2 Technic brick
    "3701": "3701.dat",    # 1×4 Technic brick
    "3702": "3702.dat",    # 1×8 Technic brick
    "3703": "3703.dat",    # 1×16 Technic brick
    
    # Technic pins
    "3673": "3673.dat",    # Technic pin
    "6558": "6558.dat",    # Technic pin long
    "2780": "2780.dat",    # Technic pin with friction
    
    # Technic axles
    "3705": "3705.dat",    # Technic axle 4
    "32073": "32073.dat",  # Technic axle 5
    "3706": "3706.dat",    # Technic axle 6
    "44294": "44294.dat",  # Technic axle 7
    "3707": "3707.dat",    # Technic axle 8
    
    # Technic liftarms
    "32524": "32524.dat",  # 1×3 liftarm
    "32316": "32316.dat",  # 1×5 liftarm
    "32525": "32525.dat",  # 1×7 liftarm
    "40490": "40490.dat",  # 1×9 liftarm
    "32278": "32278.dat",  # 1×15 liftarm
    
    # Technic connectors
    "6536": "6536.dat",    # Technic axle/pin connector
    "32184": "32184.dat",  # Technic axle/pin connector perpendicular
    "32039": "32039.dat",  # Technic axle connector
    
    # Hinges
    "3937": "3937.dat",    # Hinge brick 1×2 base
    "3938": "3938.dat",    # Hinge brick 1×2 top
    "3831": "3831.dat",    # Hinge brick 1×4 base
    "3830": "3830.dat",    # Hinge brick 1×4 top
    
    # Panels
    "87552": "87552.dat",  # 1×2×2 panel
    "4864": "4864.dat",    # 1×2×2 panel
    "30413": "30413.dat",  # 1×4×3 panel
    
    # Windows/doors
    "60593": "60593.dat",  # 1×4×3 window
    "60596": "60596.dat",  # 1×2×2 window
    "3853": "3853.dat",    # 1×4×3 door frame
    
    # Wedges
    "41769": "41769.dat",  # 2×4 wedge left
    "41770": "41770.dat",  # 2×4 wedge right
    "50950": "50950.dat",  # 3×4 wedge
    
    # Arches
    "3307": "3307.dat",    # 1×4 arch
    "3308": "3308.dat",    # 1×6 arch
    "6182": "6182.dat",    # 1×8 arch
    "2339": "2339.dat",    # 1×4×2 arch
}


# ---------------------------------------------------------------------------
# Mapping Functions
# ---------------------------------------------------------------------------

def get_ldraw_filename(bricklink_id: str) -> str | None:
    """Get LDraw filename for a BrickLink part number.

    Parameters
    ----------
    bricklink_id : str
        BrickLink part number (e.g., "3001", "3005")

    Returns
    -------
    str or None
        LDraw filename (e.g., "3001.dat") or None if not found
    """
    # Direct lookup
    if bricklink_id in BRICKLINK_TO_LDRAW:
        return BRICKLINK_TO_LDRAW[bricklink_id]
    
    # Try without suffix (e.g., "3005a" → "3005")
    base_id = bricklink_id.rstrip("abcdefghijk")
    if base_id in BRICKLINK_TO_LDRAW:
        return BRICKLINK_TO_LDRAW[base_id]
    
    # Try adding .dat extension directly
    # Many parts use the same number
    return f"{bricklink_id}.dat"


def find_ldraw_file(bricklink_id: str, ldraw_parts_dir: Path) -> Path | None:
    """Find LDraw file for a BrickLink part number.

    Parameters
    ----------
    bricklink_id : str
        BrickLink part number
    ldraw_parts_dir : Path
        Path to LDraw parts directory

    Returns
    -------
    Path or None
        Path to LDraw .dat file, or None if not found
    """
    filename = get_ldraw_filename(bricklink_id)
    if not filename:
        return None
    
    filepath = ldraw_parts_dir / filename
    if filepath.exists():
        return filepath
    
    # Try lowercase
    filepath_lower = ldraw_parts_dir / filename.lower()
    if filepath_lower.exists():
        return filepath_lower
    
    # Try parts/s subdirectory (sub-parts)
    filepath_sub = ldraw_parts_dir / "s" / filename
    if filepath_sub.exists():
        return filepath_sub
    
    return None


def get_size_from_part_number(bricklink_id: str) -> tuple[tuple[int, int], int] | None:
    """Infer part size from BrickLink part number.

    This is a heuristic fallback when LDraw file is not available.

    Parameters
    ----------
    bricklink_id : str
        BrickLink part number

    Returns
    -------
    tuple[tuple[int, int], int] or None
        ((width, depth), height_plates) or None if unknown
    """
    # Known sizes from the mapping
    size_map = {
        # Bricks (height = 3 plates)
        "3005": ((1, 1), 3), "3004": ((1, 2), 3), "3622": ((1, 3), 3), "3010": ((1, 4), 3),
        "3003": ((2, 2), 3), "3002": ((2, 3), 3), "3001": ((2, 4), 3),
        
        # Plates (height = 1 plate)
        "3024": ((1, 1), 1), "3023": ((1, 2), 1), "3623": ((1, 3), 1), "3710": ((1, 4), 1),
        "3022": ((2, 2), 1), "3021": ((2, 3), 1), "3020": ((2, 4), 1),
        "3031": ((4, 4), 1), "3035": ((4, 8), 1),
        
        # Tiles (height = 1 plate)
        "3070b": ((1, 1), 1), "3069b": ((1, 2), 1), "2431": ((1, 4), 1),
        
        # Slopes (height = 3 plates)
        "3040": ((1, 2), 3), "3039": ((2, 2), 3),
    }
    
    return size_map.get(bricklink_id)


def add_mapping(bricklink_id: str, ldraw_filename: str):
    """Add a new BrickLink→LDraw mapping.

    Useful for extending the database at runtime.

    Parameters
    ----------
    bricklink_id : str
        BrickLink part number
    ldraw_filename : str
        LDraw filename
    """
    BRICKLINK_TO_LDRAW[bricklink_id] = ldraw_filename
    logger.info(f"Added mapping: {bricklink_id} → {ldraw_filename}")


def load_mappings_from_file(filepath: Path):
    """Load additional mappings from a CSV file.

    CSV format: bricklink_id,ldraw_filename

    Parameters
    ----------
    filepath : Path
        Path to CSV file with mappings
    """
    import csv
    
    if not filepath.exists():
        logger.warning(f"Mapping file not found: {filepath}")
        return
    
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # Skip header
        for row in reader:
            if len(row) >= 2:
                bricklink_id, ldraw_filename = row[0].strip(), row[1].strip()
                add_mapping(bricklink_id, ldraw_filename)
    
    logger.info(f"Loaded mappings from {filepath}")

