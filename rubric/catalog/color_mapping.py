"""BrickLink -> LDraw color ID translation (ingestion-time only).

The BrickLink marketplace and the LDraw file format use different color
numbering systems.  This module converts BrickLink color IDs to LDraw codes
**once at catalog-ingestion time** so that all downstream code uses a single
color ID system (LDraw codes) with no runtime conversion overhead.

After ingestion, ``PartDef.available_colors`` contains LDraw codes,
``Placement.color_id`` is an LDraw code, the palette\'s ``PaletteColor.ldraw_code``
is an LDraw code, and the LDraw exporter writes LDraw codes directly.
No BrickLink/LDraw conversion happens at solve / pack / export time.

Typical usage (ingestion only)::

    from rubric.catalog.color_mapping import translate_bl_set_to_ldraw

    # Called once when building PartDef from BrickLink CSV data
    ldraw_colors = translate_bl_set_to_ldraw(bl_part.available_color_ids)
    # -> frozenset of LDraw codes, stored as PartDef.available_colors

For debugging / manual lookup::

    from rubric.catalog.color_mapping import bl_to_ldraw, ldraw_to_bl

    ldraw_id = bl_to_ldraw(5)   # BrickLink Red -> LDraw 4
    bl_id    = ldraw_to_bl(4)   # LDraw 4 -> BrickLink Red (5)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BrickLink -> LDraw color mapping (163 entries)
# Primary source: color_mapping.json (BrickOwl cross-reference)
# Supplemented with additional mappings for expanded palette coverage
# ---------------------------------------------------------------------------

_BL_TO_LDRAW: dict[int, int] = {
    1: 15,      # White
    2: 19,      # Tan
    3: 14,      # Yellow
    4: 25,      # Orange
    5: 4,       # Red
    6: 2,       # Green
    7: 1,       # Blue
    8: 6,       # Brown
    9: 7,       # Light Gray
    10: 8,      # Dark Gray
    11: 0,      # Black
    12: 47,     # Trans-Clear
    13: 40,     # Trans-Brown
    14: 33,     # Trans-Dark Blue
    15: 41,     # Trans-Light Blue
    16: 42,     # Trans-Neon Green
    17: 36,     # Trans-Red
    18: 57,     # Trans-Neon Orange
    19: 46,     # Trans-Yellow
    20: 34,     # Trans-Green
    21: 334,    # Chrome Gold
    22: 383,    # Chrome Silver
    23: 13,     # Pink
    24: 22,     # Purple
    25: 12,     # Salmon
    26: 100,    # Light Salmon
    27: 216,    # Rust
    28: 92,     # Nougat
    29: 142,    # Glitter Trans-Clear
    31: 31,     # Lavender
    32: 125,    # Light Orange
    33: 18,     # Light Yellow
    34: 27,     # Lime
    35: 120,    # Light Lime
    36: 10,     # Bright Green
    37: 74,     # Medium Green
    38: 17,     # Light Green
    39: 3,      # Dark Turquoise
    40: 11,     # Light Turquoise
    41: 118,    # Aqua
    42: 73,     # Medium Blue
    43: 110,    # Violet
    44: 20,     # Light Violet
    46: 21,     # Glow In Dark Opaque
    47: 5,      # Dark Pink
    48: 378,    # Sand Green
    49: 503,    # Very Light Gray
    50: 45,     # Trans-Dark Pink
    51: 37,     # Trans-Purple
    54: 373,    # Sand Purple
    55: 379,    # Sand Blue
    56: 77,     # Rose Pink
    58: 335,    # Sand Red
    59: 320,    # Dark Red
    60: 79,     # Milky White
    61: 142,    # Pearl Light Gold
    62: 9,      # Light Blue
    63: 272,    # Dark Blue
    64: 288,    # Dark Green / Earth Green
    65: 82,     # Metallic Gold
    66: 135,    # Pearl Light Gray
    67: 80,     # Metallic Silver
    68: 484,    # Dark Orange
    69: 28,     # Dark Tan
    70: 81,     # Metallic Green
    71: 26,     # Magenta
    72: 313,    # Maersk Blue
    73: 112,    # Medium Violet
    74: 143,    # Trans-Medium Blue
    76: 115,    # Medium Lime
    77: 148,    # Pearl Dark Gray
    78: 137,    # Pearl Sand Blue
    80: 288,    # Dark Green
    81: 178,    # Flat Dark Gold
    82: 326,    # Trans-Bright Green
    84: 134,    # Copper
    85: 72,     # Dark Bluish Gray
    86: 71,     # Light Bluish Gray
    87: 232,    # Sky Blue
    88: 70,     # Reddish Brown
    89: 85,     # Dark Purple
    90: 78,     # Light Nougat
    91: 86,     # Light Brown
    92: 86,     # Medium Nougat / Flesh
    93: 69,     # Light Purple
    94: 351,    # Medium Dark Pink
    95: 179,    # Flat Silver
    96: 68,     # Very Light Orange
    97: 112,    # Royal Blue
    98: 182,    # Trans-Orange
    99: 151,    # Very Light Bluish Gray
    100: 79,    # Glitter Trans-Dark Pink
    101: 80,    # Glitter Trans-Clear Opal
    102: 226,   # Bright Light Blue
    103: 226,   # Bright Light Yellow
    104: 29,    # Bright Pink
    105: 212,   # Bright Light Blue
    106: 27,    # Trans-Clear / Trans-Bright Orange
    107: 230,   # Trans-Pink
    108: 35,    # Trans-Bright Green
    109: 320,   # Dark Azure
    110: 191,   # Bright Light Orange
    112: 73,    # Medium Blue
    113: 295,   # Pearl Sand Purple
    114: 83,    # Pearl White
    115: 297,   # Pearl Gold
    116: 90,    # Light Aqua / Aqua
    117: 35,    # Trans-Purple / Glitter Trans-Purple
    118: 294,   # Glow In Dark Trans
    119: 29,    # Pearl Very Light Gray
    120: 308,   # Dark Brown
    121: 54,    # Trans-Neon Yellow
    122: 64,    # Chrome Black
    150: 84,    # Medium Nougat
    151: 133,   # Speckle Black-Gold
    152: 323,   # Light Aqua
    153: 321,   # Dark Azure
    154: 31,    # Lavender (154)
    155: 326,   # Olive Green
    156: 322,   # Medium Azure
    157: 30,    # Medium Lavender
    158: 158,   # Yellowish Green
    159: 1000,  # Glow In Dark White
    160: 86,    # Medium Nougat
    161: 1066,  # Dark Yellow
    162: 182,   # Trans-Orange
    163: 232,   # Sky Blue / Medium Azure
    164: 90,    # Light Aqua
    165: 326,   # Trans-Bright Green
    166: 166,   # Neon Green
    167: 1136,  # Reddish Orange
    168: 1138,  # Umber
    169: 1137,  # Sienna
    172: 1091,  # Warm Yellowish Orange
    174: 1147,  # Blue Violet
    175: 1146,  # Warm Pink
    220: 353,   # Coral
    221: 1058,  # Trans-Light Green
    222: 1052,  # Glitter Trans-Orange
    223: 1053,  # Satin Trans-Light Blue
    224: 1054,  # Satin Trans-Dark Pink
    225: 1067,  # Dark Nougat
    226: 1057,  # Trans-Light Bright Green
    227: 1007,  # Clikits Lavender
    228: 1055,  # Satin Trans-Clear
    229: 1056,  # Satin Trans-Brown
    230: 1059,  # Satin Trans-Purple
    231: 1068,  # Dark Salmon
    232: 1061,  # Satin Trans-Dark Blue
    233: 1060,  # Satin Trans-Bright Green
    234: 44,    # Trans-Medium Purple
    235: 189,   # Reddish Gold
    236: 1062,  # Neon Yellow
    237: 1083,  # Bionicle Copper
    238: 1084,  # Bionicle Gold
    240: 370,   # Medium Brown
    241: 217,   # Medium Tan
    244: 1073,  # Pearl Black
    246: 246,   # Light Lilac
    247: 247,   # Little Robots Blue
    250: 1092,  # Metallic Copper
    251: 39,    # Trans-Black (standard LDraw code)
    253: 1071,  # Pearl Green
}


def bl_to_ldraw(bl_color_id: int) -> int | None:
    """Convert a single BrickLink color ID to its LDraw code.

    Returns None if the mapping is unknown.
    """
    return _BL_TO_LDRAW.get(bl_color_id)


def ldraw_to_bl(ldraw_code: int) -> int | None:
    """Convert a single LDraw color code to its BrickLink ID.

    If multiple BrickLink IDs map to the same LDraw code, the first
    (lowest) BrickLink ID is returned.
    """
    for bl, ld in sorted(_BL_TO_LDRAW.items()):
        if ld == ldraw_code:
            return bl
    return None


def translate_bl_set_to_ldraw(
    bl_color_ids: frozenset[int] | set[int],
) -> frozenset[int]:
    """Convert a set of BrickLink color IDs to LDraw codes.

    Unknown BrickLink IDs are silently dropped.

    Parameters
    ----------
    bl_color_ids : frozenset[int] | set[int]
        BrickLink color IDs (e.g. from CSV scrape)

    Returns
    -------
    frozenset[int]
        LDraw color codes
    """
    result: set[int] = set()
    for bl_id in bl_color_ids:
        ld = _BL_TO_LDRAW.get(bl_id)
        if ld is not None:
            result.add(ld)
    return frozenset(result)


def translate_ldraw_set_to_bl(
    ldraw_codes: frozenset[int] | set[int],
) -> frozenset[int]:
    """Convert a set of LDraw codes to BrickLink IDs.

    Unknown LDraw codes are silently dropped.
    """
    result: set[int] = set()
    for ld in ldraw_codes:
        bl = ldraw_to_bl(ld)
        if bl is not None:
            result.add(bl)
    return frozenset(result)


@dataclass
class ColorMapper:
    """BrickLink -> LDraw color translation utility class.

    Primarily used during data ingestion to normalize color IDs.
    At runtime, all code uses LDraw codes directly.

    Attributes
    ----------
    bl_to_ldraw : dict[int, int]
        Mapping from BrickLink color IDs to LDraw codes.
    ldraw_to_bl : dict[int, int]
        Reverse mapping from LDraw codes to BrickLink IDs.
    part_colors : dict[str, frozenset[int]]
        Part number -> available LDraw color codes.
    """
    bl_to_ldraw: dict[int, int] = field(default_factory=lambda: dict(_BL_TO_LDRAW))
    ldraw_to_bl: dict[int, int] = field(default_factory=dict)
    part_colors: dict[str, frozenset[int]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.ldraw_to_bl:
            self.ldraw_to_bl = {}
            for bl, ld in sorted(self.bl_to_ldraw.items()):
                if ld not in self.ldraw_to_bl:
                    self.ldraw_to_bl[ld] = bl

    def translate_color(self, bl_color_id: int) -> int | None:
        """Convert BrickLink color ID to LDraw code."""
        return self.bl_to_ldraw.get(bl_color_id)

    def translate_set(self, bl_ids: frozenset[int] | set[int]) -> frozenset[int]:
        """Convert a set of BrickLink IDs to LDraw codes."""
        return translate_bl_set_to_ldraw(bl_ids)

    @classmethod
    def from_json(cls, path: str | Path) -> "ColorMapper":
        """Load color mapping from JSON file."""
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        bl_to_ld = {}
        for entry in data.get("mappings", []):
            bl_id = entry.get("bricklink_id")
            ld_code = entry.get("ldraw_code")
            if bl_id is not None and ld_code is not None:
                bl_to_ld[int(bl_id)] = int(ld_code)

        return cls(bl_to_ldraw=bl_to_ld)
