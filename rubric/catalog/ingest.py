"""BrickLink data ingestion and catalog compilation.

**Phase 1-2 (TDD)**: Ingests BrickLink CSV data, builds PartDef objects with
geometry, interfaces, capabilities, and scoring.  Compiles into a
CompiledCatalog for solver consumption.

Color Convention
----------------
BrickLink CSV files provide color IDs in the BrickLink numbering system.
At ingestion time we convert them to LDraw color codes using
``translate_bl_set_to_ldraw`` so that ``PartDef.available_colors`` always
contains LDraw codes.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rubric.catalog.catalog import (
    PartDef,
    PartGeometry,
    PartInterfaces,
    PartCapabilities,
    PartScoring,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BrickLink data structures
# ---------------------------------------------------------------------------

@dataclass
class BrickLinkPart:
    """Raw part data scraped from BrickLink."""
    part_no: str
    part_name: str
    part_url: str = ""
    image_url: str = ""
    available_color_ids: frozenset[int] = field(default_factory=frozenset)
    category_id: int = 0
    category_name: str = ""


@dataclass
class CompiledCatalog:
    """Complete compiled catalog from BrickLink ingestion."""
    parts: dict[str, PartDef] = field(default_factory=dict)
    by_category: dict[int, list] = field(default_factory=dict)
    by_capability: dict[str, list] = field(default_factory=dict)
    by_size: dict[str, list] = field(default_factory=dict)
    colors: dict[int, str] = field(default_factory=dict)
    color_rgb: dict[int, tuple[int, int, int]] | None = None
    version: str = ""
    build_date: str = ""
    source_categories: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Size / type inference heuristics
# ---------------------------------------------------------------------------

# Well-known BrickLink part numbers -> (size_studs, height_plates)
_KNOWN_SIZES: dict[str, tuple[tuple[int, int], int]] = {
    # -- Bricks (height = 3 plates) --
    "3005": ((1, 1), 3), "3004": ((1, 2), 3), "3622": ((1, 3), 3),
    "3010": ((1, 4), 3), "3009": ((1, 6), 3), "3008": ((1, 8), 3),
    "6111": ((1, 10), 3), "6112": ((1, 12), 3), "2465": ((1, 16), 3),
    "3003": ((2, 2), 3), "3002": ((2, 3), 3), "3001": ((2, 4), 3),
    "2456": ((2, 6), 3), "3007": ((2, 8), 3), "3006": ((2, 10), 3),
    "2357": ((2, 2), 6), "14716": ((1, 2), 6),
    "2453": ((1, 1), 15), "2453a": ((1, 1), 15), "2453b": ((1, 1), 15),
    "3245b": ((1, 2), 6), "3245c": ((1, 2), 6), "3065": ((1, 2), 6),
    "2454": ((1, 2), 15), "3755": ((1, 3), 6), "772": ((1, 2), 6),
    "22886": ((1, 3), 3), "3066": ((1, 4), 6), "49311": ((1, 2), 3),
    "3067": ((2, 2), 6),
    # -- Brick, Modified (cat 7) --
    "4070": ((1, 1), 3), "87087": ((1, 1), 3), "3963": ((2, 2), 3),
    "2921": ((1, 1), 3), "60476": ((1, 2), 3), "60475b": ((1, 2), 3),
    "30414": ((1, 4), 3), "30237": ((1, 2), 3), "52107": ((1, 2), 3),
    "98283": ((1, 2), 3), "11211": ((1, 2), 3), "22885": ((1, 2), 3),
    "2877": ((1, 2), 3), "32952": ((2, 2), 3), "90258": ((1, 2), 3),
    "32064": ((1, 2), 3),
    # -- Brick, Round (cat 8) --
    "3062b": ((1, 1), 3), "3062": ((1, 1), 3), "3941": ((2, 2), 3),
    "6143": ((2, 2), 3), "85861": ((2, 2), 3), "6222": ((4, 4), 3),
    "87081": ((2, 2), 6), "18674": ((1, 1), 3),
    # -- Plates (height = 1 plate) --
    "3024": ((1, 1), 1), "3023": ((1, 2), 1), "3623": ((1, 3), 1),
    "3710": ((1, 4), 1), "3666": ((1, 6), 1), "3460": ((1, 8), 1),
    "4477": ((1, 10), 1), "60479": ((1, 12), 1),
    "3022": ((2, 2), 1), "3021": ((2, 3), 1), "3020": ((2, 4), 1),
    "3795": ((2, 6), 1), "3034": ((2, 8), 1), "3832": ((2, 10), 1),
    "2445": ((2, 12), 1), "91988": ((2, 14), 1), "4282": ((2, 16), 1),
    "3031": ((4, 4), 1), "3032": ((4, 6), 1), "3035": ((4, 8), 1),
    "3030": ((4, 10), 1), "3029": ((4, 12), 1),
    "3958": ((6, 6), 1), "3036": ((6, 8), 1), "3033": ((6, 10), 1),
    "3028": ((6, 12), 1), "3026": ((6, 16), 1), "3027": ((6, 24), 1),
    "41539": ((8, 8), 1), "728": ((8, 11), 1), "92438": ((8, 16), 1),
    "11212": ((3, 3), 1), "2639": ((2, 2), 1), "78329": ((1, 2), 1),
    # -- Plate, Modified (cat 27) --
    "2540": ((1, 2), 1), "48336": ((1, 2), 1), "63868": ((1, 2), 1),
    "3794": ((1, 2), 1), "15573": ((1, 2), 1), "2420": ((2, 2), 1),
    "26601": ((2, 2), 1), "87580": ((2, 2), 1), "2476": ((2, 2), 1),
    # -- Plate, Round (cat 28) --
    "6141": ((1, 1), 1), "4073": ((1, 1), 1), "4032": ((2, 2), 1),
    "6003": ((4, 4), 1), "60474": ((4, 4), 1), "11213": ((3, 3), 1),
    # -- Tiles (height = 1 plate) --
    "3070": ((1, 1), 1), "3070a": ((1, 1), 1), "3070b": ((1, 1), 1),
    "3069": ((1, 2), 1), "3069a": ((1, 2), 1), "3069b": ((1, 2), 1),
    "63864": ((1, 3), 1), "2431": ((1, 4), 1), "6636": ((1, 6), 1),
    "4162": ((1, 8), 1),
    "3068": ((2, 2), 1), "3068a": ((2, 2), 1), "3068b": ((2, 2), 1),
    "26603": ((2, 3), 1), "87079": ((2, 4), 1), "69729": ((2, 6), 1),
    "6934a": ((3, 6), 1), "14719": ((2, 2), 1),
    # -- Tile, Modified (cat 38) --
    "2555": ((1, 1), 1), "15712": ((1, 1), 1), "2412b": ((1, 2), 1),
    # -- Tile, Round (cat 117) --
    "98138": ((1, 1), 1), "14769": ((2, 2), 1), "6177": ((4, 4), 1),
    # -- Slopes (cat 31) --
    "54200": ((1, 1), 1), "85984": ((1, 2), 1),
    "3040": ((1, 2), 3), "3665": ((1, 2), 3), "3039": ((2, 2), 3),
    "3038": ((2, 3), 3), "3037": ((2, 4), 3), "3298": ((2, 3), 3),
    "3678": ((2, 2), 3), "3684": ((1, 2), 3), "60481": ((2, 1), 3),
    "3048": ((1, 2), 3), "4460": ((2, 1), 3), "4286": ((3, 1), 3),
    "4287": ((3, 1), 3), "3044": ((1, 3), 3), "3676": ((2, 2), 3),
    "3675": ((2, 2), 3), "3049": ((2, 1), 3), "3046": ((4, 2), 3),
    "4515": ((6, 1), 3), "4569": ((4, 1), 3), "5654": ((6, 1), 3),
    "30363": ((2, 1), 3), "60477": ((4, 1), 3),
    "75539": ((2, 1), 3), "5404": ((2, 1), 3),
    # -- Slope, Curved (cat 438) --
    "11477": ((2, 1), 3), "15068": ((2, 2), 3), "93273": ((4, 1), 3),
    "61678": ((4, 1), 3), "24201": ((2, 1), 3), "3063": ((2, 1), 3),
    "50950": ((3, 1), 3), "6091": ((4, 2), 3), "24116": ((3, 2), 3),
    "98223": ((4, 1), 3), "88930": ((2, 4), 3), "93606": ((4, 2), 3),
    # -- Slope, Inverted (cat 32) --
    "3660": ((2, 2), 3), "4871": ((2, 4), 3), "3747": ((2, 3), 3),
    "2341": ((2, 2), 3), "3747b": ((2, 3), 3), "3287": ((3, 1), 3),
    "60219": ((4, 1), 3),
    # -- Wedges (cat 42) --
    "41769": ((2, 4), 3), "41770": ((2, 4), 3), "43720": ((2, 4), 3),
    "43721": ((2, 4), 3), "29120": ((2, 1), 3), "29119": ((2, 1), 3),
    "6564": ((2, 3), 3), "6565": ((2, 3), 3), "13548": ((3, 2), 3),
    "78886": ((2, 1), 3), "5095": ((2, 4), 3),
    # -- Wedge, Plate (cat 583) --
    "24307": ((2, 3), 1), "24299": ((2, 3), 1), "51739": ((2, 4), 1),
    "51740": ((2, 4), 1), "22391": ((2, 6), 1), "22390": ((2, 6), 1),
    "36753": ((1, 2), 1), "36754": ((1, 2), 1),
    # -- Arches (cat 6) --
    "3659": ((2, 2), 3), "6182": ((1, 8), 3), "3307": ((1, 4), 3),
    "3308": ((1, 6), 3), "2339": ((1, 4), 6), "6183": ((1, 8), 6),
    "15254": ((1, 6), 6), "92950": ((1, 6), 3),
    # -- Panels (cat 91) --
    "87552": ((1, 2), 6), "4864": ((1, 2), 6), "4865": ((1, 2), 9),
    "4865b": ((1, 2), 9), "30413": ((1, 4), 9), "60581": ((1, 4), 9),
    "6231": ((1, 1), 6), "23969": ((2, 1), 6), "93095": ((1, 2), 6),
    # -- Brackets (cat 4) --
    "99781": ((1, 2), 2), "36841": ((1, 1), 2), "44728": ((1, 2), 3),
    "3956": ((2, 2), 3), "2436": ((1, 2), 3), "73825": ((1, 1), 2),
    "28802": ((1, 2), 2),
    # -- Hinges (cat 22) --
    "3937": ((1, 2), 3), "3938": ((1, 2), 3), "3831": ((1, 4), 3),
    "3830": ((1, 4), 3), "44301": ((1, 2), 1), "44302": ((1, 2), 1),
    "2429": ((1, 4), 1), "2430": ((1, 4), 1), "73983": ((1, 2), 3),
    "30383": ((1, 2), 1),
    # -- Support (cat 105) --
    "93274": ((1, 2), 3),
    # -- Turntable (cat 40) --
    "3679": ((2, 2), 1), "3680": ((2, 2), 1), "61485": ((4, 4), 1),
    "3403c01": ((4, 4), 1),
    # -- Cone (cat 21) --
    "4589": ((1, 1), 3), "3942c": ((2, 2), 6), "3943": ((4, 4), 12),
    "47408": ((4, 4), 9),
    # -- Cylinder (cat 11) --
    "87926": ((2, 2), 6), "62462": ((1, 1), 6),
    # -- Dish (cat 116) --
    "6256": ((2, 2), 1), "43898": ((3, 3), 1), "3960": ((4, 4), 1),
    "44375": ((6, 6), 1),
    # -- Bar (cat 46) --
    "30374": ((1, 1), 1), "87994": ((1, 1), 1), "63965": ((1, 1), 1),
    # -- Antenna (cat 1) --
    "3957": ((1, 1), 1), "2569": ((1, 1), 1),
    # -- Technic, Brick (cat 135) --
    "3700": ((1, 2), 3), "3701": ((1, 4), 3), "3702": ((1, 8), 3),
    "3703": ((1, 16), 3),
    # -- Technic, Connector (cat 133) --
    "6536": ((1, 1), 1), "32184": ((1, 1), 1), "32039": ((1, 1), 1),
    # -- Technic, Pin (cat 139) --
    "3673": ((1, 1), 1), "6558": ((1, 1), 1), "2780": ((1, 1), 1),
    # -- Technic, Axle (cat 134) --
    "3705": ((1, 1), 1), "32073": ((1, 1), 1), "3706": ((1, 1), 1),
    "44294": ((1, 1), 1), "3707": ((1, 1), 1),
    # -- Technic, Liftarm (cat 137) --
    "32524": ((1, 3), 3), "32316": ((1, 5), 3), "32525": ((1, 7), 3),
    "40490": ((1, 9), 3), "32278": ((1, 15), 3),

    # ── Additional Brick variants (cat 5) ──
    "3754": ((1, 3), 3), "2356": ((4, 6), 3), "44237": ((2, 6), 3),
    "2357a": ((2, 2), 6),
    # ── Additional Brick, Modified (cat 7) ──
    "20310": ((1, 1), 3), "15411": ((1, 1), 3), "26604": ((1, 2), 3),
    "92593": ((1, 4), 3), "99563": ((1, 2), 3), "92280": ((1, 2), 3),
    "2921a": ((1, 1), 3), "2921b": ((1, 1), 3), "4733": ((1, 1), 3),
    "87620": ((2, 2), 3), "47457": ((2, 2), 3), "47456": ((2, 2), 3),
    "22888": ((1, 2), 3), "92946": ((1, 1), 3), "47458": ((2, 2), 3),
    "3245a": ((1, 2), 6), "3245": ((1, 2), 6), "30000": ((2, 2), 3),
    "30237a": ((1, 2), 3), "30237b": ((1, 2), 3), "30414a": ((1, 4), 3),
    "60475": ((1, 2), 3), "60475a": ((1, 2), 3),
    "60476a": ((1, 2), 3), "60476b": ((1, 2), 3),
    "52107a": ((1, 2), 3),
    # ── Additional Brick, Round (cat 8) ──
    "3062a": ((1, 1), 3), "3062old": ((1, 1), 3), "20952": ((2, 2), 6),
    "3941old": ((2, 2), 3), "92410": ((2, 2), 6), "43337": ((2, 2), 6),
    "30361": ((2, 2), 3), "30367": ((2, 2), 3), "15969": ((1, 1), 3),
    "18674a": ((1, 1), 3), "18674b": ((1, 1), 3),
    "553": ((1, 1), 3), "553a": ((1, 1), 3), "553b": ((1, 1), 3),
    "3942a": ((2, 2), 6), "3942b": ((2, 2), 6), "3942": ((2, 2), 6),
    "6143a": ((2, 2), 3), "6143b": ((2, 2), 3),
    "98100": ((1, 1), 3), "3899": ((1, 1), 3),
    "41531": ((4, 4), 3), "18980": ((4, 4), 3),
    "87926a": ((2, 2), 6), "87926b": ((2, 2), 6),
    # ── Additional Plate variants (cat 26) ──
    "3023old": ((1, 2), 1), "3023old2": ((1, 2), 1), "3034old": ((2, 8), 1),
    "3028old": ((6, 12), 1), "3026old": ((6, 16), 1), "3022old": ((2, 2), 1),
    "3021old": ((2, 3), 1), "3020old": ((2, 4), 1),
    # ── Additional Plate, Modified (cat 27) ──
    "4085": ((1, 1), 1), "4081": ((1, 1), 1),
    "4085a": ((1, 1), 1), "4085b": ((1, 1), 1),
    "4085c": ((1, 1), 1), "4085d": ((1, 1), 1),
    "4081a": ((1, 1), 1), "4081b": ((1, 1), 1),
    "60470": ((1, 2), 1), "60470a": ((1, 2), 1), "60470b": ((1, 2), 1),
    "48336a": ((1, 2), 1), "48336b": ((1, 2), 1),
    "14417": ((1, 2), 1), "3839": ((1, 2), 1),
    "3839a": ((1, 2), 1), "3839b": ((1, 2), 1),
    "2445a": ((2, 12), 1), "2445b": ((2, 12), 1),
    "26022": ((1, 1), 1), "26047": ((1, 1), 1),
    "61409": ((1, 2), 1), "32028": ((1, 2), 1),
    "92582": ((2, 2), 1), "41682": ((2, 2), 1),
    "3176": ((2, 3), 1), "30357": ((2, 3), 1),
    "2444": ((2, 2), 1), "10247": ((2, 2), 1),
    "99206": ((2, 2), 1), "27925": ((2, 2), 1),
    "78258": ((2, 2), 1), "78257": ((2, 2), 1),
    # ── Additional Plate, Round (cat 28) ──
    "3661": ((1, 1), 1), "85861a": ((2, 2), 1),
    "4032a": ((2, 2), 1), "4032b": ((2, 2), 1),
    "6003a": ((4, 4), 1), "60474a": ((4, 4), 1),
    "11213a": ((3, 3), 1), "11213b": ((3, 3), 1),
    "6141a": ((1, 1), 1), "4073a": ((1, 1), 1),
    "61252": ((2, 2), 1), "18646": ((1, 1), 1),
    "34823": ((2, 2), 1), "79850": ((2, 2), 1), "56891": ((2, 2), 1),
    # ── Additional Tile (cat 37) ──
    "1751": ((1, 1), 1), "6881": ((6, 6), 1), "10202": ((6, 16), 1),
    "4150": ((2, 2), 1), "4150a": ((2, 2), 1), "4150b": ((2, 2), 1),
    "69729a": ((2, 6), 1),
    # ── Additional Tile, Modified (cat 38) ──
    "93794": ((1, 1), 1), "35463": ((1, 2), 1), "35649": ((1, 2), 1),
    "27263": ((2, 2), 1), "90498": ((1, 1), 1),
    # ── Additional Tile, Round (cat 117) ──
    "24246": ((1, 1), 1), "39739": ((1, 1), 1), "25269": ((1, 1), 1),
    "98138a": ((1, 1), 1), "98138b": ((1, 1), 1),
    "14769a": ((2, 2), 1), "14769b": ((2, 2), 1),
    "6177a": ((4, 4), 1), "6177b": ((4, 4), 1), "35480": ((2, 2), 1),
    # ── Additional Slope variants (cat 31) ──
    "3040a": ((1, 2), 3), "3040b": ((1, 2), 3),
    "3665a": ((1, 2), 3), "3665b": ((1, 2), 3),
    "3039a": ((2, 2), 3), "3039b": ((2, 2), 3),
    "3037a": ((2, 4), 3), "3037b": ((2, 4), 3),
    "3038a": ((2, 3), 3), "3038b": ((2, 3), 3),
    "3678a": ((2, 2), 3), "3678b": ((2, 2), 3),
    "3684a": ((1, 2), 3), "3684b": ((1, 2), 3),
    "3048a": ((1, 2), 3), "3048b": ((1, 2), 3),
    "3044a": ((1, 3), 3), "3044b": ((1, 3), 3),
    "60481a": ((2, 1), 3), "60481b": ((2, 1), 3),
    "4460a": ((2, 1), 3), "4460b": ((2, 1), 3),
    "4286a": ((3, 1), 3), "4287a": ((3, 1), 3),
    "3298a": ((2, 3), 3), "3298b": ((2, 3), 3),
    "3676a": ((2, 2), 3), "3675a": ((2, 2), 3),
    "3049a": ((2, 1), 3), "3049b": ((2, 1), 3),
    "3046a": ((4, 2), 3), "4515a": ((6, 1), 3), "4569a": ((4, 1), 3),
    "85984a": ((1, 2), 1), "85984b": ((1, 2), 1),
    "28192": ((1, 3), 3),
    # ── Additional Slope, Curved (cat 438) ──
    "11477a": ((2, 1), 3), "11477b": ((2, 1), 3),
    "15068a": ((2, 2), 3), "15068b": ((2, 2), 3),
    "93273a": ((4, 1), 3), "93273b": ((4, 1), 3),
    "50950a": ((3, 1), 3), "50950b": ((3, 1), 3),
    "24201a": ((2, 1), 3), "24201b": ((2, 1), 3),
    "88930a": ((2, 4), 3), "88930b": ((2, 4), 3),
    "5091": ((4, 1), 3), "5092": ((4, 1), 3),
    "93606a": ((4, 2), 3), "93606b": ((4, 2), 3),
    "24116a": ((3, 2), 3), "24116b": ((3, 2), 3),
    "6091a": ((4, 2), 3), "6091b": ((4, 2), 3),
    "1871": ((4, 1), 3), "5848": ((4, 1), 3),
    "7126": ((4, 1), 3), "61678a": ((4, 1), 3),
    # ── Additional Slope, Inverted (cat 32) ──
    "3660a": ((2, 2), 3), "3660b": ((2, 2), 3),
    "4871a": ((2, 4), 3), "4871b": ((2, 4), 3),
    "3747a": ((2, 3), 3), "2341a": ((2, 2), 3),
    "3287a": ((3, 1), 3), "60219a": ((4, 1), 3),
    "4089": ((2, 2), 3), "2752": ((2, 2), 3),
    "2449": ((2, 1), 3), "13770": ((2, 1), 3), "30283": ((2, 1), 3),
    # ── Additional Wedge (cat 42) ──
    "41769a": ((2, 4), 3), "41770a": ((2, 4), 3),
    "43720a": ((2, 4), 3), "43721a": ((2, 4), 3),
    "5093": ((2, 4), 3), "5094": ((2, 4), 3),
    "47759": ((2, 4), 3), "47758": ((2, 4), 3),
    "66956": ((2, 4), 3), "66955": ((2, 4), 3),
    "29120a": ((2, 1), 3), "29119a": ((2, 1), 3),
    "6564a": ((2, 3), 3), "6565a": ((2, 3), 3),
    # ── Additional Wedge, Plate (cat 583) ──
    "24307a": ((2, 3), 1), "24299a": ((2, 3), 1),
    "51739a": ((2, 4), 1), "51740a": ((2, 4), 1),
    "22391a": ((2, 6), 1), "22390a": ((2, 6), 1),
    "27928": ((2, 4), 1), "43723": ((2, 4), 1), "43722": ((2, 4), 1),
    "43724": ((2, 3), 1), "43725": ((2, 3), 1),
    "65429": ((2, 4), 1), "65426": ((2, 4), 1),
    # ── Additional Arch (cat 6) ──
    "3659a": ((2, 2), 3), "6182a": ((1, 8), 3),
    "3307a": ((1, 4), 3), "3308a": ((1, 6), 3),
    "2339a": ((1, 4), 6), "6183a": ((1, 8), 6),
    "15254a": ((1, 6), 6), "92950a": ((1, 6), 3),
    "38585": ((1, 4), 3), "78666": ((1, 6), 3), "38583": ((1, 6), 3),
    "10048": ((1, 2), 3), "12939": ((1, 2), 3),
    "14395": ((1, 6), 3), "18653": ((1, 6), 3), "16577": ((1, 5), 3),
    # ── Additional Panel (cat 91) ──
    "4864a": ((1, 2), 6), "4864b": ((1, 2), 6),
    "2362": ((1, 2), 6), "2362a": ((1, 2), 6), "2362b": ((1, 2), 6),
    "60581a": ((1, 4), 9), "60581b": ((1, 4), 9),
    "4865a": ((1, 2), 9), "30413a": ((1, 4), 9),
    "87552a": ((1, 2), 6), "87552b": ((1, 2), 6),
    "6231a": ((1, 1), 6), "23969a": ((2, 1), 6),
    "44570": ((2, 4), 6), "44572": ((2, 4), 6),
    "2466": ((3, 1), 6), "60602": ((1, 2), 6),
    # ── Additional Bracket (cat 4) ──
    "99781a": ((1, 2), 2), "99781b": ((1, 2), 2),
    "36841a": ((1, 1), 2), "36841b": ((1, 1), 2),
    "44728a": ((1, 2), 3), "44728b": ((1, 2), 3),
    "3956a": ((2, 2), 3), "3956b": ((2, 2), 3),
    "2436a": ((1, 2), 3), "2436b": ((1, 2), 3),
    "73825a": ((1, 1), 2), "73825b": ((1, 1), 2),
    "28802a": ((1, 2), 2), "28802b": ((1, 2), 2),
    "79389": ((1, 2), 2), "36840": ((1, 2), 2),
    "99780": ((1, 2), 2), "99780a": ((1, 2), 2),
    # ── Additional Hinge (cat 22) ──
    "3937a": ((1, 2), 3), "3938a": ((1, 2), 3),
    "3831a": ((1, 4), 3), "3830a": ((1, 4), 3),
    "44301a": ((1, 2), 1), "44302a": ((1, 2), 1),
    "44301b": ((1, 2), 1), "44302b": ((1, 2), 1),
    "73983a": ((1, 2), 3), "73983b": ((1, 2), 3),
    "2429c01": ((1, 4), 1), "2430c01": ((1, 4), 1),
    # ── Additional Dish (cat 116) ──
    "4740": ((2, 2), 1), "4740a": ((2, 2), 1), "4740b": ((2, 2), 1),
    "30210": ((4, 4), 1), "30210a": ((4, 4), 1),
    "43898a": ((3, 3), 1), "43898b": ((3, 3), 1),
    "3960a": ((4, 4), 1), "3960b": ((4, 4), 1),
    # ── Additional Cone (cat 21) ──
    "33492": ((2, 2), 3), "85975": ((2, 2), 3),
    "11610": ((1, 1), 3), "4589a": ((1, 1), 3), "4589b": ((1, 1), 3),
    "3942c01": ((2, 2), 6), "47408a": ((4, 4), 9), "47408b": ((4, 4), 9),
    "3943a": ((4, 4), 12), "3943b": ((4, 4), 12),
    # ── Additional Cylinder (cat 11) ──
    "87617": ((2, 2), 6), "30360": ((4, 4), 12), "93168": ((2, 2), 6),
    "62462a": ((1, 1), 6), "62462b": ((1, 1), 6),
    "6218": ((4, 4), 12), "30562": ((1, 1), 6),
    # ── Additional Technic, Brick (cat 135) ──
    "3700a": ((1, 2), 3), "3701a": ((1, 4), 3),
    "3702a": ((1, 8), 3), "3703a": ((1, 16), 3),
    "6541": ((1, 1), 3), "32000": ((1, 2), 3),
    "32064a": ((1, 2), 3), "32064b": ((1, 2), 3), "32064c": ((1, 2), 3),
    "3894": ((1, 6), 3), "2730": ((1, 10), 3), "2731": ((1, 12), 3),
    # ── Additional Technic, Liftarm (cat 137) ──
    "18654": ((1, 1), 3), "43857": ((1, 2), 3), "60483": ((1, 2), 3),
    "32523": ((1, 3), 3), "32524a": ((1, 3), 3), "32316a": ((1, 5), 3),
    "32525a": ((1, 7), 3), "40490a": ((1, 9), 3), "32278a": ((1, 15), 3),
    "41677": ((1, 2), 3), "41678": ((1, 2), 3),
    "60484": ((1, 3), 3), "60485": ((1, 7), 3), "32526": ((1, 3), 3),
    # ── Additional Technic, Pin (cat 139) ──
    "61184": ((1, 1), 1), "49731": ((1, 1), 1), "89678": ((1, 1), 1),
    "43093": ((1, 1), 1), "4274": ((1, 1), 1), "32002": ((1, 1), 1),
    # ── Additional Technic, Axle (cat 134) ──
    "7791": ((1, 1), 1), "11214": ((1, 1), 1), "24316": ((1, 1), 1),
    "87083": ((1, 1), 1), "60451": ((1, 1), 1), "32062": ((1, 1), 1),
    # ── Additional Technic, Connector (cat 133) ──
    "3651": ((1, 1), 1), "44851": ((1, 1), 1),
    "32184a": ((1, 1), 1), "32184b": ((1, 1), 1),
    "32039a": ((1, 1), 1), "32039b": ((1, 1), 1),
    "6536a": ((1, 1), 1), "6536b": ((1, 1), 1),
    # ── Additional Bar (cat 46) ──
    "32828": ((1, 1), 1), "87994a": ((1, 1), 1),
    "30374a": ((1, 1), 1), "63965a": ((1, 1), 1),
    # ── Additional Support (cat 105) ──
    "93274a": ((1, 2), 3), "93274b": ((1, 2), 3),
}

# BrickLink category ID -> internal part type.
# These MUST match the actual BrickLink category IDs from categories.csv.
_CATEGORY_TYPE_MAP: dict[int, str] = {
    # Phase 1 Core structural
    5: "brick", 7: "brick_modified", 8: "brick_round",
    26: "plate", 27: "plate_modified", 28: "plate_round",
    37: "tile", 38: "tile_modified", 117: "tile_round",
    31: "slope", 438: "slope_curved", 32: "slope_inverted",
    42: "wedge", 583: "wedge_plate",
    6: "arch", 91: "panel", 4: "bracket", 22: "hinge",
    105: "support", 40: "turntable", 21: "cone", 11: "cylinder",
    116: "dish", 46: "bar", 1: "antenna",
    # Phase 1 Technic
    135: "technic_brick", 133: "technic_connector", 139: "technic_pin",
    134: "technic_axle", 137: "technic_liftarm", 136: "technic_gear",
    # Phase 2 Shell / Specialized
    479: "cockpit", 115: "windscreen", 114: "wing", 131: "vehicle_base",
    3: "boat", 93: "aircraft", 77: "vehicle_mudguard",
    113: "window", 81: "window_glass", 540: "door_frame", 12: "door",
    99: "rock", 106: "tail", 43: "wheel", 111: "wheel_tire",
    532: "wheel_assembly", 1027: "wheel_accessory", 72: "vehicle",
    2: "baseplate", 243: "baseplate_raised", 379: "roof",
    # Phase 3 Mechanics
    36: "technic", 138: "technic_link", 140: "technic_plate",
    141: "technic_steering", 154: "technic_panel", 159: "pneumatic",
    # Decorative / Other
    25: "plant", 30: "propeller", 87: "hose",
}


# Categories whose parts default to plate height (1 plate)
_PLATE_HEIGHT_CATEGORIES: frozenset[int] = frozenset({
    26, 27, 28, 37, 38, 117, 583, 116, 46, 1,
})

# Categories whose parts default to brick height (3 plates)
_BRICK_HEIGHT_CATEGORIES: frozenset[int] = frozenset({
    5, 7, 8, 31, 438, 32, 42, 6, 91, 4, 22, 135, 137,
})

# Technic-family categories (for solver mode filtering)
_TECHNIC_CATEGORIES: frozenset[int] = frozenset({
    135, 133, 139, 134, 137, 136, 138, 140, 141, 154, 36,
})


# ---------------------------------------------------------------------------
# Phase category definitions (from TDD)
# ---------------------------------------------------------------------------

_PHASE1_CATEGORIES: dict[int, str] = {
    5: "Brick", 7: "Brick, Modified", 8: "Brick, Round",
    26: "Plate", 27: "Plate, Modified", 28: "Plate, Round",
    37: "Tile", 38: "Tile, Modified", 117: "Tile, Round",
    31: "Slope", 438: "Slope, Curved", 32: "Slope, Inverted",
    42: "Wedge", 583: "Wedge, Plate",
    6: "Arch", 91: "Panel", 4: "Bracket", 22: "Hinge",
    105: "Support", 40: "Turntable", 21: "Cone", 11: "Cylinder",
    116: "Dish", 46: "Bar", 1: "Antenna",
    135: "Technic, Brick", 133: "Technic, Connector",
    139: "Technic, Pin", 134: "Technic, Axle", 137: "Technic, Liftarm",
}

_PHASE2_CATEGORIES: dict[int, str] = {
    479: "Cockpit", 115: "Windscreen", 114: "Wing", 131: "Vehicle, Base",
    3: "Boat", 93: "Aircraft", 77: "Vehicle, Mudguard",
    113: "Window", 81: "Window, Glass & Shutter", 540: "Door, Frame",
    12: "Door", 99: "Rock", 106: "Tail", 43: "Wheel",
    111: "Wheel, Tire & Tread", 532: "Wheel & Tire Assembly",
    1027: "Wheel, Accessory", 72: "Vehicle",
    2: "Baseplate", 243: "Baseplate, Raised", 379: "Roof",
}

_PHASE3_CATEGORIES: dict[int, str] = {
    36: "Technic", 136: "Technic, Gear", 138: "Technic, Link / Chain",
    140: "Technic, Plate / Panel", 141: "Technic, Steering",
    154: "Technic, Panel", 159: "Pneumatic",
}


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _infer_size_from_part_number(
    part_no: str, category_id: int
) -> tuple[tuple[int, int], int]:
    """Infer part size from BrickLink part number.

    Returns ``(size_studs, height_plates)``.
    Falls back to category-based defaults if the part is not in ``_KNOWN_SIZES``.
    """
    if part_no in _KNOWN_SIZES:
        return _KNOWN_SIZES[part_no]

    base_no = re.sub(r'[a-z]+\d*$', '', part_no)
    if base_no != part_no and base_no in _KNOWN_SIZES:
        return _KNOWN_SIZES[base_no]

    base_no2 = re.sub(r'old\d*$', '', part_no)
    if base_no2 != part_no and base_no2 in _KNOWN_SIZES:
        return _KNOWN_SIZES[base_no2]

    if category_id in _PLATE_HEIGHT_CATEGORIES:
        return (1, 1), 1
    elif category_id in {21}:
        return (1, 1), 3
    elif category_id in {11}:
        return (1, 1), 3
    elif category_id in {105}:
        return (1, 1), 6
    elif category_id in {40}:
        return (2, 2), 1
    elif category_id in _TECHNIC_CATEGORIES:
        return (1, 1), 1
    elif category_id in _BRICK_HEIGHT_CATEGORIES:
        return (1, 1), 3
    else:
        return (1, 1), 1


def _infer_part_type_from_category(category_id: int) -> str:
    """Infer internal part type from BrickLink category ID."""
    return _CATEGORY_TYPE_MAP.get(category_id, "other")


# ---------------------------------------------------------------------------
# Part builder
# ---------------------------------------------------------------------------

def _build_part_def_from_bricklink(
    bl_part: BrickLinkPart,
    category_id: int,
    category_name: str,
    ldraw_parts_dir: Path | None = None,
    use_real_geometry: bool = True,
) -> PartDef:
    """Build a ``PartDef`` from a ``BrickLinkPart``."""
    from rubric.catalog.part_mapping import get_ldraw_filename, get_size_from_part_number
    from rubric.catalog.capabilities import compute_capabilities
    from rubric.catalog.scoring import compute_scoring
    from rubric.catalog.color_mapping import translate_bl_set_to_ldraw

    size_studs, height_plates = _infer_size_from_part_number(bl_part.part_no, category_id)
    part_type = _infer_part_type_from_category(category_id)

    ldraw_filename = get_ldraw_filename(bl_part.part_no)
    ldraw_id = ldraw_filename if ldraw_filename else bl_part.part_no

    size_override = get_size_from_part_number(bl_part.part_no)
    if size_override is not None:
        size_studs, height_plates = size_override

    geometry = None
    interfaces = None

    if use_real_geometry and ldraw_parts_dir is not None:
        try:
            from rubric.catalog.part_voxelizer import voxelize_ldraw_part
            from rubric.catalog.ldraw_parser import parse_ldraw_file
            from rubric.catalog.part_mapping import find_ldraw_file

            ldraw_file = find_ldraw_file(bl_part.part_no, ldraw_parts_dir)
            if ldraw_file is not None:
                ldraw_part = parse_ldraw_file(ldraw_file)
                occupancy_masks = voxelize_ldraw_part(
                    ldraw_part, size_studs, height_plates
                )
                geometry = PartGeometry(
                    size_studs=size_studs,
                    height_plates=height_plates,
                    occupancy_masks=occupancy_masks,
                    bounding_box=(size_studs[0], size_studs[1], height_plates),
                    convex_hull_volume=size_studs[0] * size_studs[1] * height_plates,
                    shell_vs_solid_ratio=None,
                )
        except Exception as e:
            logger.debug("Could not load LDraw geometry for %s: %s", bl_part.part_no, e)

    if geometry is None:
        from rubric.catalog.part_voxelizer import (
            create_simple_brick_occupancy,
            create_simple_plate_occupancy,
            create_simple_slope_occupancy,
        )

        if part_type in ("slope", "slope_curved", "slope_inverted"):
            occ = create_simple_slope_occupancy(size_studs, height_plates)
        elif height_plates == 1:
            occ = create_simple_plate_occupancy(size_studs, height_plates)
        else:
            occ = create_simple_brick_occupancy(size_studs, height_plates)

        occupancy_masks = {0: occ}
        for rot in (90, 180, 270):
            if rot in (90, 270):
                occupancy_masks[rot] = np.transpose(occ, (1, 0, 2))
            else:
                occupancy_masks[rot] = occ[::-1, ::-1, :]

        geometry = PartGeometry(
            size_studs=size_studs,
            height_plates=height_plates,
            occupancy_masks=occupancy_masks,
            bounding_box=(size_studs[0], size_studs[1], height_plates),
            convex_hull_volume=size_studs[0] * size_studs[1] * height_plates,
            shell_vs_solid_ratio=None,
        )

    if interfaces is None:
        stud_positions = tuple(
            (x, y) for x in range(size_studs[0]) for y in range(size_studs[1])
        )
        interfaces = PartInterfaces(
            stud_positions=stud_positions,
            anti_stud_positions=stud_positions,
        )

    capabilities = compute_capabilities(
        category_id, category_name, geometry, interfaces
    )

    scoring = compute_scoring(
        capabilities, geometry, category_id, bl_part.available_color_ids
    )

    system_family = "standard"
    if category_id in _TECHNIC_CATEGORIES:
        system_family = "technic"

    allowed_modes = None

    is_square = (size_studs[0] == size_studs[1])
    rotations = (0,) if is_square else (0, 90, 180, 270)

    slope_angle = None
    slope_direction = None
    if part_type in ("slope", "slope_curved"):
        slope_angle = 45.0
        slope_direction = "front"
    elif part_type == "slope_inverted":
        slope_angle = 45.0
        slope_direction = "back"

    available_ldraw = translate_bl_set_to_ldraw(bl_part.available_color_ids)

    return PartDef(
        id=f"{bl_part.part_no}_{part_type}",
        type=part_type,
        size_studs=size_studs,
        height_plates=height_plates,
        rotations=rotations,
        cost=scoring.avg_cost_usd,
        ldraw_id=ldraw_id,
        slope_angle=slope_angle,
        slope_direction=slope_direction,
        bricklink_id=bl_part.part_no,
        name=bl_part.part_name,
        category_id=category_id,
        category_name=category_name,
        system_family=system_family,
        geometry=geometry,
        interfaces=interfaces,
        capabilities=capabilities,
        scoring=scoring,
        available_colors=available_ldraw,
        allowed_modes=allowed_modes,
    )


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _discover_category_csv(data_dir: Path, category_id: int, category_name: str) -> Path | None:
    """Find the CSV file for a BrickLink category."""
    csv_path = data_dir / f"category_{category_id}_{category_name}.csv"
    if csv_path.exists():
        return csv_path

    pattern = f"category_{category_id}_*.csv"
    matches = list(data_dir.glob(pattern))
    if matches:
        return matches[0]

    return None


def _load_category_csv(
    csv_path: Path,
    category_id: int,
    category_name: str,
) -> list[BrickLinkPart]:
    """Load BrickLink parts from a category CSV file."""
    parts: list[BrickLinkPart] = []

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                part_no = row.get("part_no", row.get("Number", "")).strip()
                if not part_no:
                    continue

                part_name = row.get("part_name", row.get("Name", "")).strip()
                part_url = row.get("part_url", "")
                image_url = row.get("image_url", "")

                color_str = row.get("available_color_ids", row.get("Colors", ""))
                available_colors: frozenset[int] = frozenset()
                if color_str:
                    try:
                        color_ids = [int(c.strip()) for c in color_str.split(",") if c.strip()]
                        available_colors = frozenset(color_ids)
                    except ValueError:
                        pass

                parts.append(BrickLinkPart(
                    part_no=part_no,
                    part_name=part_name,
                    part_url=part_url,
                    image_url=image_url,
                    available_color_ids=available_colors,
                    category_id=category_id,
                    category_name=category_name,
                ))
    except Exception as e:
        logger.warning("Failed to load CSV %s: %s", csv_path, e)

    return parts


# ---------------------------------------------------------------------------
# Main ingestion entry points
# ---------------------------------------------------------------------------

def ingest_bricklink_data(
    data_dir: Path,
    phases: list[str] | None = None,
    allow_mechanics: bool = False,
    allow_electronics: bool = False,
    allow_organic_salvage: bool = False,
    ldraw_parts_dir: Path | None = None,
    use_real_geometry: bool = False,
) -> CompiledCatalog:
    """Ingest BrickLink CSV data and compile into a catalog.

    Parameters
    ----------
    data_dir : Path
        Directory containing BrickLink CSV files
    phases : list[str] | None
        Which ingestion phases to run.  If *None*, runs phase1 only.
    allow_mechanics : bool
        Include Phase 3 mechanical parts
    allow_electronics : bool
        Include electronic parts (future)
    allow_organic_salvage : bool
        Include organic/decorative parts (future)
    ldraw_parts_dir : Path | None
        Path to LDraw parts directory for real geometry loading
    use_real_geometry : bool
        Whether to attempt loading real LDraw geometry

    Returns
    -------
    CompiledCatalog
    """
    catalog = CompiledCatalog()

    if phases is None:
        phases = ["phase1"]

    categories_to_ingest: dict[int, str] = {}

    if "phase1" in phases:
        categories_to_ingest.update(_PHASE1_CATEGORIES)

    if "phase2" in phases:
        categories_to_ingest.update(_PHASE2_CATEGORIES)

    if "phase3" in phases or allow_mechanics:
        categories_to_ingest.update(_PHASE3_CATEGORIES)

    for cat_id, cat_name in categories_to_ingest.items():
        csv_path = _discover_category_csv(data_dir, cat_id, cat_name)
        if csv_path is None:
            logger.debug("CSV not found for category %d (%s)", cat_id, cat_name)
            continue

        parts = _load_category_csv(csv_path, cat_id, cat_name)
        for part in parts:
            try:
                part_def = _build_part_def_from_bricklink(
                    part, cat_id, cat_name,
                    ldraw_parts_dir=ldraw_parts_dir,
                    use_real_geometry=use_real_geometry,
                )
                catalog.parts[part_def.id] = part_def

                if cat_id not in catalog.by_category:
                    catalog.by_category[cat_id] = []
                catalog.by_category[cat_id].append(part_def)
            except Exception as e:
                logger.warning("Failed to build part %s: %s", part.part_no, e)

    catalog.source_categories = sorted(categories_to_ingest.keys())

    logger.info(
        "Ingested %d parts across %d categories",
        len(catalog.parts),
        len(catalog.by_category),
    )

    return catalog


def compile_catalog_from_bricklink(
    data_dir: Path,
    **kwargs: Any,
) -> CompiledCatalog:
    """Convenience wrapper around :func:`ingest_bricklink_data`."""
    return ingest_bricklink_data(data_dir, **kwargs)
