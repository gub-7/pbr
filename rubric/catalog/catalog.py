"""Part catalog loader and grid quantum derivation.

Loads a JSON catalog at runtime, validates it, and computes the canonical
grid quanta (dx_stud, dy_stud, dz_plate) from the declared parts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------



@dataclass
class PartGeometry:
    """Voxelized geometry data for a part (Phase 1 TDD)."""
    size_studs: tuple[int, int] = (1, 1)
    height_plates: int = 1
    occupancy_masks: dict[int, Any] | None = None  # rotation_deg -> ndarray
    bounding_box: tuple[int, int, int] = (1, 1, 1)  # (w, d, h)
    convex_hull_volume: int | None = None
    shell_vs_solid_ratio: float | None = None


@dataclass
class PartInterfaces:
    """Connection interface data for a part (Phase 1 TDD)."""
    stud_positions: tuple | None = None
    anti_stud_positions: tuple | None = None
    technic_holes: tuple | None = None
    bar_sockets: tuple | None = None
    hinge_points: tuple | None = None
    side_stud_positions: tuple | None = None
    stud_directions: tuple | None = None


@dataclass
class PartCapabilities:
    """Capability tags for a part (Phase 1 TDD)."""
    fills_volume: float = 0.5
    surface_smoother: float = 0.0
    large_shell: bool = False
    structural_beam: float = 0.0
    plate_lock: float = 0.0
    snot_anchor: bool = False
    side_stud: bool = False
    modified_geometry: bool = False
    rotational_joint: bool = False
    linear_motion: bool = False
    drive_transmission: bool = False
    electrical_power: bool = False
    electrical_signal: bool = False
    transparent_surface: bool = False
    decorative_only: bool = False
    passive_special: bool = False
    fragile_or_low_clutch: bool = False
    non_system_connection: bool = False


@dataclass
class PartScoring:
    """Pre-computed scoring metadata for a part (Phase 1 TDD)."""
    structural_score: float = 0.0
    surface_score: float = 0.0
    snot_score: float = 0.0
    mechanical_score: float = 0.0
    decorative_score: float = 0.0
    rarity_penalty: float = 0.0
    avg_cost_usd: float = 0.10
    color_availability: int = 0
    instruction_complexity: float = 0.3
    clutch_confidence: float = 0.85
    style_penalty: float = 0.0

@dataclass(frozen=True)
class PartDef:
    """One entry from the catalog's ``parts`` list.

    Catalog Convention
    ------------------
    size_studs: [width, depth] in our grid coordinate system where:
    - width maps to grid X (LDraw X)
    - depth maps to grid Y (LDraw Z)

    ldraw_rot0_rotation_deg: Correction rotation needed to align the LDraw part
    at rotation=0 with our catalog convention. This handles cases where the
    LDraw DAT file's natural orientation differs from our grid convention.

    For example, if a part is defined as size_studs=[2,4] (2 wide, 4 deep),
    but the LDraw DAT has its long axis along X at rot0, then we need
    ldraw_rot0_rotation_deg=90 to rotate it into our expected orientation.

    Geometric Properties (Enhanced for Multi-Pass Packing)
    -------------------------------------------------------
    stud_pattern: Optional 2D boolean array indicating which studs exist.
                  None means full coverage (default for standard bricks/plates).
                  Shape: (width, depth) where True = stud exists

    slope_angle: For slopes, the angle in degrees from horizontal (0-90).
                 None for non-slope parts.

    slope_direction: For slopes, which edge is the low end.
                     'front' (negative Y), 'back' (positive Y),
                     'left' (negative X), 'right' (positive X)

    attachment_type: Type of attachment mechanism:
                     'standard' (normal studs on top)
                     'tile' (smooth top, no studs)
                     'snot' (studs not on top - side studs)
                     'technic' (holes/pins instead of studs)
    """

    id: str
    type: str  # "brick" | "plate" | "slope" | "tile" | ...
    size_studs: tuple[int, int]  # (width, depth) in studs
    height_plates: int  # height measured in plates
    rotations: tuple[int, ...]  # allowed rotation angles (degrees)
    cost: float  # relative cost weight
    ldraw_id: str  # LDraw part number (e.g. "3005")
    ldraw_rot0_rotation_deg: int = 0  # Correction rotation for LDraw export

    # Enhanced geometric properties for multi-pass packing
    stud_pattern: tuple[tuple[bool, ...], ...] | None = None  # 2D boolean array
    slope_angle: float | None = None  # degrees from horizontal (0-90)
    slope_direction: str | None = None  # 'front', 'back', 'left', 'right'
    attachment_type: str = 'standard'  # 'standard', 'tile', 'snot', 'technic'

    # Phase 1 TDD fields (all optional for backward compatibility)
    bricklink_id: str | None = None
    name: str | None = None
    category_id: int | None = None
    category_name: str | None = None
    system_family: str | None = None  # "standard", "technic", "excluded"
    geometry: PartGeometry | None = None
    interfaces: PartInterfaces | None = None
    capabilities: PartCapabilities | None = None
    scoring: PartScoring | None = None
    available_colors: frozenset[int] | None = None  # LDraw color codes this part is produced in (None = any color)
    allowed_modes: frozenset[str] | None = None

    @property
    def width(self) -> int:
        return self.size_studs[0]

    @property
    def depth(self) -> int:
        return self.size_studs[1]

    @property
    def is_square(self) -> bool:
        """Check if part is square (symmetric in X/Y)."""
        return self.size_studs[0] == self.size_studs[1]

    @property
    def volume(self) -> int:
        """Volume in plate-units (stud × stud × plate)."""
        return self.width * self.depth * self.height_plates

    @property
    def is_slope(self) -> bool:
        """Check if this is a slope part."""
        return self.slope_angle is not None


    def is_color_available(self, ldraw_color: int) -> bool:
        """Check if this part is produced in the given LDraw color.

        Returns True if available_colors is None (permissive default for
        parts without BrickLink color data).
        """
        if self.available_colors is None:
            return True
        return ldraw_color in self.available_colors

    def get_stud_positions(self, rotation: int = 0) -> list[tuple[float, float]]:
        """Get list of (x, y) stud positions in studs (can be fractional for jumpers).

        Parameters
        ----------
        rotation : int
            Rotation angle in degrees (0, 90, 180, 270)

        Returns
        -------
        list[tuple[float, float]]
            List of (x, y) stud positions relative to part origin
        """
        if self.stud_pattern is None:
            # Default: full grid coverage
            studs = [(float(x), float(y))
                     for x in range(self.width)
                     for y in range(self.depth)]
        else:
            # Use explicit stud pattern
            studs = []
            for x in range(len(self.stud_pattern)):
                for y in range(len(self.stud_pattern[0])):
                    if self.stud_pattern[x][y]:
                        studs.append((float(x), float(y)))

        # Apply rotation if needed
        if rotation == 90:
            studs = [(y, self.width - 1 - x) for x, y in studs]
        elif rotation == 180:
            studs = [(self.width - 1 - x, self.depth - 1 - y) for x, y in studs]
        elif rotation == 270:
            studs = [(self.depth - 1 - y, x) for x, y in studs]

        return studs


@dataclass(frozen=True)
class GridQuantum:
    """Smallest step in each axis derived from the catalog."""

    dx_stud: int  # X quantum in studs
    dy_stud: int  # Y quantum in studs
    dz_plate: int  # Z quantum in plates


@dataclass
class Catalog:
    """Validated, immutable runtime catalog."""

    stud_pitch_mm: float
    plate_height_mm: float
    parts: list[PartDef]
    quantum: GridQuantum
    palette_name: str = "lego_official_expanded"
    allow_custom_rgb: bool = False
    default_color: int = 15  # Default LDraw color code (white/light gray)
    supported_color_names: list[str] = field(default_factory=list)  # Empty list = all colors allowed
    part_quantities: dict[tuple[str, int], int] = field(default_factory=dict)  # (part_id, color_id) -> max quantity
    _by_id: dict[str, PartDef] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_id = {p.id: p for p in self.parts}

    def get_part(self, part_id: str) -> PartDef:
        """Look up a part by its catalog id."""
        if part_id not in self._by_id:
            raise KeyError(f"Unknown part id: {part_id!r}")
        return self._by_id[part_id]


    def get_quantity_limit(self, part_id: str, color_id: int) -> int | None:
        """Get the quantity limit for a specific (part_id, color_id) combination."""
        return self.part_quantities.get((part_id, color_id))

    def has_quantity_limit(self, part_id: str, color_id: int) -> bool:
        """Check if a quantity limit exists for a specific (part_id, color_id) combination."""
        return (part_id, color_id) in self.part_quantities

    @property
    def part_ids(self) -> list[str]:
        return [p.id for p in self.parts]


    @classmethod
    def from_file(cls, path: str | Path) -> Catalog:
        """Load a catalog from a JSON file."""
        return load_catalog(path)

    @classmethod
    def load(cls, path: str | Path) -> Catalog:
        """Alias for :meth:`from_file`."""
        return load_catalog(path)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, strict_rotation: bool = False) -> Catalog:
        """Build a Catalog from a raw dictionary.

        Parameters
        ----------
        raw : dict
            Dictionary with the same schema as the catalog JSON.
        strict_rotation : bool
            If True, non-square parts without ldraw_rot0_rotation_deg will raise.
            Default False for backward compatibility.
        """
        units = raw.get("units", {})
        stud_pitch_mm = float(units.get("stud_pitch_mm", 8.0))
        plate_height_mm = float(units.get("plate_height_mm", 3.2))

        colors = raw.get("colors", {})
        palette_name = str(colors.get("palette", "lego_official_expanded"))
        allow_custom_rgb = bool(colors.get("allow_custom_rgb", False))
        default_color = int(colors.get("default_color", 15))
        supported_color_names = list(colors.get("supported_color_names", []))

        raw_parts = raw.get("parts", [])
        if not raw_parts:
            raise ValueError("Catalog must contain at least one part")

        parts: list[PartDef] = []
        seen_ids: set[str] = set()
        for i, rp in enumerate(raw_parts):
            p = _validate_part(rp, i, strict_rotation=strict_rotation)
            if p.id in seen_ids:
                raise ValueError(f"Duplicate part id: {p.id!r}")
            seen_ids.add(p.id)
            parts.append(p)

        quantum = _derive_quantum(parts)
        part_quantities: dict[tuple[str, int], int] = {}

        return cls(
            stud_pitch_mm=stud_pitch_mm,
            plate_height_mm=plate_height_mm,
            parts=parts,
            quantum=quantum,
            palette_name=palette_name,
            allow_custom_rgb=allow_custom_rgb,
            default_color=default_color,
            supported_color_names=supported_color_names,
            part_quantities=part_quantities,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gcd_list(values: list[int]) -> int:
    """GCD of a list of positive integers."""
    if not values:
        raise ValueError("Cannot compute GCD of empty list")
    result = values[0]
    for v in values[1:]:
        result = math.gcd(result, v)
    return result


def _validate_part(raw: dict[str, Any], index: int, *, strict_rotation: bool = True) -> PartDef:
    """Validate and convert one raw part dict into a PartDef."""
    required = {"id", "type", "size_studs", "height_plates"}
    missing = required - set(raw.keys())
    if missing:
        raise ValueError(
            f"Part at index {index} missing required fields: {missing}"
        )

    part_id = str(raw["id"])
    part_type = str(raw["type"])

    size = raw["size_studs"]
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError(
            f"Part {part_id!r}: size_studs must be a list of two ints"
        )
    w, d = int(size[0]), int(size[1])
    if w < 1 or d < 1:
        raise ValueError(f"Part {part_id!r}: size_studs must be positive")

    hp = int(raw["height_plates"])
    if hp < 1:
        raise ValueError(f"Part {part_id!r}: height_plates must be >= 1")

    rotations = tuple(int(r) for r in raw.get("rotations", [0]))
    cost = float(raw.get("cost", 1.0))
    ldraw_id = str(raw.get("ldraw_id", ""))

    # Get ldraw_rot0_rotation_deg (default to 0 for backward compatibility)
    ldraw_rot0 = int(raw.get("ldraw_rot0_rotation_deg", 0))

    # Validate ldraw_rot0_rotation_deg is a valid rotation
    if ldraw_rot0 not in (0, 90, 180, 270):
        raise ValueError(
            f"Part {part_id!r}: ldraw_rot0_rotation_deg must be 0, 90, 180, or 270, got {ldraw_rot0}"
        )

    # For non-square parts, require explicit ldraw_rot0_rotation_deg (strict mode)
    # This ensures catalog authors are aware of orientation conventions
    is_square = (w == d)
    if not is_square and "ldraw_rot0_rotation_deg" not in raw:
        raise ValueError(
            f"Part {part_id!r}: Non-square parts (size {w}×{d}) must explicitly "
            f"specify 'ldraw_rot0_rotation_deg' to avoid orientation ambiguity. "
            f"Add 'ldraw_rot0_rotation_deg': 0 if the LDraw part's natural orientation "
            f"matches the catalog convention (width along X, depth along Z), or 90/180/270 "
            f"if the LDraw part needs rotation to match."
        )

    # Enhanced geometric properties (optional)
    stud_pattern = None
    if "stud_pattern" in raw:
        pattern_raw = raw["stud_pattern"]
        if isinstance(pattern_raw, list):
            stud_pattern = tuple(tuple(bool(cell) for cell in row) for row in pattern_raw)
            # Validate dimensions match
            if len(stud_pattern) != w or any(len(row) != d for row in stud_pattern):
                raise ValueError(
                    f"Part {part_id!r}: stud_pattern dimensions {len(stud_pattern)}×{len(stud_pattern[0])} "
                    f"must match size_studs {w}×{d}"
                )

    slope_angle = None
    if "slope_angle" in raw:
        slope_angle = float(raw["slope_angle"])
        if not (0 <= slope_angle <= 90):
            raise ValueError(f"Part {part_id!r}: slope_angle must be between 0 and 90 degrees")

    slope_direction = None
    if "slope_direction" in raw:
        slope_direction = str(raw["slope_direction"])
        if slope_direction not in ("front", "back", "left", "right"):
            raise ValueError(
                f"Part {part_id!r}: slope_direction must be 'front', 'back', 'left', or 'right'"
            )

    attachment_type = str(raw.get("attachment_type", "standard"))
    valid_attachments = {"standard", "tile", "snot", "technic"}
    if attachment_type not in valid_attachments:
        raise ValueError(
            f"Part {part_id!r}: attachment_type must be one of {valid_attachments}"
        )

    return PartDef(
        id=part_id,
        type=part_type,
        size_studs=(w, d),
        height_plates=hp,
        rotations=rotations,
        cost=cost,
        ldraw_id=ldraw_id,
        ldraw_rot0_rotation_deg=ldraw_rot0,
        stud_pattern=stud_pattern,
        slope_angle=slope_angle,
        slope_direction=slope_direction,
        attachment_type=attachment_type,
    )


def _derive_quantum(parts: list[PartDef]) -> GridQuantum:
    """Compute grid quanta from the catalog parts."""
    widths: list[int] = []
    depths: list[int] = []
    heights: list[int] = []

    for p in parts:
        widths.append(p.width)
        depths.append(p.depth)
        heights.append(p.height_plates)
        # If a part can rotate, its depth becomes a width and vice-versa
        if any(r in (90, 270) for r in p.rotations):
            widths.append(p.depth)
            depths.append(p.width)

    dx = _gcd_list(widths)
    dy = _gcd_list(depths)
    dz = _gcd_list(heights)

    return GridQuantum(dx_stud=dx, dy_stud=dy, dz_plate=dz)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_catalog(path: str | Path) -> Catalog:
    """Load and validate a catalog from a JSON file.

    Parameters
    ----------
    path : str or Path
        Path to the catalog JSON file.

    Returns
    -------
    Catalog
        Validated catalog ready for pipeline use.

    Raises
    ------
    ValueError
        If the JSON is malformed or fails validation.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Catalog file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # -- units ---------------------------------------------------------------
    units = raw.get("units", {})
    stud_pitch_mm = float(units.get("stud_pitch_mm", 8.0))
    plate_height_mm = float(units.get("plate_height_mm", 3.2))

    # -- colors --------------------------------------------------------------
    colors = raw.get("colors", {})
    palette_name = str(colors.get("palette", "lego_official_expanded"))
    allow_custom_rgb = bool(colors.get("allow_custom_rgb", False))
    default_color = int(colors.get("default_color", 15))  # Default to white (15) if not specified
    supported_color_names = list(colors.get("supported_color_names", []))  # Empty list = all colors allowed

    # -- parts ---------------------------------------------------------------
    raw_parts = raw.get("parts", [])
    if not raw_parts:
        raise ValueError("Catalog must contain at least one part")

    parts: list[PartDef] = []
    seen_ids: set[str] = set()
    for i, rp in enumerate(raw_parts):
        p = _validate_part(rp, i)
        if p.id in seen_ids:
            raise ValueError(f"Duplicate part id: {p.id!r}")
        seen_ids.add(p.id)
        parts.append(p)

    # -- derive grid ---------------------------------------------------------
    quantum = _derive_quantum(parts)

    return Catalog(
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        parts=parts,
        quantum=quantum,
        palette_name=palette_name,
        allow_custom_rgb=allow_custom_rgb,
        default_color=default_color,
        supported_color_names=supported_color_names,
    )

