"""Legal universe compiler - filters parts by solver mode.

**Phase 1 (TDD Task 1.6)**: Implements SolverMode and LegalUniverse filtering.

The legal part universe is:
    P = {p : tags(p) ⊆ T_allow AND category(p) ∉ C_excluded
           AND mode_compatible(p, mode) AND cost_ok(p) AND rarity_ok(p)}

From TDD §5.5.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rubric.catalog.catalog import PartDef
    from rubric.catalog.ingest import CompiledCatalog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Solver Mode Configuration
# ---------------------------------------------------------------------------

@dataclass
class SolverMode:
    """User-controlled mode flags for solver configuration.

    From TDD §5.5.
    """
    # Style mode
    style: str = "sculpture"  # "sculpture"|"vehicle"|"architecture"|"mechanical"|"display"
    
    # Part type gates
    allow_technic: bool = False
    allow_snot: bool = True
    allow_side_studs: bool = True
    allow_modified_parts: bool = True
    allow_mechanics: bool = False
    allow_electronics: bool = False
    allow_organic_salvage: bool = False
    allow_macro_shells: bool = True
    
    # Explicit exclusions
    excluded_categories: frozenset[int] = field(default_factory=frozenset)
    excluded_tags: frozenset[str] = field(default_factory=frozenset)
    required_tags: frozenset[str] = field(default_factory=frozenset)
    
    # Cost/rarity limits
    max_part_cost_usd: float | None = None
    max_rarity_penalty: float | None = None
    
    # Structural mode
    structural_mode: str = "standard_enhanced"  # "brick_only"|"standard_enhanced"|"full"


@dataclass
class LegalUniverse:
    """Filtered part universe for a specific solver mode.

    Contains only parts that are legal for the current solve configuration.
    """
    parts: list[PartDef]
    mode: SolverMode
    
    # Indices for fast lookup
    by_id: dict[str, PartDef] = field(default_factory=dict, init=False)
    by_category: dict[int, list[PartDef]] = field(default_factory=dict, init=False)
    by_capability: dict[str, list[PartDef]] = field(default_factory=dict, init=False)
    
    def __post_init__(self):
        """Build lookup indices."""
        from collections import defaultdict
        
        self.by_id = {p.id: p for p in self.parts}
        
        self.by_category = defaultdict(list)
        for p in self.parts:
            if p.category_id:
                self.by_category[p.category_id].append(p)
        
        self.by_capability = defaultdict(list)
        for p in self.parts:
            if p.capabilities:
                caps = p.capabilities
                if caps.fills_volume > 0.5:
                    self.by_capability["fills_volume"].append(p)
                if caps.surface_smoother > 0.5:
                    self.by_capability["surface_smoother"].append(p)
                if caps.large_shell:
                    self.by_capability["large_shell"].append(p)
                if caps.structural_beam > 0.5:
                    self.by_capability["structural_beam"].append(p)
                if caps.plate_lock > 0.5:
                    self.by_capability["plate_lock"].append(p)
                if caps.snot_anchor:
                    self.by_capability["snot_anchor"].append(p)
    
    def get_part(self, part_id: str) -> PartDef | None:
        """Look up a part by ID."""
        return self.by_id.get(part_id)
    
    def filter_by_capability(self, capability: str) -> list[PartDef]:
        """Get all parts with a specific capability."""
        return self.by_capability.get(capability, [])
    
    def filter_by_category(self, category_id: int) -> list[PartDef]:
        """Get all parts in a specific category."""
        return self.by_category.get(category_id, [])


# ---------------------------------------------------------------------------
# Universe Compilation
# ---------------------------------------------------------------------------

def compile_legal_universe(
    compiled_catalog: CompiledCatalog,
    mode: SolverMode,
) -> LegalUniverse:
    """Filter compiled catalog to produce the legal part universe for this solve.

    Algorithm from TDD §5.5:
        P = {p : tags(p) ⊆ T_allow AND category(p) ∉ C_excluded
               AND mode_compatible(p, mode) AND cost_ok(p) AND rarity_ok(p)}

    Parameters
    ----------
    compiled_catalog : CompiledCatalog
        Full compiled catalog from BrickLink ingestion
    mode : SolverMode
        User-specified solver mode and constraints

    Returns
    -------
    LegalUniverse
        Filtered part universe with only legal parts
    """
    logger.info(f"Compiling legal universe for mode: {mode.style}")
    logger.info(f"  Technic: {mode.allow_technic}, SNOT: {mode.allow_snot}, "
                f"Mechanics: {mode.allow_mechanics}, Electronics: {mode.allow_electronics}")
    
    legal_parts = []
    
    for part_id, part in compiled_catalog.parts.items():
        # Check category exclusion
        if part.category_id and part.category_id in mode.excluded_categories:
            continue
        
        # Check tag exclusions
        if mode.excluded_tags:
            # TODO: implement tag checking once we have a tag→part mapping
            pass
        
        # Check required tags
        if mode.required_tags:
            # TODO: implement tag checking
            pass
        
        # Check Technic gate
        if not mode.allow_technic and part.system_family == "technic":
            continue
        
        # Check SNOT gate
        if not mode.allow_snot and part.capabilities and part.capabilities.snot_anchor:
            continue
        
        # Check side studs gate
        if not mode.allow_side_studs and part.capabilities and part.capabilities.side_stud:
            continue
        
        # Check modified parts gate
        if not mode.allow_modified_parts and part.capabilities and part.capabilities.modified_geometry:
            continue
        
        # Check mechanics gate
        if not mode.allow_mechanics and part.capabilities:
            if (part.capabilities.linear_motion or 
                part.capabilities.drive_transmission or
                part.capabilities.rotational_joint):
                continue
        
        # Check electronics gate
        if not mode.allow_electronics and part.capabilities:
            if part.capabilities.electrical_power or part.capabilities.electrical_signal:
                continue
        
        # Check organic salvage gate
        if not mode.allow_organic_salvage and part.capabilities:
            if part.capabilities.decorative_only and part.category_id in {25, 95, 175}:
                continue
        
        # Check macro shells gate
        if not mode.allow_macro_shells and part.capabilities and part.capabilities.large_shell:
            continue
        
        # Check mode compatibility
        # Allow technic parts if allow_technic is True, regardless of style
        # Allow mechanical parts if allow_mechanics is True, regardless of style
        if part.allowed_modes:
            style_matches = mode.style in part.allowed_modes
            technic_override = mode.allow_technic and part.system_family == "technic"
            mechanical_override = mode.allow_mechanics and (
                part.capabilities and (
                    part.capabilities.rotational_joint or
                    part.capabilities.linear_motion or
                    part.capabilities.drive_transmission
                )
            )
            if not (style_matches or technic_override or mechanical_override):
                continue
        
        # Check cost limit
        if mode.max_part_cost_usd and part.scoring:
            if part.scoring.avg_cost_usd > mode.max_part_cost_usd:
                continue
        
        # Check rarity limit
        if mode.max_rarity_penalty and part.scoring:
            if part.scoring.rarity_penalty > mode.max_rarity_penalty:
                continue
        
        # Part passed all filters
        legal_parts.append(part)
    
    logger.info(f"Legal universe compiled: {len(legal_parts)} parts "
                f"(filtered from {len(compiled_catalog.parts)} total)")
    
    return LegalUniverse(parts=legal_parts, mode=mode)


# ---------------------------------------------------------------------------
# Predefined Mode Configurations
# ---------------------------------------------------------------------------

def get_sculpture_mode(
    allow_snot: bool = True,
    allow_technic: bool = False,
) -> SolverMode:
    """Standard sculpture/model mode.

    - Allows: standard bricks, plates, slopes, tiles, SNOT (optional)
    - Excludes: mechanics, electronics, specialized shells
    """
    return SolverMode(
        style="sculpture",
        allow_technic=allow_technic,
        allow_snot=allow_snot,
        allow_side_studs=allow_snot,
        allow_modified_parts=True,
        allow_mechanics=False,
        allow_electronics=False,
        allow_organic_salvage=False,
        allow_macro_shells=False,
        structural_mode="standard_enhanced",
    )


def get_vehicle_mode(
    allow_technic: bool = True,
    allow_mechanics: bool = False,
) -> SolverMode:
    """Vehicle/transportation mode.

    - Allows: vehicle parts, wheels, windscreens, panels
    - Allows: Technic for structural support
    - Optionally allows: mechanics (steering, suspension)
    """
    return SolverMode(
        style="vehicle",
        allow_technic=allow_technic,
        allow_snot=True,
        allow_side_studs=True,
        allow_modified_parts=True,
        allow_mechanics=allow_mechanics,
        allow_electronics=False,
        allow_organic_salvage=False,
        allow_macro_shells=True,
        structural_mode="full" if allow_technic else "standard_enhanced",
    )


def get_architecture_mode(
    allow_snot: bool = True,
) -> SolverMode:
    """Architecture/building mode.

    - Allows: windows, doors, panels, tiles
    - Allows: SNOT for detail
    - Excludes: vehicles, specialized geometry
    """
    return SolverMode(
        style="architecture",
        allow_technic=False,
        allow_snot=allow_snot,
        allow_side_studs=allow_snot,
        allow_modified_parts=True,
        allow_mechanics=False,
        allow_electronics=False,
        allow_organic_salvage=False,
        allow_macro_shells=True,
        structural_mode="standard_enhanced",
    )


def get_mechanical_mode(
    allow_electronics: bool = False,
) -> SolverMode:
    """Mechanical/functional mode.

    - Allows: Technic, gears, axles, links, hinges
    - Optionally allows: electronics (motors, sensors)
    - Focus: functionality over aesthetics
    """
    return SolverMode(
        style="mechanical",
        allow_technic=True,
        allow_snot=True,
        allow_side_studs=True,
        allow_modified_parts=True,
        allow_mechanics=True,
        allow_electronics=allow_electronics,
        allow_organic_salvage=False,
        allow_macro_shells=False,
        structural_mode="full",
    )


def get_display_mode(
    max_cost_usd: float | None = None,
) -> SolverMode:
    """Display/exhibition mode.

    - Allows: all aesthetic parts
    - Excludes: expensive/rare parts (optional)
    - Focus: visual quality, stability
    """
    return SolverMode(
        style="display",
        allow_technic=False,
        allow_snot=True,
        allow_side_studs=True,
        allow_modified_parts=True,
        allow_mechanics=False,
        allow_electronics=False,
        allow_organic_salvage=True,
        allow_macro_shells=True,
        max_part_cost_usd=max_cost_usd,
        structural_mode="standard_enhanced",
    )



# ---------------------------------------------------------------------------
# CLI Integration (Phase C)
# ---------------------------------------------------------------------------

def build_solver_mode_from_args(args) -> SolverMode:
    """Build a SolverMode from parsed CLI arguments.

    Maps CLI flags to SolverMode fields as specified in TDD §20.2.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments (from ``_build_parser().parse_args()``)

    Returns
    -------
    SolverMode
        Configured solver mode
    """
    # Parse --exclude-categories
    excluded_cats: frozenset[int] = frozenset()
    if getattr(args, "exclude_categories", None):
        try:
            excluded_cats = frozenset(
                int(c.strip()) for c in args.exclude_categories.split(",") if c.strip()
            )
        except ValueError:
            logger.warning("Invalid --exclude-categories value: %s", args.exclude_categories)

    # Parse --exclude-tags
    excluded_tags: frozenset[str] = frozenset()
    if getattr(args, "exclude_tags", None):
        excluded_tags = frozenset(
            t.strip() for t in args.exclude_tags.split(",") if t.strip()
        )

    return SolverMode(
        style=getattr(args, "mode", "sculpture"),
        allow_technic=getattr(args, "allow_technic", False),
        allow_snot=getattr(args, "allow_snot", True),
        allow_side_studs=getattr(args, "allow_side_studs", True),
        allow_modified_parts=getattr(args, "allow_modified", True),
        allow_mechanics=getattr(args, "mode", "sculpture") == "mechanical",
        allow_electronics=False,
        allow_organic_salvage=False,
        allow_macro_shells=getattr(args, "allow_macro_shells", True),
        excluded_categories=excluded_cats,
        excluded_tags=excluded_tags,
        required_tags=frozenset(),
        max_part_cost_usd=getattr(args, "max_part_cost_usd", None),
        max_rarity_penalty=getattr(args, "max_rarity_penalty", None),
        structural_mode=getattr(args, "structural_mode", "standard_enhanced"),
    )


def catalog_to_compiled(catalog) -> "CompiledCatalog":
    """Convert a legacy Catalog to a CompiledCatalog for universe compilation.

    This bridge allows the new pipeline to work with catalogs loaded from
    JSON files (the legacy path) as well as catalogs generated by the
    BrickLink ingestion pipeline.

    Parameters
    ----------
    catalog : rubric.catalog.catalog.Catalog
        Legacy catalog loaded from JSON

    Returns
    -------
    CompiledCatalog
        Compiled catalog suitable for ``compile_legal_universe()``
    """
    from rubric.catalog.ingest import CompiledCatalog
    from collections import defaultdict

    parts_dict = {}
    by_category: dict[int, list] = defaultdict(list)
    by_size: dict[str, list] = defaultdict(list)

    for part in catalog.parts:
        parts_dict[part.id] = part
        if part.category_id is not None:
            by_category[part.category_id].append(part.id)
        size_key = f"{part.size_studs[0]}x{part.size_studs[1]}x{part.height_plates}"
        by_size[size_key].append(part.id)

    return CompiledCatalog(
        parts=parts_dict,
        by_category=dict(by_category),
        by_size=dict(by_size),
        version="bridge-1.0",
        build_date="",
        source_categories=list(by_category.keys()),
    )


def compile_universe_from_catalog(catalog, mode: SolverMode) -> LegalUniverse:
    """Compile a LegalUniverse directly from a legacy Catalog.

    Convenience function that bridges Catalog -> CompiledCatalog -> LegalUniverse.

    Parameters
    ----------
    catalog : rubric.catalog.catalog.Catalog
        Legacy catalog loaded from JSON
    mode : SolverMode
        Solver mode configuration

    Returns
    -------
    LegalUniverse
        Filtered part universe
    """
    compiled = catalog_to_compiled(catalog)
    return compile_legal_universe(compiled, mode)
