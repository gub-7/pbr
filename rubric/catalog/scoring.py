"""Part scoring computation.

**Phase 1 (TDD Task 1.5)**: Computes pre-computed scoring metadata for parts.

Scoring metrics used in objective function:
- structural_score: Structural contribution (0.0-1.0)
- surface_score: Surface quality contribution (0.0-1.0)
- snot_score: SNOT capability (0.0-1.0)
- mechanical_score: Mechanical functionality (0.0-1.0)
- decorative_score: Decorative value (0.0-1.0)
- rarity_penalty: Market rarity (0.0-1.0, higher = rarer)
- avg_cost_usd: Average market cost in USD
- color_availability: Number of available colors
- instruction_complexity: Build complexity (0.0-1.0)
- clutch_confidence: Connection strength confidence (0.0-1.0)
- style_penalty: Kitbash/style mismatch penalty (0.0-1.0)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rubric.catalog.catalog import PartCapabilities, PartScoring, PartGeometry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scoring computation
# ---------------------------------------------------------------------------

def compute_scoring(
    capabilities: PartCapabilities,
    geometry: PartGeometry | None,
    category_id: int,
    available_colors: frozenset[int],
) -> PartScoring:
    """Compute scoring metadata from capabilities + geometry + market data.

    Parameters
    ----------
    capabilities : PartCapabilities
        Computed capability tags
    geometry : PartGeometry or None
        Voxelized geometry (if available)
    category_id : int
        BrickLink category ID
    available_colors : frozenset[int]
        Available BrickLink color IDs

    Returns
    -------
    PartScoring
        Pre-computed scoring metrics
    """
    from rubric.catalog.catalog import PartScoring

    # ---------------------------------------------------------------------------
    # 1. structural_score: from structural_beam capability
    # ---------------------------------------------------------------------------
    structural_score = capabilities.structural_beam

    # ---------------------------------------------------------------------------
    # 2. surface_score: from surface_smoother capability
    # ---------------------------------------------------------------------------
    surface_score = capabilities.surface_smoother

    # ---------------------------------------------------------------------------
    # 3. snot_score: from snot_anchor capability
    # ---------------------------------------------------------------------------
    snot_score = 1.0 if capabilities.snot_anchor else 0.0

    # ---------------------------------------------------------------------------
    # 4. mechanical_score: from mechanical capabilities
    # ---------------------------------------------------------------------------
    if capabilities.rotational_joint or capabilities.linear_motion or capabilities.drive_transmission:
        mechanical_score = 0.9
    else:
        mechanical_score = 0.0

    # ---------------------------------------------------------------------------
    # 5. decorative_score: from decorative_only capability
    # ---------------------------------------------------------------------------
    if capabilities.decorative_only:
        decorative_score = 1.0
    elif capabilities.transparent_surface:
        decorative_score = 0.7
    elif capabilities.surface_smoother > 0.5:
        decorative_score = 0.5
    else:
        decorative_score = 0.0

    # ---------------------------------------------------------------------------
    # 6. rarity_penalty: based on color availability
    # ---------------------------------------------------------------------------
    # More colors available = less rare
    # Heuristic: parts with < 20 colors are considered rare
    n_colors = len(available_colors)
    if n_colors >= 50:
        rarity_penalty = 0.0  # Very common
    elif n_colors >= 30:
        rarity_penalty = 0.2  # Common
    elif n_colors >= 20:
        rarity_penalty = 0.4  # Moderate
    elif n_colors >= 10:
        rarity_penalty = 0.6  # Uncommon
    else:
        rarity_penalty = 0.8  # Rare

    # ---------------------------------------------------------------------------
    # 7. avg_cost_usd: estimated cost (Phase 1 heuristic)
    # ---------------------------------------------------------------------------
    # Heuristic based on category and size
    if geometry:
        # Rough cost estimate: $0.01 per stud² + $0.005 per plate height
        area = geometry.size_studs[0] * geometry.size_studs[1]
        height = geometry.height_plates
        avg_cost_usd = 0.01 * area + 0.005 * height
        
        # Category adjustments
        if capabilities.large_shell:
            avg_cost_usd *= 3.0  # Large shells are expensive
        elif capabilities.rotational_joint or capabilities.linear_motion:
            avg_cost_usd *= 2.0  # Mechanical parts are expensive
        elif category_id in {135, 133, 137}:  # Technic
            avg_cost_usd *= 1.5
        
        # Clamp to reasonable range
        avg_cost_usd = max(0.02, min(avg_cost_usd, 5.0))
    else:
        # Default: $0.10
        avg_cost_usd = 0.10

    # ---------------------------------------------------------------------------
    # 8. color_availability: number of available colors
    # ---------------------------------------------------------------------------
    color_availability = len(available_colors)

    # ---------------------------------------------------------------------------
    # 9. instruction_complexity: build complexity estimate
    # ---------------------------------------------------------------------------
    # Heuristic: larger parts, mechanical parts, and SNOT parts are more complex
    instruction_complexity = 0.3  # Default
    
    if capabilities.large_shell:
        instruction_complexity = 0.8
    elif capabilities.rotational_joint or capabilities.linear_motion:
        instruction_complexity = 0.7
    elif capabilities.snot_anchor:
        instruction_complexity = 0.6
    elif geometry and max(geometry.size_studs) >= 6:
        instruction_complexity = 0.5
    
    # Clamp to [0, 1]
    instruction_complexity = max(0.0, min(instruction_complexity, 1.0))

    # ---------------------------------------------------------------------------
    # 10. clutch_confidence: connection strength confidence
    # ---------------------------------------------------------------------------
    # Heuristic: standard bricks/plates have high clutch, specialized parts lower
    if capabilities.fragile_or_low_clutch:
        clutch_confidence = 0.3
    elif capabilities.rotational_joint:
        clutch_confidence = 0.7  # Hinges can be loose
    elif capabilities.snot_anchor:
        clutch_confidence = 0.8  # SNOT connections generally good
    elif category_id in {5, 26}:  # Standard brick/plate
        clutch_confidence = 0.95
    else:
        clutch_confidence = 0.85

    # ---------------------------------------------------------------------------
    # 11. style_penalty: kitbash/style mismatch penalty
    # ---------------------------------------------------------------------------
    # Heuristic: specialized parts (aircraft, boats, vehicles) have higher style penalty
    # when used out of context
    style_penalty_categories = {
        3: 0.8,    # Boat
        93: 0.9,   # Aircraft
        479: 0.9,  # Cockpit
        114: 0.8,  # Wing
        131: 0.7,  # Vehicle Base
        99: 0.6,   # Rock
    }
    
    style_penalty = style_penalty_categories.get(category_id, 0.0)
    
    # Decorative parts also have style penalty
    if capabilities.decorative_only:
        style_penalty = max(style_penalty, 0.5)

    return PartScoring(
        structural_score=structural_score,
        surface_score=surface_score,
        snot_score=snot_score,
        mechanical_score=mechanical_score,
        decorative_score=decorative_score,
        rarity_penalty=rarity_penalty,
        avg_cost_usd=avg_cost_usd,
        color_availability=color_availability,
        instruction_complexity=instruction_complexity,
        clutch_confidence=clutch_confidence,
        style_penalty=style_penalty,
    )


# ---------------------------------------------------------------------------
# Cost estimation (future: integrate real market data)
# ---------------------------------------------------------------------------

def estimate_part_cost(
    part_no: str,
    category_id: int,
    size_studs: tuple[int, int],
    height_plates: int,
) -> float:
    """Estimate part cost from market data (Phase 1 stub).

    Future: Integrate with BrickLink price guide API or cached market data.

    Parameters
    ----------
    part_no : str
        BrickLink part number
    category_id : int
        Category ID
    size_studs : tuple[int, int]
        Part size (width, depth)
    height_plates : int
        Part height

    Returns
    -------
    float
        Estimated cost in USD
    """
    # Phase 1: Use heuristic
    area = size_studs[0] * size_studs[1]
    cost = 0.01 * area + 0.005 * height_plates
    
    # Category multipliers
    if category_id in {91, 479, 115, 114}:  # Large shells
        cost *= 3.0
    elif category_id in {22, 40, 136, 138}:  # Mechanical
        cost *= 2.0
    elif category_id in {135, 137}:  # Technic
        cost *= 1.5
    
    return max(0.02, min(cost, 5.0))

