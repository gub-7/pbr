"""Scale search for finding optimal model scales.

From TDD §16: Scale Search: Fixed, Range, Macro-Aware
From TDD §22 Phase 7.1-7.4: Scale search implementation

This module implements three scale modes:
- Fixed: Single user-specified scale
- Range: Evaluate multiple scales in a range
- Macro-aware: Detect resonant scales where macro parts fit well

Key concepts:
- Bilevel optimization: outer loop chooses scale, inner loop solves placement
- Resonant scales: Scales where large parts align naturally with model features
- Pareto frontier: Multi-objective optimization returns non-dominated solutions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


# ===========================================================================
# Configuration
# ===========================================================================


class ScaleMode(Enum):
    """Scale search mode."""
    FIXED = "fixed"
    RANGE = "range"
    MACRO_AWARE = "macro_aware"


@dataclass
class ScaleSearchConfig:
    """Configuration for scale search.
    
    From TDD §16.3.
    """
    # Mode
    mode: ScaleMode = ScaleMode.FIXED
    
    # Fixed mode
    fixed_studs: Optional[int] = None
    
    # Range mode
    range_min: Optional[int] = None
    range_max: Optional[int] = None
    range_step: int = 2  # Spacing between candidate scales
    
    # Macro-aware mode
    enable_macro_aware: bool = True
    resonance_delta: int = 1  # Add scales ±delta around resonant scales
    
    # Evaluation
    max_scales_to_evaluate: int = 20
    quick_eval_iterations: int = 10  # Fast evaluation iterations per scale
    
    # Pareto frontier
    pareto_objectives: list[str] = field(default_factory=lambda: [
        'fidelity', 'cost', 'part_count', 'stability', 'rarity', 'instructions', 'style'
    ])
    
    # Grid parameters
    stud_pitch_mm: float = 8.0
    plate_height_mm: float = 3.2


# ===========================================================================
# Results
# ===========================================================================


@dataclass
class ScaleResult:
    """Result for a single scale evaluation.
    
    From TDD §16.5.
    """
    scale_studs: int
    
    # Objective scores (lower is better)
    fidelity_error: float
    total_cost_usd: float
    part_count: int
    stability_score: float  # Higher is better, negated for Pareto
    rarity_penalty: float
    instruction_complexity: float
    style_penalty: float
    
    # Solution metadata
    solve_time: float
    converged: bool
    num_placements: int
    
    def __post_init__(self):
        """Convert stability to minimization objective."""
        # Negate stability so all objectives are minimization
        self.stability_score = -self.stability_score
    
    def dominates(self, other: 'ScaleResult', objectives: list[str]) -> bool:
        """Check if this result Pareto-dominates another.

        Returns True if this result is better or equal on all objectives
        and strictly better on at least one.
        """
        # Map objective names to attribute names
        attr_map = {
            'fidelity': 'fidelity_error',
            'cost': 'total_cost_usd',
            'part': 'part_count',
            'part_count': 'part_count',
            'stability': 'stability_score',
            'rarity': 'rarity_penalty',
            'instructions': 'instruction_complexity',
            'style': 'style_penalty',
        }

        better_count = 0
        for obj in objectives:
            attr_name = attr_map.get(obj, obj)
            self_val = getattr(self, attr_name)
            other_val = getattr(other, attr_name)

            if self_val > other_val:
                return False  # Worse on this objective
            elif self_val < other_val:
                better_count += 1

        return better_count > 0  # Better on at least one objective


@dataclass
class ScaleSearchResult:
    """Result of scale search.
    
    From TDD §16.5.
    """
    # Best single scale (minimum fidelity error)
    best_scale: int
    best_result: ScaleResult
    
    # Pareto frontier
    pareto_frontier: list[ScaleResult]
    
    # All evaluated scales
    all_results: list[ScaleResult]
    
    # Search metadata
    total_scales_evaluated: int
    total_search_time: float
    mode: ScaleMode


# ===========================================================================
# Primitive Fit (for macro-aware mode)
# ===========================================================================


@dataclass
class PrimitiveFit:
    """A fitted primitive (cuboid, wedge, cylinder, etc.).
    
    From TDD §8.3.
    """
    # Primitive type
    primitive_type: str  # "cuboid" | "wedge" | "cylinder" | "cone" | "shell"
    
    # Bounding box in voxels
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]
    
    # Size in mm (real-world)
    size_mm: tuple[float, float, float]
    
    # Fitting quality
    fit_energy: float  # Lower is better
    volume_coverage: float  # Fraction of voxels covered
    
    # Matching macro parts (if any)
    matching_parts: list = field(default_factory=list)
    
    @property
    def size_studs(self) -> tuple[int, int, int]:
        """Get size in studs (approximate)."""
        return (
            self.bbox_max[0] - self.bbox_min[0] + 1,
            self.bbox_max[1] - self.bbox_min[1] + 1,
            self.bbox_max[2] - self.bbox_min[2] + 1,
        )


# ===========================================================================
# Scale Generation
# ===========================================================================


def generate_candidate_scales(
    mesh_bounds_mm: tuple[float, float, float],
    config: ScaleSearchConfig,
    primitive_fits: Optional[list[PrimitiveFit]] = None,
) -> list[int]:
    """Generate candidate scales to evaluate.
    
    From TDD §16.3.
    
    Args:
        mesh_bounds_mm: Mesh bounding box in mm (width, depth, height)
        config: Scale search configuration
        primitive_fits: Fitted primitives (for macro-aware mode)
    
    Returns:
        List of candidate scales in studs
    """
    if config.mode == ScaleMode.FIXED:
        if config.fixed_studs is None:
            raise ValueError("fixed_studs required for FIXED mode")
        return [config.fixed_studs]
    
    elif config.mode == ScaleMode.RANGE:
        if config.range_min is None or config.range_max is None:
            raise ValueError("range_min and range_max required for RANGE mode")

        # Uniform sampling
        candidates = list(range(
            config.range_min,
            config.range_max + 1,
            config.range_step
        ))

        # Ensure endpoints are included
        if config.range_min not in candidates:
            candidates.insert(0, config.range_min)
        if config.range_max not in candidates:
            candidates.append(config.range_max)

        # Apply max limit
        if len(candidates) > config.max_scales_to_evaluate:
            # Keep endpoints and evenly sample
            step = len(candidates) // config.max_scales_to_evaluate
            sampled = [candidates[i] for i in range(0, len(candidates), step)]
            if candidates[-1] not in sampled:
                sampled.append(candidates[-1])
            candidates = sampled

        return sorted(set(candidates))
    
    elif config.mode == ScaleMode.MACRO_AWARE:
        if config.range_min is None or config.range_max is None:
            raise ValueError("range_min and range_max required for MACRO_AWARE mode")
        
        # Start with range candidates
        base = list(range(
            config.range_min,
            config.range_max + 1,
            config.range_step
        ))
        
        # Add resonant scales from primitive fits
        resonant = set()
        if primitive_fits and config.enable_macro_aware:
            for prim in primitive_fits:
                # Compute resonant scales for this primitive
                resonant_scales = compute_resonant_scales(
                    prim, mesh_bounds_mm, config
                )
                for s in resonant_scales:
                    if config.range_min <= s <= config.range_max:
                        resonant.add(s)
                        # Add nearby scales
                        for delta in range(-config.resonance_delta, 
                                         config.resonance_delta + 1):
                            if delta != 0:
                                s_nearby = s + delta
                                if config.range_min <= s_nearby <= config.range_max:
                                    resonant.add(s_nearby)
        
        # Combine and sort
        all_scales = sorted(set(base) | resonant)
        
        # Limit to max_scales_to_evaluate
        if len(all_scales) > config.max_scales_to_evaluate:
            # Keep endpoints and evenly sample
            step = len(all_scales) // config.max_scales_to_evaluate
            sampled = [all_scales[i] for i in range(0, len(all_scales), step)]
            if all_scales[-1] not in sampled:
                sampled.append(all_scales[-1])
            all_scales = sampled
        
        return all_scales
    
    else:
        raise ValueError(f"Unknown scale mode: {config.mode}")


def compute_resonant_scales(
    primitive: PrimitiveFit,
    mesh_bounds_mm: tuple[float, float, float],
    config: ScaleSearchConfig,
) -> list[int]:
    """Compute resonant scales where a primitive aligns with macro parts.
    
    From TDD §16.4.
    
    Args:
        primitive: Fitted primitive
        mesh_bounds_mm: Mesh bounding box in mm
        config: Scale search configuration
    
    Returns:
        List of resonant scales in studs
    """
    resonant_scales = []
    
    # Get primitive size as fraction of mesh
    mesh_max_dim = max(mesh_bounds_mm)
    prim_max_dim = max(primitive.size_mm)
    fraction = prim_max_dim / mesh_max_dim if mesh_max_dim > 0 else 0
    
    # For each matching macro part
    for part in primitive.matching_parts:
        # Get part size in studs
        if hasattr(part, 'geometry') and hasattr(part.geometry, 'bounding_box'):
            part_size_studs = max(part.geometry.bounding_box)
        elif hasattr(part, 'size_studs'):
            part_size_studs = max(part.size_studs)
        else:
            continue
        
        # Compute resonant scale
        # At scale s, primitive spans fraction * s studs
        # We want fraction * s ≈ part_size_studs
        # So s* = part_size_studs / fraction
        if fraction > 0:
            resonant_scale = int(round(part_size_studs / fraction))
            resonant_scales.append(resonant_scale)
    
    return resonant_scales


# ===========================================================================
# Pareto Frontier
# ===========================================================================


def pareto_filter(
    results: list[ScaleResult],
    objectives: list[str],
) -> list[ScaleResult]:
    """Filter to Pareto-optimal results.
    
    From TDD §16.5.
    
    Args:
        results: All scale results
        objectives: Objectives to consider
    
    Returns:
        Pareto-optimal results (non-dominated)
    """
    pareto = []
    
    for r in results:
        dominated = False
        for other in results:
            if other is r:
                continue
            if other.dominates(r, objectives):
                dominated = True
                break
        
        if not dominated:
            pareto.append(r)
    
    return pareto


# ===========================================================================
# Scale Evaluation
# ===========================================================================


def evaluate_scale(
    scale_studs: int,
    mesh_bounds_mm: tuple[float, float, float],
    config: ScaleSearchConfig,
    # Placeholder for actual solver integration
    solver_callback=None,
) -> ScaleResult:
    """Evaluate a single scale.
    
    This is a placeholder that would integrate with the actual solver.
    In Phase 8, this will call the full pipeline at the given scale.
    
    Args:
        scale_studs: Scale to evaluate
        mesh_bounds_mm: Mesh bounding box in mm
        config: Scale search configuration
        solver_callback: Optional callback to actual solver
    
    Returns:
        Scale evaluation result
    """
    import time
    start_time = time.time()
    
    # Placeholder: In Phase 8, this will voxelize, generate candidates,
    # solve, and return actual metrics
    
    # For now, return dummy results
    solve_time = time.time() - start_time
    
    return ScaleResult(
        scale_studs=scale_studs,
        fidelity_error=0.1,  # Placeholder
        total_cost_usd=10.0,  # Placeholder
        part_count=100,  # Placeholder
        stability_score=0.8,  # Placeholder (will be negated)
        rarity_penalty=0.05,  # Placeholder
        instruction_complexity=50.0,  # Placeholder
        style_penalty=0.02,  # Placeholder
        solve_time=solve_time,
        converged=True,
        num_placements=100,
    )


def search_scales(
    mesh_bounds_mm: tuple[float, float, float],
    config: ScaleSearchConfig,
    primitive_fits: Optional[list[PrimitiveFit]] = None,
    solver_callback=None,
) -> ScaleSearchResult:
    """Search for optimal scale(s).
    
    From TDD §16.2-16.5.
    
    Args:
        mesh_bounds_mm: Mesh bounding box in mm
        config: Scale search configuration
        primitive_fits: Fitted primitives (for macro-aware mode)
        solver_callback: Optional callback to actual solver
    
    Returns:
        Scale search result with best scale and Pareto frontier
    """
    import time
    start_time = time.time()
    
    # Generate candidate scales
    candidate_scales = generate_candidate_scales(
        mesh_bounds_mm, config, primitive_fits
    )
    
    # Evaluate each scale
    all_results = []
    for scale in candidate_scales:
        result = evaluate_scale(
            scale, mesh_bounds_mm, config, solver_callback
        )
        all_results.append(result)
    
    # Find best scale (minimum fidelity error)
    best_result = min(all_results, key=lambda r: r.fidelity_error)
    
    # Compute Pareto frontier
    pareto_frontier = pareto_filter(all_results, config.pareto_objectives)
    
    total_time = time.time() - start_time
    
    return ScaleSearchResult(
        best_scale=best_result.scale_studs,
        best_result=best_result,
        pareto_frontier=pareto_frontier,
        all_results=all_results,
        total_scales_evaluated=len(all_results),
        total_search_time=total_time,
        mode=config.mode,
    )

