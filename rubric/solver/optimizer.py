"""Multi-objective optimization solver.

**Phase 3 (TDD Task 3.2)**: Main solver that orchestrates the optimization process.

Algorithm from TDD §8:
1. Initialize solver state from target grid
2. While coverage < threshold and budget remaining:
   a. Generate candidates at frontier
   b. Select best candidate (greedy or beam search)
   c. Apply candidate to state
   d. Check constraints
   e. Update frontier
3. Return final solution

Strategies:
- Greedy: Always pick best candidate
- Beam search: Keep top K states, explore each
- Backtracking: Undo bad decisions
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.universe import LegalUniverse
    from rubric.grid.feature_grid import FeatureVoxelGrid
    from rubric.solver.frontier import SolverState, Candidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Search Strategies
# ---------------------------------------------------------------------------

class SearchStrategy(Enum):
    """Search strategy for solver."""
    GREEDY = "greedy"  # Always pick best candidate
    BEAM = "beam"  # Beam search with width K
    BACKTRACK = "backtrack"  # Backtracking search


@dataclass
class SolverConfig:
    """Configuration for solver.

    From TDD §8.3.
    """
    # Termination criteria
    target_coverage: float = 0.95  # Stop when 95% covered
    max_parts: int | None = None  # Maximum number of parts
    max_cost: float | None = None  # Maximum total cost
    max_iterations: int = 1000  # Maximum solver iterations
    
    # Search strategy
    strategy: SearchStrategy = SearchStrategy.GREEDY
    beam_width: int = 5  # For beam search
    
    # Candidate generation
    max_candidates_per_iter: int = 100
    color_palette: list[int] | None = None  # Allowed colors
    
    # Performance
    max_frontier_size: int = 1000
    
    # Logging
    verbose: bool = True


@dataclass
class SolverResult:
    """Result from solver.

    From TDD §8.4.
    """
    # Solution
    final_state: SolverState
    placements: list[Candidate]
    
    # Statistics
    coverage_ratio: float
    n_parts: int
    total_cost: float
    n_iterations: int
    
    # Termination reason
    termination_reason: str  # "coverage", "max_parts", "max_cost", "max_iterations", "no_candidates"
    
    # Success
    success: bool


# ---------------------------------------------------------------------------
# Main Solver
# ---------------------------------------------------------------------------

def solve(
    target_grid: FeatureVoxelGrid,
    legal_universe: LegalUniverse,
    config: SolverConfig | None = None,
) -> SolverResult:
    """Solve for optimal part placement.

    Main entry point for Phase 3 solver.

    Parameters
    ----------
    target_grid : FeatureVoxelGrid
        Target voxel grid to replicate
    legal_universe : LegalUniverse
        Legal parts for this solve
    config : SolverConfig or None
        Solver configuration

    Returns
    -------
    SolverResult
        Solution and statistics
    """
    from rubric.solver.frontier import SolverState, generate_candidates, apply_candidate, compute_frontier
    
    if config is None:
        config = SolverConfig()
    
    logger.info("Starting solver")
    logger.info(f"  Target: {target_grid.shape}, {target_grid.occupancy.sum()} voxels")
    logger.info(f"  Legal universe: {len(legal_universe.parts)} parts")
    logger.info(f"  Strategy: {config.strategy.value}")
    
    # Initialize state
    initial_state = SolverState(
        target_grid=target_grid,
        placements=[],
        occupied_grid=np.zeros_like(target_grid.occupancy, dtype=bool),
        remaining_grid=target_grid.occupancy.copy(),
        frontier_voxels=compute_frontier(target_grid.occupancy, np.zeros_like(target_grid.occupancy, dtype=bool)),
        coverage_ratio=0.0,
        total_cost=0.0,
        n_parts=0,
        legal_universe=legal_universe,
    )
    
    # Run search based on strategy
    if config.strategy == SearchStrategy.GREEDY:
        result = solve_greedy(initial_state, config)
    elif config.strategy == SearchStrategy.BEAM:
        result = solve_beam(initial_state, config)
    else:
        raise ValueError(f"Unsupported strategy: {config.strategy}")
    
    logger.info("Solver finished")
    logger.info(f"  Coverage: {result.coverage_ratio:.1%}")
    logger.info(f"  Parts: {result.n_parts}")
    logger.info(f"  Cost: ${result.total_cost:.2f}")
    logger.info(f"  Iterations: {result.n_iterations}")
    logger.info(f"  Termination: {result.termination_reason}")
    
    return result


def solve_greedy(initial_state: SolverState, config: SolverConfig) -> SolverResult:
    """Greedy solver: always pick best candidate.

    Algorithm from TDD §8.5.

    Parameters
    ----------
    initial_state : SolverState
        Initial solver state
    config : SolverConfig
        Solver configuration

    Returns
    -------
    SolverResult
        Solution
    """
    from rubric.solver.frontier import generate_candidates, apply_candidate
    
    state = initial_state
    iteration = 0
    
    while iteration < config.max_iterations:
        iteration += 1
        
        if config.verbose and iteration % 10 == 0:
            logger.info(f"Iteration {iteration}: coverage={state.coverage_ratio:.1%}, parts={state.n_parts}")
        
        # Check termination criteria
        if state.coverage_ratio >= config.target_coverage:
            return SolverResult(
                final_state=state,
                placements=state.placements,
                coverage_ratio=state.coverage_ratio,
                n_parts=state.n_parts,
                total_cost=state.total_cost,
                n_iterations=iteration,
                termination_reason="coverage",
                success=True,
            )
        
        if config.max_parts and state.n_parts >= config.max_parts:
            return SolverResult(
                final_state=state,
                placements=state.placements,
                coverage_ratio=state.coverage_ratio,
                n_parts=state.n_parts,
                total_cost=state.total_cost,
                n_iterations=iteration,
                termination_reason="max_parts",
                success=state.coverage_ratio >= config.target_coverage,
            )
        
        if config.max_cost and state.total_cost >= config.max_cost:
            return SolverResult(
                final_state=state,
                placements=state.placements,
                coverage_ratio=state.coverage_ratio,
                n_parts=state.n_parts,
                total_cost=state.total_cost,
                n_iterations=iteration,
                termination_reason="max_cost",
                success=state.coverage_ratio >= config.target_coverage,
            )
        
        # Generate candidates
        candidates = generate_candidates(
            state=state,
            max_candidates=config.max_candidates_per_iter,
            color_palette=config.color_palette,
        )
        
        if not candidates:
            logger.warning(f"No candidates found at iteration {iteration}")
            return SolverResult(
                final_state=state,
                placements=state.placements,
                coverage_ratio=state.coverage_ratio,
                n_parts=state.n_parts,
                total_cost=state.total_cost,
                n_iterations=iteration,
                termination_reason="no_candidates",
                success=False,
            )
        
        # Pick best candidate (greedy)
        best_candidate = candidates[0]
        
        # Apply candidate
        state = apply_candidate(state, best_candidate)
    
    # Max iterations reached
    return SolverResult(
        final_state=state,
        placements=state.placements,
        coverage_ratio=state.coverage_ratio,
        n_parts=state.n_parts,
        total_cost=state.total_cost,
        n_iterations=iteration,
        termination_reason="max_iterations",
        success=state.coverage_ratio >= config.target_coverage,
    )


def solve_beam(initial_state: SolverState, config: SolverConfig) -> SolverResult:
    """Beam search solver: keep top K states.

    Algorithm from TDD §8.6.

    Parameters
    ----------
    initial_state : SolverState
        Initial solver state
    config : SolverConfig
        Solver configuration

    Returns
    -------
    SolverResult
        Solution
    """
    from rubric.solver.frontier import generate_candidates, apply_candidate
    
    # Beam: list of (state, score) tuples
    beam = [(initial_state, 0.0)]
    iteration = 0
    
    while iteration < config.max_iterations:
        iteration += 1
        
        if config.verbose and iteration % 10 == 0:
            best_state = beam[0][0]
            logger.info(f"Iteration {iteration}: coverage={best_state.coverage_ratio:.1%}, parts={best_state.n_parts}, beam_size={len(beam)}")
        
        # Check if best state meets termination criteria
        best_state, best_score = beam[0]
        
        if best_state.coverage_ratio >= config.target_coverage:
            return SolverResult(
                final_state=best_state,
                placements=best_state.placements,
                coverage_ratio=best_state.coverage_ratio,
                n_parts=best_state.n_parts,
                total_cost=best_state.total_cost,
                n_iterations=iteration,
                termination_reason="coverage",
                success=True,
            )
        
        # Expand beam
        new_beam = []
        
        for state, score in beam[:config.beam_width]:
            # Generate candidates for this state
            candidates = generate_candidates(
                state=state,
                max_candidates=config.max_candidates_per_iter // config.beam_width,
                color_palette=config.color_palette,
            )
            
            # Apply each candidate to create new states
            for candidate in candidates[:10]:  # Limit expansions per state
                new_state = apply_candidate(state, candidate)
                new_score = new_state.coverage_ratio  # Use coverage as beam score
                new_beam.append((new_state, new_score))
        
        if not new_beam:
            logger.warning(f"Beam exhausted at iteration {iteration}")
            return SolverResult(
                final_state=best_state,
                placements=best_state.placements,
                coverage_ratio=best_state.coverage_ratio,
                n_parts=best_state.n_parts,
                total_cost=best_state.total_cost,
                n_iterations=iteration,
                termination_reason="no_candidates",
                success=False,
            )
        
        # Sort by score and keep top K
        new_beam.sort(key=lambda x: x[1], reverse=True)
        beam = new_beam[:config.beam_width]
    
    # Max iterations reached
    best_state, best_score = beam[0]
    return SolverResult(
        final_state=best_state,
        placements=best_state.placements,
        coverage_ratio=best_state.coverage_ratio,
        n_parts=best_state.n_parts,
        total_cost=best_state.total_cost,
        n_iterations=iteration,
        termination_reason="max_iterations",
        success=best_state.coverage_ratio >= config.target_coverage,
    )

