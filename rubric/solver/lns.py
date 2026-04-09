"""Large Neighborhood Search (LNS) for iterative solution improvement.

From TDD §15: Large Neighborhood Search (LNS)
From TDD §22 Phase 6: Local Repair + LNS (Weeks 13-15)

Large Neighborhood Search is a metaheuristic that:
1. Takes a good initial solution
2. Iteratively destroys neighborhoods (removes placements)
3. Re-optimizes destroyed regions using exact local repair (CP-SAT)
4. Accepts improvements or uses simulated annealing
5. Adapts strategy selection based on success rates

The key advantage over global re-optimization is that LNS preserves most of
a good solution while allowing exact repairs in targeted regions.
"""

from dataclasses import dataclass, field
from typing import List, Set, Optional, Dict, Tuple
from enum import Enum
import numpy as np
import random
import time
import logging

from rubric.solver.frontier import Candidate
from rubric.solver.local_repair import (
    LocalRepairEngine,
    LocalRepairConfig,
    LocalRepairResult,
    RepairStatus,
)
from rubric.solver.objective import (
    ObjectiveWeights,
    compute_solution_objective,
    compute_candidate_objective,
)
from rubric.grid.feature_grid import FeatureVoxelGrid
from rubric.catalog.universe import LegalUniverse


logger = logging.getLogger(__name__)


class DestroyStrategy(Enum):
    """Strategy for selecting which placements to destroy.
    
    From TDD §15.3: Destroy Strategies.
    """
    WORST_FIDELITY = "worst_fidelity"          # Region with highest shape error
    WORST_STRUCTURE = "worst_structure"         # Region with structural stress
    HIGHEST_COST = "highest_cost"              # Region with most expensive parts
    RANDOM_REGION = "random_region"            # Random bounded box
    INSTRUCTION_FAILURE = "instruction_failure" # Region causing build issues
    UGLY_PARTS = "ugly_parts"                  # Region with high style penalty
    SYMMETRY_BREAK = "symmetry_break"          # Region breaking detected symmetry


@dataclass
class LNSConfig:
    """Configuration for Large Neighborhood Search.
    
    From TDD §15: LNS Configuration.
    """
    # Main parameters
    max_iterations: int = 50                   # Maximum LNS iterations
    time_limit_sec: float = 120.0              # Total time budget
    destroy_size: int = 50                     # Max placements to destroy per iteration
    
    # Local repair configuration
    repair_time_limit_sec: float = 10.0        # Time per local repair
    repair_config: Optional[LocalRepairConfig] = None
    
    # Strategy selection
    strategies: List[DestroyStrategy] = field(default_factory=lambda: [
        DestroyStrategy.WORST_FIDELITY,
        DestroyStrategy.HIGHEST_COST,
        DestroyStrategy.WORST_STRUCTURE,
        DestroyStrategy.RANDOM_REGION,
        DestroyStrategy.UGLY_PARTS,
    ])
    use_adaptive_selection: bool = True        # Use adaptive strategy selection
    
    # Acceptance criterion
    use_simulated_annealing: bool = False      # Accept worse solutions probabilistically
    initial_temperature: float = 0.1           # Starting temperature (as fraction of objective)
    
    # Adaptive sizing
    adaptive_destroy_size: bool = True         # Adjust destroy_size based on success
    min_destroy_size: int = 10                 # Minimum destroy size
    max_destroy_size: int = 100                # Maximum destroy size
    
    # Objective weights
    weights: Optional[ObjectiveWeights] = None
    
    # Logging
    verbose: bool = False                      # Print progress


@dataclass
class LNSIteration:
    """Record of a single LNS iteration."""
    iteration: int
    strategy: DestroyStrategy
    destroy_size: int
    num_destroyed: int
    repair_status: RepairStatus
    repair_time_sec: float
    objective_before: float
    objective_after: float
    improvement: float
    accepted: bool
    best_objective: float


@dataclass
class LNSResult:
    """Result from Large Neighborhood Search.
    
    From TDD §15: LNS Output.
    """
    # Solution
    selected_candidates: List[Candidate]
    selection_array: np.ndarray
    
    # Objective
    initial_objective: float
    final_objective: float
    best_objective: float
    total_improvement: float
    
    # Statistics
    num_iterations: int
    num_improvements: int
    num_accepted: int
    total_time_sec: float
    
    # Iteration history
    iterations: List[LNSIteration]
    
    # Strategy statistics
    strategy_attempts: Dict[DestroyStrategy, int]
    strategy_successes: Dict[DestroyStrategy, int]


class AdaptiveLNS:
    """Adaptive strategy selection for LNS.
    
    From TDD §15.4: Adaptive Strategy Selection.
    
    Tracks success rates of each destroy strategy and adjusts selection
    probabilities dynamically. Successful strategies get higher weights,
    unsuccessful strategies decay.
    """
    
    def __init__(self, strategies: List[DestroyStrategy]):
        """Initialize adaptive strategy selector.
        
        Args:
            strategies: List of available strategies
        """
        self.strategies = strategies
        self.weights = {s: 1.0 for s in strategies}
        self.successes = {s: 0 for s in strategies}
        self.attempts = {s: 0 for s in strategies}
    
    def select_strategy(self) -> DestroyStrategy:
        """Select a strategy probabilistically based on weights.
        
        Returns:
            Selected strategy
        """
        total = sum(self.weights.values())
        if total == 0:
            # All weights decayed to zero, reset
            self.weights = {s: 1.0 for s in self.strategies}
            total = len(self.strategies)
        
        probs = [self.weights[s] / total for s in self.strategies]
        return random.choices(self.strategies, weights=probs)[0]
    
    def update(self, strategy: DestroyStrategy, improved: bool):
        """Update weights based on strategy performance.
        
        Args:
            strategy: Strategy that was used
            improved: Whether it led to improvement
        """
        self.attempts[strategy] += 1
        
        if improved:
            self.successes[strategy] += 1
            self.weights[strategy] *= 1.1  # Reward: 10% increase
        else:
            self.weights[strategy] *= 0.95  # Decay: 5% decrease
        
        # Prevent weights from becoming too extreme
        self.weights[strategy] = max(0.1, min(10.0, self.weights[strategy]))
    
    def get_statistics(self) -> Dict[DestroyStrategy, Dict[str, float]]:
        """Get statistics for each strategy.
        
        Returns:
            Dictionary of statistics per strategy
        """
        stats = {}
        for strategy in self.strategies:
            attempts = self.attempts[strategy]
            successes = self.successes[strategy]
            success_rate = successes / attempts if attempts > 0 else 0.0
            
            stats[strategy] = {
                "attempts": attempts,
                "successes": successes,
                "success_rate": success_rate,
                "weight": self.weights[strategy],
            }
        
        return stats


def select_destroy_set(
    candidates: List[Candidate],
    selection: np.ndarray,
    feature_grid: FeatureVoxelGrid,
    strategy: DestroyStrategy,
    destroy_size: int,
    weights: Optional[ObjectiveWeights] = None,
) -> Set[int]:
    """Select candidates to destroy based on strategy.
    
    From TDD §15.3: Destroy Set Selection.
    
    Args:
        candidates: List of all candidates
        selection: Current solution (binary array)
        feature_grid: Feature grid for scoring
        strategy: Destroy strategy to use
        destroy_size: Maximum number to destroy
        weights: Objective weights
        
    Returns:
        Set of candidate indices to destroy
    """
    if weights is None:
        weights = ObjectiveWeights()
    
    # Get selected candidates
    selected_indices = [i for i in range(len(candidates)) if selection[i]]
    
    if not selected_indices:
        return set()
    
    # Limit destroy size
    actual_destroy_size = min(destroy_size, len(selected_indices))
    
    if strategy == DestroyStrategy.WORST_FIDELITY:
        return _destroy_worst_fidelity(
            candidates, selected_indices, feature_grid, actual_destroy_size, weights
        )
    
    elif strategy == DestroyStrategy.HIGHEST_COST:
        return _destroy_highest_cost(
            candidates, selected_indices, actual_destroy_size
        )
    
    elif strategy == DestroyStrategy.WORST_STRUCTURE:
        return _destroy_worst_structure(
            candidates, selected_indices, feature_grid, actual_destroy_size
        )
    
    elif strategy == DestroyStrategy.RANDOM_REGION:
        return _destroy_random_region(
            candidates, selected_indices, actual_destroy_size
        )
    
    elif strategy == DestroyStrategy.UGLY_PARTS:
        return _destroy_ugly_parts(
            candidates, selected_indices, feature_grid, actual_destroy_size, weights
        )
    
    elif strategy == DestroyStrategy.INSTRUCTION_FAILURE:
        # Simplified: treat as random for now
        return _destroy_random_region(
            candidates, selected_indices, actual_destroy_size
        )
    
    elif strategy == DestroyStrategy.SYMMETRY_BREAK:
        # Simplified: treat as random for now
        return _destroy_random_region(
            candidates, selected_indices, actual_destroy_size
        )
    
    else:
        # Default: random
        return set(random.sample(selected_indices, actual_destroy_size))


def _destroy_worst_fidelity(
    candidates: List[Candidate],
    selected_indices: List[int],
    feature_grid: FeatureVoxelGrid,
    destroy_size: int,
    weights: ObjectiveWeights,
) -> Set[int]:
    """Destroy candidates with worst shape fidelity.
    
    Args:
        candidates: All candidates
        selected_indices: Selected candidate indices
        feature_grid: Feature grid
        destroy_size: Number to destroy
        weights: Objective weights
        
    Returns:
        Indices to destroy
    """
    # Score each candidate by fidelity error
    scores = []
    for idx in selected_indices:
        candidate = candidates[idx]
        terms = compute_candidate_objective(candidate, feature_grid, weights)
        # Higher surface_fidelity_error = worse fidelity
        fidelity_error = -terms.surface_fidelity  # Negative because we want high error
        scores.append((idx, fidelity_error))
    
    # Sort by worst fidelity (highest error)
    scores.sort(key=lambda x: x[1], reverse=True)
    
    return set(idx for idx, _ in scores[:destroy_size])


def _destroy_highest_cost(
    candidates: List[Candidate],
    selected_indices: List[int],
    destroy_size: int,
) -> Set[int]:
    """Destroy most expensive candidates.
    
    Args:
        candidates: All candidates
        selected_indices: Selected candidate indices
        destroy_size: Number to destroy
        
    Returns:
        Indices to destroy
    """
    scores = [(idx, candidates[idx].part.cost) for idx in selected_indices]
    scores.sort(key=lambda x: x[1], reverse=True)
    return set(idx for idx, _ in scores[:destroy_size])


def _destroy_worst_structure(
    candidates: List[Candidate],
    selected_indices: List[int],
    feature_grid: FeatureVoxelGrid,
    destroy_size: int,
) -> Set[int]:
    """Destroy candidates with worst structural properties.
    
    Args:
        candidates: All candidates
        selected_indices: Selected candidate indices
        feature_grid: Feature grid
        destroy_size: Number to destroy
        
    Returns:
        Indices to destroy
    """
    # Score by structural issues (cantilever, weak support, etc.)
    scores = []
    for idx in selected_indices:
        candidate = candidates[idx]
        
        # Candidates high up with small footprint = structurally weak
        z_height = candidate.position[2]
        part_volume = np.prod(candidate.part.size_studs) * candidate.part.height_plates
        
        # Higher score = worse structure
        structural_score = z_height / max(1, part_volume)
        scores.append((idx, structural_score))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    return set(idx for idx, _ in scores[:destroy_size])


def _destroy_random_region(
    candidates: List[Candidate],
    selected_indices: List[int],
    destroy_size: int,
) -> Set[int]:
    """Destroy a random spatial region.
    
    Args:
        candidates: All candidates
        selected_indices: Selected candidate indices
        destroy_size: Number to destroy
        
    Returns:
        Indices to destroy
    """
    if not selected_indices:
        return set()
    
    # Pick a random center
    center_idx = random.choice(selected_indices)
    center_pos = candidates[center_idx].position
    
    # Find candidates within a margin
    margin = 5  # studs
    
    nearby = []
    for idx in selected_indices:
        pos = candidates[idx].position
        dist = np.linalg.norm(np.array(pos) - np.array(center_pos))
        if dist <= margin:
            nearby.append(idx)
    
    # If not enough nearby, expand
    if len(nearby) < destroy_size:
        # Add more random candidates
        remaining = [idx for idx in selected_indices if idx not in nearby]
        additional = min(destroy_size - len(nearby), len(remaining))
        nearby.extend(random.sample(remaining, additional))
    
    return set(nearby[:destroy_size])


def _destroy_ugly_parts(
    candidates: List[Candidate],
    selected_indices: List[int],
    feature_grid: FeatureVoxelGrid,
    destroy_size: int,
    weights: ObjectiveWeights,
) -> Set[int]:
    """Destroy candidates with poor aesthetic properties.
    
    Args:
        candidates: All candidates
        selected_indices: Selected candidate indices
        feature_grid: Feature grid
        destroy_size: Number to destroy
        weights: Objective weights
        
    Returns:
        Indices to destroy
    """
    # Score by aesthetic penalty
    scores = []
    for idx in selected_indices:
        candidate = candidates[idx]
        terms = compute_candidate_objective(candidate, feature_grid, weights)
        
        # Higher aesthetic penalty = uglier
        aesthetic_score = -terms.aesthetic  # Negative for high penalty
        scores.append((idx, aesthetic_score))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    return set(idx for idx, _ in scores[:destroy_size])


def run_lns(
    candidates: List[Candidate],
    initial_selection: np.ndarray,
    feature_grid: FeatureVoxelGrid,
    legal_universe: LegalUniverse,
    config: Optional[LNSConfig] = None,
) -> LNSResult:
    """Run Large Neighborhood Search to improve solution.
    
    From TDD §15: LNS Main Loop (Appendix C.4).
    
    Algorithm:
    1. Start with initial solution
    2. Loop:
       a. Select destroy strategy (adaptive or fixed)
       b. Select neighborhood to destroy
       c. Freeze remaining candidates
       d. Exact local repair with CP-SAT
       e. Evaluate new solution
       f. Accept if improved (or by simulated annealing)
       g. Update adaptive weights
    3. Return best solution found
    
    Args:
        candidates: List of all candidates
        initial_selection: Initial solution (binary array)
        feature_grid: Feature voxel grid
        legal_universe: Legal part universe
        config: LNS configuration
        
    Returns:
        LNSResult with improved solution
    """
    if config is None:
        config = LNSConfig()
    
    if config.weights is None:
        config.weights = ObjectiveWeights()
    
    # Initialize
    start_time = time.time()
    
    # Current and best solutions
    current_selection = initial_selection.copy()
    best_selection = initial_selection.copy()
    
    # Compute initial objective
    initial_terms = compute_solution_objective(
        candidates, initial_selection, feature_grid, config.weights
    )
    initial_objective = initial_terms.total()
    best_objective = initial_objective
    current_objective = initial_objective
    
    # Adaptive strategy selection
    adaptive = None
    if config.use_adaptive_selection:
        adaptive = AdaptiveLNS(config.strategies)
    
    # Temperature for simulated annealing
    temperature = config.initial_temperature * abs(initial_objective)
    
    # Statistics
    iterations_data = []
    num_improvements = 0
    num_accepted = 0
    
    # Current destroy size
    destroy_size = config.destroy_size
    
    # Setup local repair
    repair_config = config.repair_config or LocalRepairConfig(
        time_limit_sec=config.repair_time_limit_sec,
        weights=config.weights,
    )
    repair_engine = LocalRepairEngine(repair_config)
    
    if config.verbose:
        logger.info(f"LNS: Starting with objective {initial_objective:.4f}")
    
    # Main LNS loop
    for iteration in range(config.max_iterations):
        # Check time limit
        elapsed = time.time() - start_time
        if elapsed > config.time_limit_sec:
            if config.verbose:
                logger.info(f"LNS: Time limit reached at iteration {iteration}")
            break
        
        # Select strategy
        if adaptive:
            strategy = adaptive.select_strategy()
        else:
            strategy = random.choice(config.strategies)
        
        # Select destroy set
        destroy_indices = select_destroy_set(
            candidates,
            current_selection,
            feature_grid,
            strategy,
            destroy_size,
            config.weights,
        )
        
        if not destroy_indices:
            if config.verbose:
                logger.warning(f"LNS iter {iteration}: No candidates to destroy")
            continue
        
        # Perform local repair
        repair_start = time.time()
        repair_result = repair_engine.repair(
            candidates,
            current_selection,
            destroy_indices,
            feature_grid,
            legal_universe,
        )
        repair_time = time.time() - repair_start
        
        # Extract new selection
        new_selection = np.zeros_like(current_selection)
        for candidate in repair_result.selected_candidates:
            # Find index of this candidate
            for i, c in enumerate(candidates):
                if c is candidate:
                    new_selection[i] = True
                    break
        
        new_objective = repair_result.objective_value
        improvement = new_objective - current_objective
        
        # Acceptance criterion
        accepted = False
        
        if improvement > 0:
            # Improvement: always accept
            accepted = True
            num_improvements += 1
        elif config.use_simulated_annealing and temperature > 0:
            # Simulated annealing: accept with probability
            acceptance_prob = np.exp(improvement / temperature)
            if random.random() < acceptance_prob:
                accepted = True
        
        if accepted:
            current_selection = new_selection
            current_objective = new_objective
            num_accepted += 1
            
            # Update best
            if new_objective > best_objective:
                best_selection = new_selection.copy()
                best_objective = new_objective
                
                if config.verbose:
                    logger.info(
                        f"LNS iter {iteration}: New best {best_objective:.4f} "
                        f"(+{best_objective - initial_objective:.4f}) "
                        f"via {strategy.name}"
                    )
        
        # Update adaptive weights
        if adaptive:
            adaptive.update(strategy, improvement > 0)
        
        # Adaptive destroy size
        if config.adaptive_destroy_size:
            if improvement > 0:
                # Success: decrease size (intensify)
                destroy_size = max(
                    config.min_destroy_size,
                    int(destroy_size * 0.9)
                )
            else:
                # Failure: increase size (diversify)
                destroy_size = min(
                    config.max_destroy_size,
                    int(destroy_size * 1.1)
                )
        
        # Update temperature
        if config.use_simulated_annealing:
            temperature *= (1 - (iteration + 1) / config.max_iterations)
        
        # Record iteration
        iteration_data = LNSIteration(
            iteration=iteration,
            strategy=strategy,
            destroy_size=destroy_size,
            num_destroyed=len(destroy_indices),
            repair_status=repair_result.status,
            repair_time_sec=repair_time,
            objective_before=current_objective - improvement,
            objective_after=new_objective,
            improvement=improvement,
            accepted=accepted,
            best_objective=best_objective,
        )
        iterations_data.append(iteration_data)
    
    total_time = time.time() - start_time
    
    # Extract best solution candidates
    best_candidates = [
        candidates[i] for i in range(len(candidates)) if best_selection[i]
    ]
    
    # Strategy statistics
    strategy_attempts = {}
    strategy_successes = {}
    
    if adaptive:
        stats = adaptive.get_statistics()
        for strategy, stat in stats.items():
            strategy_attempts[strategy] = stat["attempts"]
            strategy_successes[strategy] = stat["successes"]
    else:
        for strategy in config.strategies:
            strategy_attempts[strategy] = 0
            strategy_successes[strategy] = 0
        
        for iter_data in iterations_data:
            strategy_attempts[iter_data.strategy] += 1
            if iter_data.improvement > 0:
                strategy_successes[iter_data.strategy] += 1
    
    if config.verbose:
        logger.info(
            f"LNS: Completed {len(iterations_data)} iterations in {total_time:.2f}s. "
            f"Initial: {initial_objective:.4f}, "
            f"Final: {best_objective:.4f}, "
            f"Improvement: {best_objective - initial_objective:.4f}"
        )
    
    return LNSResult(
        selected_candidates=best_candidates,
        selection_array=best_selection,
        initial_objective=initial_objective,
        final_objective=best_objective,
        best_objective=best_objective,
        total_improvement=best_objective - initial_objective,
        num_iterations=len(iterations_data),
        num_improvements=num_improvements,
        num_accepted=num_accepted,
        total_time_sec=total_time,
        iterations=iterations_data,
        strategy_attempts=strategy_attempts,
        strategy_successes=strategy_successes,
    )

