"""Column generation framework with FFT-based pricing.

From TDD §11: Column Generation / Branch-and-Price
From TDD §12: FFT-Based Translation Scoring
From TDD §22 Phase 4.5-4.6: Column generation framework, pricing subproblem with FFT

Column generation is a technique to handle large candidate pools efficiently:
1. Start with a restricted master problem (RMP) with a small subset of candidates
2. Solve RMP to get dual variables (shadow prices)
3. Solve pricing subproblem to find new candidates with negative reduced cost
4. Add promising candidates to RMP and repeat
5. When no more improving candidates found, optimal solution reached

The pricing subproblem uses FFT to efficiently score all translations of a part:
- Compute 3D FFT of target grid features
- Compute 3D FFT of part geometry
- Use convolution theorem: correlation = IFFT(FFT(target) * conj(FFT(part)))
- Extract best translation positions from correlation result
"""

from dataclasses import dataclass, field
from typing import List, Set, Tuple, Optional, Dict
import numpy as np

try:
    import scipy.fft as fft
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    fft = None

from rubric.solver.frontier import Candidate
from rubric.solver.master import MasterSolver, MasterSolverConfig, MasterSolverResult, SolverStatus
from rubric.solver.objective import ObjectiveWeights, compute_candidate_objective
from rubric.grid.feature_grid import FeatureVoxelGrid
from rubric.catalog.catalog import PartDef
from rubric.catalog.universe import LegalUniverse


@dataclass
class ColumnGenerationConfig:
    """Configuration for column generation.
    
    From TDD §11.2: Column generation parameters.
    """
    # Column generation parameters
    max_iterations: int = 100          # Max CG iterations
    min_reduced_cost: float = -0.01    # Stop when no candidates with reduced cost < this
    max_candidates_per_iteration: int = 100  # Max new candidates to add per iteration
    initial_candidate_pool_size: int = 1000  # Size of initial RMP
    
    # Pricing subproblem
    use_fft_pricing: bool = True       # Use FFT for fast translation scoring
    fft_resolution: int = 1            # Voxel resolution for FFT (1 = full resolution)
    num_best_translations: int = 50    # Number of best translations to consider per part
    num_rotations: int = 4             # Number of rotations to try (0, 90, 180, 270)
    
    # Master problem config
    master_config: MasterSolverConfig = field(default_factory=MasterSolverConfig)
    
    # Stopping criteria
    max_time_sec: float = 600.0        # Max total time
    improvement_threshold: float = 0.001  # Stop if objective improvement < this
    
    # Advanced
    use_stabilization: bool = True     # Use dual stabilization
    use_heuristic_pricing: bool = True  # Use heuristic pricing before exact
    parallel_pricing: bool = False     # Parallelize pricing (not implemented yet)


@dataclass
class ColumnGenerationResult:
    """Result from column generation."""
    master_result: MasterSolverResult
    num_iterations: int
    total_candidates_generated: int
    final_pool_size: int
    total_time_sec: float
    pricing_time_sec: float
    master_time_sec: float
    converged: bool


class FFTPricer:
    """FFT-based pricing subproblem solver.
    
    Uses FFT convolution to efficiently score all translations of a part.
    """
    
    def __init__(self, config: ColumnGenerationConfig):
        """Initialize FFT pricer.
        
        Args:
            config: Column generation configuration
        """
        self.config = config
        
        if not HAS_SCIPY:
            raise ImportError(
                "SciPy is required for FFT pricing. "
                "Install with: pip install scipy"
            )
    
    def price_part(
        self,
        part: PartDef,
        target_grid: FeatureVoxelGrid,
        dual_values: np.ndarray,
        weights: ObjectiveWeights,
    ) -> List[Candidate]:
        """Find best placements for a part using FFT.
        
        Args:
            part: Part to place
            target_grid: Target voxel grid
            dual_values: Dual variables from RMP (one per voxel)
            weights: Objective weights
            
        Returns:
            List of promising candidates with negative reduced cost
        """
        candidates = []
        
        # Try each rotation
        for rotation in range(self.config.num_rotations):
            if rotation not in part.geometry.occupancy_masks:
                continue
            
            # Get part mask for this rotation
            part_mask = part.geometry.occupancy_masks[rotation]
            
            # Compute correlation using FFT
            correlation = self._compute_fft_correlation(
                target_grid.occupancy,
                part_mask,
            )
            
            # Find best translation positions
            best_positions = self._extract_best_positions(
                correlation,
                self.config.num_best_translations,
            )
            
            # Create candidates for best positions
            for pos in best_positions:
                candidate = Candidate(
                    part=part,
                    position=np.array(pos, dtype=np.int32),
                    rotation=rotation,
                    color=0,  # Color assignment comes later
                )
                
                # Compute reduced cost
                reduced_cost = self._compute_reduced_cost(
                    candidate,
                    target_grid,
                    dual_values,
                    weights,
                )
                
                # Only add if reduced cost is negative (improving)
                if reduced_cost < self.config.min_reduced_cost:
                    candidates.append(candidate)
        
        return candidates
    
    def _compute_fft_correlation(
        self,
        target: np.ndarray,
        part_mask: np.ndarray,
    ) -> np.ndarray:
        """Compute correlation between target and part using FFT.
        
        Uses the convolution theorem: correlation = IFFT(FFT(A) * conj(FFT(B)))
        
        Args:
            target: Target occupancy grid
            part_mask: Part occupancy mask
            
        Returns:
            Correlation array (same shape as target)
        """
        # Pad part mask to same size as target
        padded_mask = np.zeros(target.shape, dtype=float)
        padded_mask[:part_mask.shape[0], :part_mask.shape[1], :part_mask.shape[2]] = part_mask
        
        # Compute FFTs
        target_fft = fft.fftn(target.astype(float))
        mask_fft = fft.fftn(padded_mask)
        
        # Correlation via convolution theorem
        correlation_fft = target_fft * np.conj(mask_fft)
        correlation = np.real(fft.ifftn(correlation_fft))
        
        return correlation
    
    def _extract_best_positions(
        self,
        correlation: np.ndarray,
        num_best: int,
    ) -> List[Tuple[int, int, int]]:
        """Extract top positions from correlation array.
        
        Args:
            correlation: Correlation scores
            num_best: Number of best positions to extract
            
        Returns:
            List of (x, y, z) positions
        """
        # Flatten and argsort
        flat_correlation = correlation.flatten()
        best_indices = np.argsort(flat_correlation)[-num_best:][::-1]
        
        # Convert flat indices to 3D coordinates
        positions = []
        for idx in best_indices:
            z = idx // (correlation.shape[0] * correlation.shape[1])
            remainder = idx % (correlation.shape[0] * correlation.shape[1])
            y = remainder // correlation.shape[0]
            x = remainder % correlation.shape[0]
            positions.append((x, y, z))
        
        return positions
    
    def _compute_reduced_cost(
        self,
        candidate: Candidate,
        target_grid: FeatureVoxelGrid,
        dual_values: np.ndarray,
        weights: ObjectiveWeights,
    ) -> float:
        """Compute reduced cost for a candidate.
        
        Reduced cost = objective coefficient - sum of dual values for covered voxels
        
        Args:
            candidate: Candidate placement
            target_grid: Target voxel grid
            dual_values: Dual variables from RMP
            weights: Objective weights
            
        Returns:
            Reduced cost (negative = improving)
        """
        # Compute objective coefficient
        terms = compute_candidate_objective(candidate, target_grid, weights)
        objective_coeff = terms.total()
        
        # Compute sum of dual values
        part = candidate.part
        mask = part.geometry.occupancy_masks[candidate.rotation]
        pos = candidate.position
        
        dual_sum = 0.0
        for dz in range(mask.shape[2]):
            for dy in range(mask.shape[1]):
                for dx in range(mask.shape[0]):
                    if not mask[dx, dy, dz]:
                        continue
                    
                    x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                    
                    if (0 <= x < dual_values.shape[0] and
                        0 <= y < dual_values.shape[1] and
                        0 <= z < dual_values.shape[2]):
                        dual_sum += dual_values[x, y, z]
        
        return objective_coeff - dual_sum


class ColumnGenerationSolver:
    """Column generation solver for large-scale optimization.
    
    From TDD §11: Column Generation / Branch-and-Price.
    """
    
    def __init__(self, config: ColumnGenerationConfig):
        """Initialize column generation solver.
        
        Args:
            config: Column generation configuration
        """
        self.config = config
        self.pricer = FFTPricer(config) if config.use_fft_pricing else None
    
    def solve(
        self,
        initial_candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
        legal_universe: LegalUniverse,
    ) -> ColumnGenerationResult:
        """Solve using column generation.
        
        Args:
            initial_candidates: Initial pool of candidates
            target_grid: Target voxel grid
            legal_universe: Legal part universe
            
        Returns:
            ColumnGenerationResult with optimal solution
        """
        import time
        start_time = time.time()
        
        # Initialize with subset of candidates
        active_candidates = initial_candidates[:self.config.initial_candidate_pool_size]
        total_candidates_generated = len(active_candidates)
        
        pricing_time = 0.0
        master_time = 0.0
        
        # Column generation loop
        for iteration in range(self.config.max_iterations):
            # Check time limit
            if time.time() - start_time > self.config.max_time_sec:
                break
            
            # Solve restricted master problem
            master_start = time.time()
            master_solver = MasterSolver(self.config.master_config)
            master_result = master_solver.solve(
                active_candidates,
                target_grid,
                legal_universe,
            )
            master_time += time.time() - master_start
            
            if master_result.status not in [SolverStatus.OPTIMAL, SolverStatus.FEASIBLE]:
                break
            
            # Extract dual values (shadow prices)
            dual_values = self._extract_dual_values(
                master_solver,
                target_grid,
            )
            
            # Solve pricing subproblem
            pricing_start = time.time()
            new_candidates = self._solve_pricing(
                legal_universe,
                target_grid,
                dual_values,
            )
            pricing_time += time.time() - pricing_start
            
            # Check convergence
            if len(new_candidates) == 0:
                # No improving candidates found, optimal!
                converged = True
                break
            
            # Add new candidates to active set
            active_candidates.extend(new_candidates)
            total_candidates_generated += len(new_candidates)
        else:
            converged = False
        
        total_time = time.time() - start_time
        
        # Final solve with all candidates
        final_master_start = time.time()
        final_master = MasterSolver(self.config.master_config)
        final_result = final_master.solve(
            active_candidates,
            target_grid,
            legal_universe,
        )
        master_time += time.time() - final_master_start
        
        return ColumnGenerationResult(
            master_result=final_result,
            num_iterations=iteration + 1,
            total_candidates_generated=total_candidates_generated,
            final_pool_size=len(active_candidates),
            total_time_sec=total_time,
            pricing_time_sec=pricing_time,
            master_time_sec=master_time,
            converged=converged,
        )
    
    def _extract_dual_values(
        self,
        master_solver: MasterSolver,
        target_grid: FeatureVoxelGrid,
    ) -> np.ndarray:
        """Extract dual variables from master problem.
        
        Args:
            master_solver: Solved master problem
            target_grid: Target voxel grid
            
        Returns:
            Array of dual values (one per voxel)
        """
        dual_values = np.zeros(target_grid.occupancy.shape, dtype=float)
        
        # Extract dual values from coverage constraints
        for constraint_name, constraint in master_solver.constraints.items():
            if not constraint_name.startswith('coverage_'):
                continue
            
            # Parse voxel coordinates from constraint name
            # Format: 'coverage_(x, y, z)'
            coords_str = constraint_name[len('coverage_'):]
            try:
                coords = eval(coords_str)  # Safe since we generated the name
                x, y, z = coords
                dual_values[x, y, z] = constraint.dual_value()
            except:
                continue
        
        return dual_values
    
    def _solve_pricing(
        self,
        legal_universe: LegalUniverse,
        target_grid: FeatureVoxelGrid,
        dual_values: np.ndarray,
    ) -> List[Candidate]:
        """Solve pricing subproblem to generate new candidates.
        
        Args:
            legal_universe: Legal part universe
            target_grid: Target voxel grid
            dual_values: Dual variables from RMP
            
        Returns:
            List of new candidates with negative reduced cost
        """
        new_candidates = []
        
        # Price each part in universe
        for part in legal_universe.parts:
            if self.pricer:
                # Use FFT pricing
                part_candidates = self.pricer.price_part(
                    part,
                    target_grid,
                    dual_values,
                    self.config.master_config.weights,
                )
            else:
                # Fallback: enumerate all positions (slow)
                part_candidates = self._enumerate_positions(
                    part,
                    target_grid,
                    dual_values,
                )
            
            new_candidates.extend(part_candidates)
            
            # Limit number of new candidates
            if len(new_candidates) >= self.config.max_candidates_per_iteration:
                break
        
        # Sort by reduced cost and keep best
        new_candidates.sort(key=lambda c: c.score if hasattr(c, 'score') else 0)
        return new_candidates[:self.config.max_candidates_per_iteration]
    
    def _enumerate_positions(
        self,
        part: PartDef,
        target_grid: FeatureVoxelGrid,
        dual_values: np.ndarray,
    ) -> List[Candidate]:
        """Enumerate all valid positions for a part (fallback method).
        
        Args:
            part: Part to place
            target_grid: Target voxel grid
            dual_values: Dual variables
            
        Returns:
            List of candidates
        """
        candidates = []
        
        # Try each rotation
        for rotation in part.geometry.occupancy_masks.keys():
            mask = part.geometry.occupancy_masks[rotation]
            
            # Try each position
            for x in range(target_grid.occupancy.shape[0] - mask.shape[0] + 1):
                for y in range(target_grid.occupancy.shape[1] - mask.shape[1] + 1):
                    for z in range(target_grid.occupancy.shape[2] - mask.shape[2] + 1):
                        candidate = Candidate(
                            part=part,
                            position=np.array([x, y, z], dtype=np.int32),
                            rotation=rotation,
                            color=0,
                        )
                        
                        # Compute reduced cost
                        if self.pricer:
                            reduced_cost = self.pricer._compute_reduced_cost(
                                candidate,
                                target_grid,
                                dual_values,
                                self.config.master_config.weights,
                            )
                            
                            if reduced_cost < self.config.min_reduced_cost:
                                candidates.append(candidate)
        
        return candidates


def solve_column_generation(
    initial_candidates: List[Candidate],
    target_grid: FeatureVoxelGrid,
    legal_universe: LegalUniverse,
    config: Optional[ColumnGenerationConfig] = None,
) -> ColumnGenerationResult:
    """Convenience function to solve with column generation.
    
    Args:
        initial_candidates: Initial candidate pool
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        config: Optional configuration
        
    Returns:
        ColumnGenerationResult with optimal solution
    """
    if config is None:
        config = ColumnGenerationConfig()
    
    solver = ColumnGenerationSolver(config)
    return solver.solve(initial_candidates, target_grid, legal_universe)

