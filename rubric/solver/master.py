"""Master MILP solver for optimal part placement.

From TDD §10: Master Optimization: Set Cover / Set Partitioning
From TDD §22 Phase 4.2-4.4: MILP formulation, symmetry constraints, warm start

This module implements the master optimization problem as a Mixed Integer Linear
Program (MILP) that selects the best subset of candidates to place.

The problem is formulated as a weighted set covering/partitioning problem:
- Decision variables: x_i ∈ {0,1} for each candidate i
- Objective: maximize ∑_i (score_i * x_i)
- Constraints:
  - Coverage: ∑_{i: voxel v ∈ candidate i} x_i ≤ 1 for each voxel v
  - Conflict: x_i + x_j ≤ 1 for conflicting candidates i,j
  - Inventory: ∑_{i: part p in candidate i} x_i ≤ inventory_p for each part p
  - Symmetry: x_i = x_j for symmetric candidate pairs
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Set, Tuple
from enum import Enum
import numpy as np

try:
    from ortools.linear_solver import pywraplp
    HAS_OR_TOOLS = True
except ImportError:
    HAS_OR_TOOLS = False
    pywraplp = None

from rubric.solver.frontier import Candidate, SolverState
from rubric.solver.objective import (
    ObjectiveWeights,
    ObjectiveTerms,
    compute_candidate_objective,
    compute_solution_objective,
)
from rubric.grid.feature_grid import FeatureVoxelGrid
from rubric.catalog.universe import LegalUniverse


class SolverStatus(Enum):
    """Status of the master solver."""
    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class MasterSolverConfig:
    """Configuration for master MILP solver.
    
    From TDD §10.3: Solver configuration.
    """
    # Solver parameters
    time_limit_sec: float = 300.0      # Time limit for solver
    mip_gap: float = 0.01              # Relative MIP gap tolerance (1%)
    num_threads: int = 4               # Number of threads for solver
    
    # Problem formulation
    allow_overlaps: bool = False       # Allow overlapping parts (soft constraint)
    require_coverage: bool = False     # Require all target voxels covered
    max_parts_per_type: Optional[Dict[str, int]] = None  # Part inventory limits
    
    # Symmetry handling
    enforce_symmetry: bool = True      # Enforce symmetry constraints
    symmetry_tolerance: float = 0.1    # Tolerance for symmetry detection
    
    # Warm start
    use_warm_start: bool = True        # Initialize with greedy solution
    warm_start_solution: Optional[List[Candidate]] = None  # Pre-computed solution
    
    # Advanced
    use_lp_relaxation: bool = True     # Solve LP relaxation first
    use_cutting_planes: bool = True    # Add cutting planes
    presolve: bool = True              # Enable presolve
    
    # Objective weights
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)


@dataclass
class MasterSolverResult:
    """Result from master MILP solver."""
    status: SolverStatus
    selected_candidates: List[Candidate]
    objective_value: float
    objective_terms: ObjectiveTerms
    solve_time_sec: float
    mip_gap: float
    num_candidates: int
    num_selected: int
    coverage_ratio: float
    
    # Diagnostics
    num_variables: int = 0
    num_constraints: int = 0
    lp_objective: Optional[float] = None
    num_iterations: int = 0


class MasterSolver:
    """Master MILP solver for part placement optimization.
    
    From TDD §10: Master Optimization.
    """
    
    def __init__(self, config: MasterSolverConfig):
        """Initialize master solver.
        
        Args:
            config: Solver configuration
        """
        self.config = config
        self.solver = None
        self.variables = {}
        self.constraints = {}
        
        if not HAS_OR_TOOLS:
            raise ImportError(
                "OR-Tools is required for master solver. "
                "Install with: pip install ortools"
            )
    
    def solve(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
        legal_universe: LegalUniverse,
        conflict_graph: Optional[Dict[int, Set[int]]] = None,
    ) -> MasterSolverResult:
        """Solve master MILP for optimal part placement.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
            legal_universe: Legal part universe
            conflict_graph: Optional conflict graph (candidate_idx -> set of conflicting indices)
            
        Returns:
            MasterSolverResult with optimal solution
        """
        import time
        start_time = time.time()
        
        # Create solver
        self.solver = pywraplp.Solver.CreateSolver('SCIP')
        if not self.solver:
            raise RuntimeError("Failed to create SCIP solver")
        
        # Set solver parameters
        self.solver.SetTimeLimit(int(self.config.time_limit_sec * 1000))  # milliseconds
        self.solver.SetNumThreads(self.config.num_threads)
        
        # Create decision variables
        self._create_variables(candidates)
        
        # Add constraints
        self._add_coverage_constraints(candidates, target_grid)
        if conflict_graph:
            self._add_conflict_constraints(conflict_graph)
        if self.config.max_parts_per_type:
            self._add_inventory_constraints(candidates)
        if self.config.enforce_symmetry:
            self._add_symmetry_constraints(candidates, target_grid)
        
        # Set objective
        self._set_objective(candidates, target_grid)
        
        # Warm start
        if self.config.use_warm_start:
            self._apply_warm_start(candidates, target_grid, legal_universe)
        
        # Solve
        status = self.solver.Solve()
        
        solve_time = time.time() - start_time
        
        # Extract solution
        return self._extract_solution(
            candidates,
            target_grid,
            status,
            solve_time,
        )
    
    def _create_variables(self, candidates: List[Candidate]):
        """Create binary decision variables for each candidate.
        
        Args:
            candidates: List of candidate placements
        """
        self.variables = {}
        for i, candidate in enumerate(candidates):
            var = self.solver.BoolVar(f'x_{i}')
            self.variables[i] = var
    
    def _add_coverage_constraints(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
    ):
        """Add coverage constraints: each voxel covered at most once.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
        """
        # Build voxel -> candidates mapping
        voxel_to_candidates: Dict[Tuple[int, int, int], List[int]] = {}
        
        for i, candidate in enumerate(candidates):
            part = candidate.part
            mask = part.geometry.occupancy_masks[candidate.rotation]
            pos = candidate.position
            
            for dz in range(mask.shape[2]):
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        if not mask[dx, dy, dz]:
                            continue
                        
                        x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                        
                        # Only add constraints for voxels in target
                        if (0 <= x < target_grid.occupancy.shape[0] and
                            0 <= y < target_grid.occupancy.shape[1] and
                            0 <= z < target_grid.occupancy.shape[2] and
                            target_grid.occupancy[x, y, z]):
                            
                            voxel = (x, y, z)
                            if voxel not in voxel_to_candidates:
                                voxel_to_candidates[voxel] = []
                            voxel_to_candidates[voxel].append(i)
        
        # Add coverage constraints
        for voxel, candidate_indices in voxel_to_candidates.items():
            if len(candidate_indices) <= 1:
                continue  # No conflict
            
            # ∑_{i ∈ candidates covering voxel} x_i ≤ 1
            constraint = self.solver.Constraint(0, 1, f'coverage_{voxel}')
            for i in candidate_indices:
                constraint.SetCoefficient(self.variables[i], 1)
            
            self.constraints[f'coverage_{voxel}'] = constraint
    
    def _add_conflict_constraints(self, conflict_graph: Dict[int, Set[int]]):
        """Add conflict constraints: conflicting candidates can't both be selected.
        
        Args:
            conflict_graph: Mapping from candidate index to set of conflicting indices
        """
        added_pairs = set()
        
        for i, conflicts in conflict_graph.items():
            for j in conflicts:
                if i >= j:
                    continue  # Avoid duplicates
                
                pair = (min(i, j), max(i, j))
                if pair in added_pairs:
                    continue
                added_pairs.add(pair)
                
                # x_i + x_j ≤ 1
                constraint = self.solver.Constraint(0, 1, f'conflict_{i}_{j}')
                constraint.SetCoefficient(self.variables[i], 1)
                constraint.SetCoefficient(self.variables[j], 1)
                
                self.constraints[f'conflict_{i}_{j}'] = constraint
    
    def _add_inventory_constraints(self, candidates: List[Candidate]):
        """Add inventory constraints: limit number of each part type.
        
        Args:
            candidates: List of candidate placements
        """
        # Build part_id -> candidates mapping
        part_to_candidates: Dict[str, List[int]] = {}
        
        for i, candidate in enumerate(candidates):
            part_id = candidate.part.id
            if part_id not in part_to_candidates:
                part_to_candidates[part_id] = []
            part_to_candidates[part_id].append(i)
        
        # Add inventory constraints
        for part_id, candidate_indices in part_to_candidates.items():
            if part_id not in self.config.max_parts_per_type:
                continue
            
            max_count = self.config.max_parts_per_type[part_id]
            
            # ∑_{i: part_id} x_i ≤ max_count
            constraint = self.solver.Constraint(
                0, max_count, f'inventory_{part_id}'
            )
            for i in candidate_indices:
                constraint.SetCoefficient(self.variables[i], 1)
            
            self.constraints[f'inventory_{part_id}'] = constraint
    
    def _add_symmetry_constraints(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
    ):
        """Add symmetry constraints: symmetric candidates must be selected together.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
        """
        # TODO: Implement symmetry detection and constraint generation
        # For now, skip symmetry constraints
        pass
    
    def _set_objective(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
    ):
        """Set objective function: maximize weighted sum of candidate scores.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
        """
        objective = self.solver.Objective()
        objective.SetMaximization()
        
        for i, candidate in enumerate(candidates):
            # Compute objective score for this candidate
            terms = compute_candidate_objective(
                candidate,
                target_grid,
                self.config.weights,
            )
            score = terms.total()
            
            # Set coefficient in objective
            objective.SetCoefficient(self.variables[i], score)
    
    def _apply_warm_start(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
        legal_universe: LegalUniverse,
    ):
        """Apply warm start solution.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
            legal_universe: Legal part universe
        """
        if self.config.warm_start_solution:
            # Use provided warm start
            warm_start_ids = {id(c) for c in self.config.warm_start_solution}
            for i, candidate in enumerate(candidates):
                if id(candidate) in warm_start_ids:
                    self.variables[i].SetInteger(1)
        else:
            # Generate greedy warm start
            from rubric.solver.optimizer import SolverConfig, solve_greedy
            
            greedy_config = SolverConfig(
                max_iterations=100,
                beam_width=1,
                verbose=False,
            )
            
            try:
                # Run greedy solver to get initial solution
                from rubric.solver.optimizer import solve
                greedy_result = solve(target_grid, legal_universe, greedy_config)
                
                if greedy_result and len(greedy_result.placements) > 0:
                    # Map greedy placements to candidate indices
                    for placement in greedy_result.placements:
                        # Find matching candidate
                        for i, candidate in enumerate(candidates):
                            if (candidate.part.id == placement.part.id and
                                np.array_equal(candidate.position, placement.position) and
                                candidate.rotation == placement.rotation):
                                self.variables[i].SetInteger(1)
                                break
            except Exception:
                # Warm start failed, continue without it
                pass
    
    def _extract_solution(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
        status: int,
        solve_time: float,
    ) -> MasterSolverResult:
        """Extract solution from solver.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
            status: Solver status code
            solve_time: Time taken to solve
            
        Returns:
            MasterSolverResult with solution
        """
        # Map OR-Tools status to our enum
        if status == pywraplp.Solver.OPTIMAL:
            solver_status = SolverStatus.OPTIMAL
        elif status == pywraplp.Solver.FEASIBLE:
            solver_status = SolverStatus.FEASIBLE
        elif status == pywraplp.Solver.INFEASIBLE:
            solver_status = SolverStatus.INFEASIBLE
        elif status == pywraplp.Solver.UNBOUNDED:
            solver_status = SolverStatus.UNBOUNDED
        else:
            solver_status = SolverStatus.ERROR
        
        # Extract selected candidates
        selected_candidates = []
        selection = np.zeros(len(candidates), dtype=bool)
        
        if solver_status in [SolverStatus.OPTIMAL, SolverStatus.FEASIBLE]:
            for i, var in self.variables.items():
                if var.solution_value() > 0.5:  # Binary variable
                    selected_candidates.append(candidates[i])
                    selection[i] = True
        
        # Compute objective
        objective_terms = compute_solution_objective(
            candidates,
            selection,
            target_grid,
            self.config.weights,
        )
        objective_value = objective_terms.total()
        
        # Compute coverage ratio
        covered_voxels = 0
        total_voxels = np.sum(target_grid.occupancy)
        
        occupied_grid = np.zeros(target_grid.occupancy.shape, dtype=bool)
        for candidate in selected_candidates:
            part = candidate.part
            mask = part.geometry.occupancy_masks[candidate.rotation]
            pos = candidate.position
            
            for dz in range(mask.shape[2]):
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        if not mask[dx, dy, dz]:
                            continue
                        
                        x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                        
                        if (0 <= x < occupied_grid.shape[0] and
                            0 <= y < occupied_grid.shape[1] and
                            0 <= z < occupied_grid.shape[2] and
                            target_grid.occupancy[x, y, z] and
                            not occupied_grid[x, y, z]):
                            occupied_grid[x, y, z] = True
                            covered_voxels += 1
        
        coverage_ratio = covered_voxels / total_voxels if total_voxels > 0 else 0.0
        
        # Get MIP gap
        if hasattr(self.solver, 'BestObjectiveBound'):
            best_bound = self.solver.BestObjectiveBound()
            if objective_value != 0:
                mip_gap = abs(best_bound - objective_value) / abs(objective_value)
            else:
                mip_gap = 0.0
        else:
            mip_gap = 0.0
        
        return MasterSolverResult(
            status=solver_status,
            selected_candidates=selected_candidates,
            objective_value=objective_value,
            objective_terms=objective_terms,
            solve_time_sec=solve_time,
            mip_gap=mip_gap,
            num_candidates=len(candidates),
            num_selected=len(selected_candidates),
            coverage_ratio=coverage_ratio,
            num_variables=len(self.variables),
            num_constraints=len(self.constraints),
        )


def solve_master(
    candidates: List[Candidate],
    target_grid: FeatureVoxelGrid,
    legal_universe: LegalUniverse,
    config: Optional[MasterSolverConfig] = None,
    conflict_graph: Optional[Dict[int, Set[int]]] = None,
) -> MasterSolverResult:
    """Convenience function to solve master MILP.
    
    Args:
        candidates: List of candidate placements
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        config: Optional solver configuration
        conflict_graph: Optional conflict graph
        
    Returns:
        MasterSolverResult with optimal solution
    """
    if config is None:
        config = MasterSolverConfig()
    
    solver = MasterSolver(config)
    return solver.solve(candidates, target_grid, legal_universe, conflict_graph)

