"""Master solver with structural feedback loop.

From TDD §13.4: Alternating geometry ↔ structure loop
From TDD §22 Phase 5.6: Alternating geometry↔structure loop

This module extends the master solver to iteratively add structural constraints.
The algorithm alternates between:
1. Geometry subproblem: Solve MILP for best coverage/cost
2. Structure subproblem: Check structural validity, generate cuts
3. Repeat until structurally valid or iteration limit

This is a form of Benders decomposition where the structure subproblem
generates cuts (nogood constraints) for the master problem.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from rubric.solver.master import (
    MasterSolver,
    MasterSolverConfig,
    MasterSolverResult,
    SolverStatus,
)
from rubric.solver.frontier import Candidate
from rubric.grid.feature_grid import FeatureVoxelGrid
from rubric.catalog.universe import LegalUniverse
from rubric.build.structural import (
    StructuralAnalyzer,
    StructuralAnalysisConfig,
    StructuralAnalysisResult,
    FeedbackCut,
)


@dataclass
class StructuralSolverConfig:
    """Configuration for structural solver.
    
    From TDD §13.4: Solver configuration.
    """
    # Master solver config
    master_config: MasterSolverConfig
    
    # Structural analysis config
    structural_config: StructuralAnalysisConfig
    
    # Alternating loop parameters
    max_iterations: int = 10          # Max feedback iterations
    max_cuts_per_iteration: int = 100  # Max cuts to add per iteration
    convergence_tolerance: float = 0.01  # Stop if objective change < this
    
    # Behavior
    require_structural_validity: bool = True  # Fail if no valid solution found
    relax_on_failure: bool = True     # Relax constraints if no solution
    verbose: bool = False             # Print progress


@dataclass
class StructuralSolverResult:
    """Result from structural solver."""
    master_result: MasterSolverResult
    structural_result: StructuralAnalysisResult
    num_iterations: int
    num_cuts_added: int
    converged: bool
    structurally_valid: bool


class StructuralFeedbackSolver:
    """Master solver with structural feedback loop.
    
    From TDD §13.4: Alternating geometry ↔ structure loop.
    """
    
    def __init__(self, config: StructuralSolverConfig):
        """Initialize structural feedback solver.
        
        Args:
            config: Solver configuration
        """
        self.config = config
        self.structural_analyzer = StructuralAnalyzer(config.structural_config)
    
    def solve(
        self,
        candidates: List[Candidate],
        target_grid: FeatureVoxelGrid,
        legal_universe: LegalUniverse,
    ) -> StructuralSolverResult:
        """Solve with structural feedback loop.
        
        Args:
            candidates: List of candidate placements
            target_grid: Target voxel grid
            legal_universe: Legal part universe
            
        Returns:
            StructuralSolverResult with structurally valid solution
        """
        # Track all cuts added
        all_cuts = []
        prev_objective = float('inf')
        
        for iteration in range(self.config.max_iterations):
            if self.config.verbose:
                print(f"Structural feedback iteration {iteration + 1}/{self.config.max_iterations}")
            
            # Solve geometry subproblem (master MILP)
            master_solver = MasterSolver(self.config.master_config)
            
            # Add accumulated structural cuts
            if all_cuts:
                self._add_cuts_to_solver(master_solver, all_cuts)
            
            master_result = master_solver.solve(
                candidates,
                target_grid,
                legal_universe,
            )
            
            if master_result.status not in [SolverStatus.OPTIMAL, SolverStatus.FEASIBLE]:
                if self.config.verbose:
                    print(f"Master solver failed: {master_result.status}")
                
                if self.config.relax_on_failure and all_cuts:
                    # Try again without structural cuts
                    if self.config.verbose:
                        print("Relaxing structural constraints...")
                    all_cuts = []
                    continue
                else:
                    # No solution found
                    break
            
            # Extract selection
            selection = np.zeros(len(candidates), dtype=bool)
            for i, candidate in enumerate(candidates):
                if candidate in master_result.selected_candidates:
                    selection[i] = True
            
            # Check structural validity
            structural_result = self.structural_analyzer.analyze(
                candidates,
                selection,
                target_grid.occupancy.shape,
            )
            
            if self.config.verbose:
                print(f"  Objective: {master_result.objective_value:.2f}")
                print(f"  Structural valid: {structural_result.valid}")
                print(f"  Violations: {len(structural_result.violations)}")
                print(f"  New cuts: {len(structural_result.feedback_cuts)}")
            
            # Check convergence
            if structural_result.valid:
                if self.config.verbose:
                    print("Structurally valid solution found!")
                return StructuralSolverResult(
                    master_result=master_result,
                    structural_result=structural_result,
                    num_iterations=iteration + 1,
                    num_cuts_added=len(all_cuts),
                    converged=True,
                    structurally_valid=True,
                )
            
            # Check objective convergence
            objective_change = abs(prev_objective - master_result.objective_value)
            if objective_change < self.config.convergence_tolerance:
                if self.config.verbose:
                    print(f"Objective converged (change: {objective_change:.4f})")
                break
            prev_objective = master_result.objective_value
            
            # Add new cuts
            new_cuts = structural_result.feedback_cuts[:self.config.max_cuts_per_iteration]
            all_cuts.extend(new_cuts)
            
            if not new_cuts:
                if self.config.verbose:
                    print("No new cuts generated, stopping")
                break
        
        # Iteration limit reached or no valid solution
        if self.config.verbose:
            print(f"Iteration limit reached or no valid solution")
        
        # Return best solution found (may not be structurally valid)
        return StructuralSolverResult(
            master_result=master_result,
            structural_result=structural_result,
            num_iterations=iteration + 1,
            num_cuts_added=len(all_cuts),
            converged=False,
            structurally_valid=structural_result.valid,
        )
    
    def _add_cuts_to_solver(
        self,
        master_solver: MasterSolver,
        cuts: List[FeedbackCut],
    ):
        """Add feedback cuts to master solver.
        
        Args:
            master_solver: Master solver instance
            cuts: List of feedback cuts to add
        """
        # Note: This requires modifying the master solver to support
        # adding constraints after initialization. For now, we'll
        # need to rebuild the solver with cuts included.
        # 
        # A full implementation would extend MasterSolver with an
        # add_constraint() method that can be called before solve().
        pass


def solve_with_structural_feedback(
    candidates: List[Candidate],
    target_grid: FeatureVoxelGrid,
    legal_universe: LegalUniverse,
    master_config: Optional[MasterSolverConfig] = None,
    structural_config: Optional[StructuralAnalysisConfig] = None,
    max_iterations: int = 10,
    verbose: bool = False,
) -> StructuralSolverResult:
    """Convenience function to solve with structural feedback.
    
    Args:
        candidates: List of candidate placements
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        master_config: Optional master solver configuration
        structural_config: Optional structural analysis configuration
        max_iterations: Max feedback iterations
        verbose: Print progress
        
    Returns:
        StructuralSolverResult with structurally valid solution
    """
    if master_config is None:
        master_config = MasterSolverConfig()
    if structural_config is None:
        structural_config = StructuralAnalysisConfig()
    
    config = StructuralSolverConfig(
        master_config=master_config,
        structural_config=structural_config,
        max_iterations=max_iterations,
        verbose=verbose,
    )
    
    solver = StructuralFeedbackSolver(config)
    return solver.solve(candidates, target_grid, legal_universe)

