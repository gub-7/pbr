"""Phase 3-7: Optimization-based solver.

Modules:
- frontier: Frontier-based candidate generation
- optimizer: Multi-objective optimization solver
- constraints: Constraint satisfaction engine
- objective: Objective function for master solver (Phase 4)
- master: Master MILP solver (Phase 4)
- column_gen: Column generation with FFT pricing (Phase 4)
- rounding: LP relaxation and rounding heuristics (Phase 4)
- structural_solver: Master solver with structural feedback (Phase 5)
- local_repair: CP-SAT local repair engine (Phase 6)
- lns: Large Neighborhood Search metaheuristic (Phase 6)
- scale_search: Scale search for optimal model scales (Phase 7)
"""

from rubric.solver.frontier import (
    Candidate,
    SolverState,
    compute_frontier,
    generate_candidates,
    apply_candidate,
    score_candidate,
)

from rubric.solver.optimizer import (
    SearchStrategy,
    SolverConfig,
    SolverResult,
    solve,
    solve_greedy,
    solve_beam,
)

from rubric.solver.constraints import (
    ConstraintType,
    ConstraintViolation,
    check_collision,
    check_structural_support,
    check_buildability,
    validate_candidate,
    validate_state,
)

from rubric.solver.objective import (
    ObjectiveWeights,
    ObjectiveTerms,
    compute_candidate_objective,
    compute_solution_objective,
)

from rubric.solver.master import (
    SolverStatus,
    MasterSolverConfig,
    MasterSolverResult,
    MasterSolver,
    solve_master,
)

from rubric.solver.column_gen import (
    ColumnGenerationConfig,
    ColumnGenerationResult,
    FFTPricer,
    ColumnGenerationSolver,
    solve_column_generation,
)

from rubric.solver.rounding import (
    RoundingStrategy,
    RoundingConfig,
    RoundingResult,
    round_lp_solution,
)

# NOTE: structural_solver is imported lazily via __getattr__ to avoid
# circular import: solver.__init__ -> structural_solver -> build.structural -> solver.frontier -> solver.__init__

from rubric.solver.local_repair import (
    RepairStatus,
    LocalRepairConfig,
    LocalRepairResult,
    LocalRepairEngine,
    repair_neighborhood,
)

from rubric.solver.lns import (
    DestroyStrategy,
    LNSConfig,
    LNSIteration,
    LNSResult,
    AdaptiveLNS,
    select_destroy_set,
    run_lns,
)

from rubric.solver.scale_search import (
    ScaleMode,
    ScaleSearchConfig,
    ScaleResult,
    ScaleSearchResult,
    PrimitiveFit,
    generate_candidate_scales,
    compute_resonant_scales,
    pareto_filter,
    evaluate_scale,
    search_scales,
)


# Lazy imports for structural_solver to avoid circular dependency
def __getattr__(name):
    _structural_solver_names = {
        "StructuralSolverConfig",
        "StructuralSolverResult",
        "StructuralFeedbackSolver",
        "solve_with_structural_feedback",
    }
    if name in _structural_solver_names:
        from rubric.solver.structural_solver import (
            StructuralSolverConfig,
            StructuralSolverResult,
            StructuralFeedbackSolver,
            solve_with_structural_feedback,
        )
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # frontier
    "Candidate",
    "SolverState",
    "compute_frontier",
    "generate_candidates",
    "apply_candidate",
    "score_candidate",
    # optimizer
    "SearchStrategy",
    "SolverConfig",
    "SolverResult",
    "solve",
    "solve_greedy",
    "solve_beam",
    # constraints
    "ConstraintType",
    "ConstraintViolation",
    "check_collision",
    "check_structural_support",
    "check_buildability",
    "validate_candidate",
    "validate_state",
    # objective
    "ObjectiveWeights",
    "ObjectiveTerms",
    "compute_candidate_objective",
    "compute_solution_objective",
    # master
    "SolverStatus",
    "MasterSolverConfig",
    "MasterSolverResult",
    "MasterSolver",
    "solve_master",
    # column_gen
    "ColumnGenerationConfig",
    "ColumnGenerationResult",
    "FFTPricer",
    "ColumnGenerationSolver",
    "solve_column_generation",
    # rounding
    "RoundingStrategy",
    "RoundingConfig",
    "RoundingResult",
    "round_lp_solution",
    # structural_solver (Phase 5) - lazy loaded
    "StructuralSolverConfig",
    "StructuralSolverResult",
    "StructuralFeedbackSolver",
    "solve_with_structural_feedback",
    # local_repair (Phase 6)
    "RepairStatus",
    "LocalRepairConfig",
    "LocalRepairResult",
    "LocalRepairEngine",
    "repair_neighborhood",
    # lns (Phase 6)
    "DestroyStrategy",
    "LNSConfig",
    "LNSIteration",
    "LNSResult",
    "AdaptiveLNS",
    "select_destroy_set",
    "run_lns",
    # scale_search (Phase 7)
    "ScaleMode",
    "ScaleSearchConfig",
    "ScaleResult",
    "ScaleSearchResult",
    "PrimitiveFit",
    "generate_candidate_scales",
    "compute_resonant_scales",
    "pareto_filter",
    "evaluate_scale",
    "search_scales",
]
