"""Build and buildability analysis module."""

from rubric.build.buildability import (
    BuildPolicy,
    BuildabilityReport,
    analyze_buildability,
    build_placed_occ,
    repair_model,
)


# Lazy imports for structural module to avoid circular import with solver
# (build.structural -> solver.frontier -> solver.__init__ -> solver.structural_solver -> build.structural)
def __getattr__(name):
    _structural_names = {
        "StructuralViolationType",
        "StructuralViolation",
        "FeedbackCut",
        "StructuralAnalysisConfig",
        "StructuralAnalysisResult",
        "StructuralAnalyzer",
        "check_structural_validity",
    }
    if name in _structural_names:
        from rubric.build.structural import (
            StructuralViolationType,
            StructuralViolation,
            FeedbackCut,
            StructuralAnalysisConfig,
            StructuralAnalysisResult,
            StructuralAnalyzer,
            check_structural_validity,
        )
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BuildPolicy",
    "BuildabilityReport",
    "analyze_buildability",
    "build_placed_occ",
    "repair_model",
    "StructuralViolationType",
    "StructuralViolation",
    "FeedbackCut",
    "StructuralAnalysisConfig",
    "StructuralAnalysisResult",
    "StructuralAnalyzer",
    "check_structural_validity",
]
