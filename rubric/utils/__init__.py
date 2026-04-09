"""Utilities for performance, tuning, error handling, and caching.

Phase 9: Polish & Optimization
"""

from rubric.utils.profiling import (
    ProfileResult,
    BenchmarkSuite,
    get_memory_usage_mb,
    profile_block,
    profile_function,
    benchmark_candidate_generation,
    benchmark_fft_scoring,
    benchmark_full_pipeline,
    run_standard_benchmarks,
    check_performance_targets,
    identify_bottlenecks,
    report_bottlenecks,
)

from rubric.utils.tuning import (
    ParameterRange,
    TuningConfig,
    TuningResult,
    grid_search,
    create_objective_weight_config,
    tune_objective_weights,
    create_style_penalty_config,
    calibrate_style_penalties,
    create_candidate_pruning_config,
    tune_candidate_pruning,
    sensitivity_analysis,
    SensitivityResult,
)

from rubric.utils.error_handling import (
    ErrorSeverity,
    Error,
    ErrorHandler,
    DegradationStrategy,
    DegradationConfig,
    with_degradation,
    ValidationResult,
    validate_grid,
    validate_legal_universe,
    validate_pipeline_config,
    sanity_check_solution,
)

from rubric.utils.caching import (
    CacheConfig,
    CacheEntry,
    CatalogCache,
    get_default_cache,
    cache_catalog,
    load_cached_catalog,
    invalidate_catalog_cache,
    clear_catalog_cache,
)

__all__ = [
    # profiling
    "ProfileResult",
    "BenchmarkSuite",
    "get_memory_usage_mb",
    "profile_block",
    "profile_function",
    "benchmark_candidate_generation",
    "benchmark_fft_scoring",
    "benchmark_full_pipeline",
    "run_standard_benchmarks",
    "check_performance_targets",
    "identify_bottlenecks",
    "report_bottlenecks",
    # tuning
    "ParameterRange",
    "TuningConfig",
    "TuningResult",
    "grid_search",
    "create_objective_weight_config",
    "tune_objective_weights",
    "create_style_penalty_config",
    "calibrate_style_penalties",
    "create_candidate_pruning_config",
    "tune_candidate_pruning",
    "sensitivity_analysis",
    "SensitivityResult",
    # error_handling
    "ErrorSeverity",
    "Error",
    "ErrorHandler",
    "DegradationStrategy",
    "DegradationConfig",
    "with_degradation",
    "ValidationResult",
    "validate_grid",
    "validate_legal_universe",
    "validate_pipeline_config",
    "sanity_check_solution",
    # caching
    "CacheConfig",
    "CacheEntry",
    "CatalogCache",
    "get_default_cache",
    "cache_catalog",
    "load_cached_catalog",
    "invalidate_catalog_cache",
    "clear_catalog_cache",
]

