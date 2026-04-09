"""Tests for Phase 9: Polish & Optimization.

Tests cover:
- Performance profiling and benchmarking
- Parameter tuning
- Error handling and graceful degradation
- Catalog caching
"""

from __future__ import annotations

import pytest
import numpy as np
import tempfile
from pathlib import Path

from rubric.utils.profiling import (
    ProfileResult,
    BenchmarkSuite,
    get_memory_usage_mb,
    profile_block,
    profile_function,
    identify_bottlenecks,
)

from rubric.utils.tuning import (
    ParameterRange,
    TuningConfig,
    TuningResult,
    grid_search,
    create_objective_weight_config,
    create_style_penalty_config,
    create_candidate_pruning_config,
    sensitivity_analysis,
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
)

from rubric.utils.caching import (
    CacheConfig,
    CacheEntry,
    CatalogCache,
    cache_catalog,
    load_cached_catalog,
    invalidate_catalog_cache,
    clear_catalog_cache,
)


# ===========================================================================
# Test Profiling
# ===========================================================================


def test_profile_result_creation():
    """Test ProfileResult creation."""
    result = ProfileResult(
        name="Test",
        time_seconds=1.5,
        memory_mb=10.0,
        iterations=5,
    )
    
    assert result.name == "Test"
    assert result.time_seconds == 1.5
    assert result.memory_mb == 10.0
    assert result.time_per_iteration == 0.3


def test_profile_result_meets_target():
    """Test ProfileResult.meets_target()."""
    result = ProfileResult("Test", 5.0, 10.0)
    
    assert result.meets_target(10.0)
    assert not result.meets_target(3.0)


def test_benchmark_suite():
    """Test BenchmarkSuite."""
    suite = BenchmarkSuite()
    
    suite.add(ProfileResult("Test1", 1.0, 5.0))
    suite.add(ProfileResult("Test2", 2.0, 10.0))
    
    assert len(suite.results) == 2
    assert suite.get_result("Test1").time_seconds == 1.0
    assert suite.get_result("Test2").time_seconds == 2.0


def test_benchmark_suite_check_targets():
    """Test BenchmarkSuite.check_targets()."""
    suite = BenchmarkSuite()
    suite.add(ProfileResult("Fast", 0.5, 5.0))
    suite.add(ProfileResult("Slow", 10.0, 10.0))
    
    targets = {"Fast": 1.0, "Slow": 5.0}
    status = suite.check_targets(targets)
    
    assert status["Fast"] is True
    assert status["Slow"] is False


def test_profile_block():
    """Test profile_block context manager."""
    with profile_block("Test Operation", verbose=False) as result:
        # Simulate work
        _ = sum(range(1000))
    
    assert result.name == "Test Operation"
    assert result.time_seconds > 0


def test_profile_function():
    """Test profile_function."""
    def test_func(x, y):
        return x + y
    
    result = profile_function(test_func, 1, 2, iterations=10)
    
    assert result.name == "test_func"
    assert result.iterations == 10
    assert result.metadata['result'] == 3


def test_identify_bottlenecks():
    """Test bottleneck identification."""
    suite = BenchmarkSuite()
    suite.add(ProfileResult("Fast", 1.0, 5.0))
    suite.add(ProfileResult("Slow", 9.0, 10.0))
    
    bottlenecks = identify_bottlenecks(suite, threshold_percentage=50.0)
    
    assert len(bottlenecks) == 1
    assert bottlenecks[0].name == "Slow"
    assert bottlenecks[0].percentage == 90.0


# ===========================================================================
# Test Tuning
# ===========================================================================


def test_parameter_range():
    """Test ParameterRange."""
    param = ParameterRange("test", [1, 2, 3])
    
    assert param.name == "test"
    assert len(param) == 3


def test_tuning_config():
    """Test TuningConfig."""
    config = TuningConfig()
    config.add_parameter("param1", [1, 2, 3])
    config.add_parameter("param2", [4, 5])
    
    assert len(config.parameters) == 2
    assert config.num_combinations() == 6


def test_grid_search():
    """Test grid_search."""
    config = TuningConfig()
    config.add_parameter("x", [1, 2, 3])
    config.add_parameter("y", [4, 5])
    
    def evaluate(params):
        return params["x"] + params["y"]
    
    result = grid_search(config, evaluate, verbose=False)
    
    assert result.best_parameters["x"] == 1
    assert result.best_parameters["y"] == 4
    assert result.best_score == 5
    assert len(result.all_results) == 6


def test_grid_search_maximize():
    """Test grid_search with maximization."""
    config = TuningConfig(minimize=False)
    config.add_parameter("x", [1, 2, 3])
    
    def evaluate(params):
        return params["x"]
    
    result = grid_search(config, evaluate, verbose=False)
    
    assert result.best_parameters["x"] == 3
    assert result.best_score == 3


def test_grid_search_early_stopping():
    """Test grid_search with early stopping."""
    config = TuningConfig(early_stopping=True, early_stopping_patience=2)
    config.add_parameter("x", list(range(100)))
    
    def evaluate(params):
        return params["x"]
    
    result = grid_search(config, evaluate, verbose=False)
    
    # Should stop early
    assert len(result.all_results) < 100


def test_create_objective_weight_config():
    """Test create_objective_weight_config."""
    config = create_objective_weight_config()
    
    assert len(config.parameters) == 4
    assert any(p.name == "coverage_weight" for p in config.parameters)


def test_create_style_penalty_config():
    """Test create_style_penalty_config."""
    config = create_style_penalty_config()
    
    assert len(config.parameters) == 3
    assert any(p.name == "technic_penalty" for p in config.parameters)


def test_create_candidate_pruning_config():
    """Test create_candidate_pruning_config."""
    config = create_candidate_pruning_config()
    
    assert len(config.parameters) == 3
    assert any(p.name == "max_candidates" for p in config.parameters)


def test_sensitivity_analysis():
    """Test sensitivity_analysis."""
    param = ParameterRange("x", [1, 2, 3, 4, 5])
    baseline = {"x": 3, "y": 10}
    
    def evaluate(params):
        return params["x"] * params["y"]
    
    result = sensitivity_analysis(param, baseline, evaluate, verbose=False)
    
    assert result.parameter == "x"
    assert result.baseline_score == 30
    assert len(result.sensitivities) == 5


# ===========================================================================
# Test Error Handling
# ===========================================================================


def test_error_creation():
    """Test Error creation."""
    error = Error(
        severity=ErrorSeverity.ERROR,
        message="Test error",
    )
    
    assert error.severity == ErrorSeverity.ERROR
    assert error.message == "Test error"


def test_error_handler():
    """Test ErrorHandler."""
    handler = ErrorHandler(verbose=False)
    
    handler.add_error(ErrorSeverity.WARNING, "Warning 1")
    handler.add_error(ErrorSeverity.ERROR, "Error 1")
    
    assert len(handler.errors) == 2
    assert handler.has_errors()
    assert not handler.has_critical_errors()


def test_error_handler_get_errors():
    """Test ErrorHandler.get_errors()."""
    handler = ErrorHandler(verbose=False)
    
    handler.add_error(ErrorSeverity.WARNING, "Warning")
    handler.add_error(ErrorSeverity.ERROR, "Error")
    
    warnings = handler.get_errors(ErrorSeverity.WARNING)
    errors = handler.get_errors(ErrorSeverity.ERROR)
    
    assert len(warnings) == 1
    assert len(errors) == 1


def test_error_handler_clear():
    """Test ErrorHandler.clear()."""
    handler = ErrorHandler(verbose=False)
    
    handler.add_error(ErrorSeverity.ERROR, "Error")
    assert len(handler.errors) == 1
    
    handler.clear()
    assert len(handler.errors) == 0


def test_validation_result():
    """Test ValidationResult."""
    result = ValidationResult(valid=True)
    
    assert result.valid
    assert len(result.errors) == 0
    
    result.add_error("Test error")
    assert not result.valid
    assert len(result.errors) == 1


def test_validate_grid():
    """Test validate_grid."""
    # Valid grid
    grid = np.ones((10, 10, 10), dtype=bool)
    result = validate_grid(grid)
    assert result.valid
    
    # Empty grid
    grid = np.zeros((10, 10, 10), dtype=bool)
    result = validate_grid(grid)
    assert result.valid  # Valid but with warning
    assert len(result.warnings) > 0
    
    # Invalid grid
    result = validate_grid(None)
    assert not result.valid


def test_validate_legal_universe():
    """Test validate_legal_universe."""
    from rubric.catalog.universe import LegalUniverse, SolverMode
    
    # Valid universe
    universe = LegalUniverse(parts=[], mode=SolverMode())
    result = validate_legal_universe(universe)
    # Empty parts is an error
    assert not result.valid
    
    # None universe
    result = validate_legal_universe(None)
    assert not result.valid


# ===========================================================================
# Test Caching
# ===========================================================================


def test_cache_config():
    """Test CacheConfig."""
    config = CacheConfig(enable_caching=True)
    
    assert config.enable_caching
    assert config.cache_format == "pickle"


def test_cache_entry_is_valid():
    """Test CacheEntry.is_valid()."""
    import time
    
    entry = CacheEntry(
        version="1.0.0",
        timestamp=time.time(),
        checksum="abc123",
        data=None,
        metadata={},
    )
    
    # Should be valid
    assert entry.is_valid(max_age_days=30, expected_version="1.0.0")
    
    # Wrong version
    assert not entry.is_valid(max_age_days=30, expected_version="2.0.0")
    
    # Too old
    old_entry = CacheEntry(
        version="1.0.0",
        timestamp=time.time() - (40 * 24 * 3600),  # 40 days ago
        checksum="abc123",
        data=None,
        metadata={},
    )
    assert not old_entry.is_valid(max_age_days=30, expected_version="1.0.0")


def test_catalog_cache_save_load():
    """Test CatalogCache save and load."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = CacheConfig(cache_dir=Path(tmpdir))
        cache = CatalogCache(config)
        
        # Save
        data = {"test": "data", "number": 42}
        success = cache.save("test_key", data)
        assert success
        
        # Load
        loaded = cache.load("test_key")
        assert loaded == data


def test_catalog_cache_invalidate():
    """Test CatalogCache invalidation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = CacheConfig(cache_dir=Path(tmpdir))
        cache = CatalogCache(config)
        
        # Save and invalidate
        cache.save("test_key", {"data": 123})
        assert cache.load("test_key") is not None
        
        cache.invalidate("test_key")
        assert cache.load("test_key") is None


def test_catalog_cache_clear_all():
    """Test CatalogCache.clear_all()."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = CacheConfig(cache_dir=Path(tmpdir))
        cache = CatalogCache(config)
        
        # Save multiple entries
        cache.save("key1", {"data": 1})
        cache.save("key2", {"data": 2})
        
        # Clear all
        count = cache.clear_all()
        assert count == 2
        
        assert cache.load("key1") is None
        assert cache.load("key2") is None


def test_catalog_cache_get_stats():
    """Test CatalogCache.get_stats()."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = CacheConfig(cache_dir=Path(tmpdir))
        cache = CatalogCache(config)
        
        stats = cache.get_stats()
        assert stats['enabled'] is True
        assert stats['num_entries'] == 0
        
        # Add entry
        cache.save("test", {"data": 123})
        
        stats = cache.get_stats()
        assert stats['num_entries'] == 1
        assert stats['total_size_mb'] > 0


def test_cache_convenience_functions():
    """Test cache convenience functions."""
    # Clear any existing cache
    clear_catalog_cache()
    
    # Cache and load
    data = {"test": "catalog"}
    success = cache_catalog("test_key", data)
    assert success
    
    loaded = load_cached_catalog("test_key")
    assert loaded == data
    
    # Invalidate
    success = invalidate_catalog_cache("test_key")
    assert success
    
    loaded = load_cached_catalog("test_key")
    assert loaded is None

