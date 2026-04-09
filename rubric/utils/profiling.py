"""Performance profiling and benchmarking utilities.

From TDD §21.3: Performance Tests
From TDD §22 Phase 9.1: Performance profiling and bottleneck elimination

This module provides tools for profiling and benchmarking the solver pipeline:
- Execution time profiling
- Memory usage tracking
- Bottleneck identification
- Performance regression detection
- Benchmark suite for common operations

Target performance metrics:
- Candidate generation (40-stud model, 200 parts): < 60s
- FFT scoring (one large part, 50³ grid): < 1s
- Master MILP (50K candidates, 20K voxels): < 300s
- Local CP-SAT repair (500 candidates, 2K voxels): < 30s
- Full pipeline (40-stud model): < 600s
- Column generation (10 iterations): < 120s
"""

from __future__ import annotations

import time
import gc
import sys
from dataclasses import dataclass, field
from typing import Optional, Callable, Any
from contextlib import contextmanager
import numpy as np


# ===========================================================================
# Profiling Results
# ===========================================================================


@dataclass
class ProfileResult:
    """Result of a profiling run."""
    name: str
    time_seconds: float
    memory_mb: float
    iterations: int = 1
    metadata: dict = field(default_factory=dict)
    
    @property
    def time_per_iteration(self) -> float:
        """Average time per iteration."""
        return self.time_seconds / self.iterations if self.iterations > 0 else 0.0
    
    def meets_target(self, target_seconds: float) -> bool:
        """Check if result meets performance target."""
        return self.time_seconds <= target_seconds
    
    def __str__(self) -> str:
        """String representation."""
        return (
            f"{self.name}: {self.time_seconds:.2f}s "
            f"({self.time_per_iteration:.3f}s/iter), "
            f"{self.memory_mb:.1f}MB"
        )


@dataclass
class BenchmarkSuite:
    """Collection of benchmark results."""
    results: list[ProfileResult] = field(default_factory=list)
    
    def add(self, result: ProfileResult):
        """Add a result to the suite."""
        self.results.append(result)
    
    def get_result(self, name: str) -> Optional[ProfileResult]:
        """Get result by name."""
        for r in self.results:
            if r.name == name:
                return r
        return None
    
    def check_targets(self, targets: dict[str, float]) -> dict[str, bool]:
        """Check if results meet targets.
        
        Args:
            targets: Dict of {name: target_seconds}
        
        Returns:
            Dict of {name: meets_target}
        """
        status = {}
        for name, target in targets.items():
            result = self.get_result(name)
            if result:
                status[name] = result.meets_target(target)
            else:
                status[name] = False
        return status
    
    def summary(self) -> str:
        """Generate summary report."""
        lines = ["Benchmark Results:", "=" * 60]
        
        total_time = sum(r.time_seconds for r in self.results)
        total_memory = sum(r.memory_mb for r in self.results)
        
        for r in self.results:
            lines.append(str(r))
        
        lines.append("=" * 60)
        lines.append(f"Total: {total_time:.2f}s, {total_memory:.1f}MB")
        
        return "\n".join(lines)


# ===========================================================================
# Profiling Utilities
# ===========================================================================


def get_memory_usage_mb() -> float:
    """Get current memory usage in MB.
    
    This is a simple approximation. For production, use memory_profiler.
    """
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        # Fallback: estimate from gc
        gc.collect()
        total = 0
        for obj in gc.get_objects():
            try:
                total += sys.getsizeof(obj)
            except:
                pass
        return total / 1024 / 1024


@contextmanager
def profile_block(name: str, verbose: bool = True):
    """Context manager for profiling a code block.
    
    Usage:
        with profile_block("My Operation"):
            # ... code to profile ...
    
    Args:
        name: Name of the operation
        verbose: Print results
    
    Yields:
        ProfileResult that will be populated
    """
    gc.collect()
    start_mem = get_memory_usage_mb()
    start_time = time.time()
    
    result = ProfileResult(
        name=name,
        time_seconds=0.0,
        memory_mb=0.0,
    )
    
    try:
        yield result
    finally:
        end_time = time.time()
        gc.collect()
        end_mem = get_memory_usage_mb()
        
        result.time_seconds = end_time - start_time
        result.memory_mb = max(0.0, end_mem - start_mem)
        
        if verbose:
            print(f"⏱ {result}")


def profile_function(
    func: Callable,
    *args,
    name: Optional[str] = None,
    iterations: int = 1,
    **kwargs
) -> ProfileResult:
    """Profile a function call.
    
    Args:
        func: Function to profile
        *args: Positional arguments to func
        name: Optional name (defaults to func.__name__)
        iterations: Number of iterations to run
        **kwargs: Keyword arguments to func
    
    Returns:
        ProfileResult
    """
    if name is None:
        name = func.__name__
    
    gc.collect()
    start_mem = get_memory_usage_mb()
    start_time = time.time()
    
    result_value = None
    for i in range(iterations):
        result_value = func(*args, **kwargs)
    
    end_time = time.time()
    gc.collect()
    end_mem = get_memory_usage_mb()
    
    return ProfileResult(
        name=name,
        time_seconds=end_time - start_time,
        memory_mb=max(0.0, end_mem - start_mem),
        iterations=iterations,
        metadata={'result': result_value},
    )


# ===========================================================================
# Standard Benchmarks
# ===========================================================================


def benchmark_candidate_generation(
    target_grid: np.ndarray,
    legal_universe: Any,
    verbose: bool = True,
) -> ProfileResult:
    """Benchmark candidate generation.
    
    Target: < 60s for 40-stud model with 200 parts
    
    Args:
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        verbose: Print progress
    
    Returns:
        ProfileResult
    """
    from rubric.solver.frontier import generate_candidates, SolverState
    from rubric.grid.feature_grid import FeatureVoxelGrid
    
    # Create feature grid
    if not isinstance(target_grid, FeatureVoxelGrid):
        # Convert to feature grid
        from rubric.pack.pipeline import Pipeline, PipelineConfig
        pipeline = Pipeline(PipelineConfig())
        target_grid = pipeline._create_simple_feature_grid(target_grid)
    
    # Create initial state
    state = SolverState(
        target_grid=target_grid,
        placements=[],
        occupied_grid=np.zeros(target_grid.occupancy.shape, dtype=bool),
        frontier_voxels=set(),
        remaining_grid=target_grid.occupancy.copy(),
        iteration=0,
        total_score=0.0,
    )
    
    with profile_block("Candidate Generation", verbose) as result:
        candidates = generate_candidates(state, legal_universe)
        result.metadata['num_candidates'] = len(candidates)
    
    return result


def benchmark_fft_scoring(
    grid_size: int = 50,
    verbose: bool = True,
) -> ProfileResult:
    """Benchmark FFT-based scoring.
    
    Target: < 1s for one large part on 50³ grid
    
    Args:
        grid_size: Size of grid (default 50)
        verbose: Print progress
    
    Returns:
        ProfileResult
    """
    # Create dummy grids
    target_grid = np.random.rand(grid_size, grid_size, grid_size) > 0.5
    part_mask = np.random.rand(10, 10, 10) > 0.5
    
    with profile_block("FFT Scoring", verbose) as result:
        # Placeholder: would use scipy.signal.fftconvolve
        try:
            from scipy.signal import fftconvolve
            correlation = fftconvolve(
                target_grid.astype(float),
                part_mask.astype(float),
                mode='valid'
            )
            result.metadata['max_correlation'] = float(np.max(correlation))
        except ImportError:
            # Fallback: simple correlation
            correlation = np.sum(target_grid[:10, :10, :10] & part_mask)
            result.metadata['max_correlation'] = float(correlation)
    
    return result


def benchmark_full_pipeline(
    target_grid: np.ndarray,
    legal_universe: Any,
    verbose: bool = True,
) -> ProfileResult:
    """Benchmark full pipeline execution.
    
    Target: < 600s for 40-stud model
    
    Args:
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        verbose: Print progress
    
    Returns:
        ProfileResult
    """
    from rubric.pack.pipeline import run_pipeline, PipelineConfig
    
    config = PipelineConfig(
        verbose=False,
        enable_feature_grid=True,
        enable_master_solver=True,
    )
    
    with profile_block("Full Pipeline", verbose) as result:
        pipeline_result = run_pipeline(
            target_grid,
            legal_universe,
            config,
        )
        result.metadata['num_placements'] = len(pipeline_result.placements)
        result.metadata['success'] = pipeline_result.success
    
    return result


# ===========================================================================
# Benchmark Suite Runner
# ===========================================================================


def run_standard_benchmarks(
    target_grid: np.ndarray,
    legal_universe: Any,
    verbose: bool = True,
) -> BenchmarkSuite:
    """Run standard benchmark suite.
    
    From TDD §21.3.
    
    Args:
        target_grid: Target voxel grid
        legal_universe: Legal part universe
        verbose: Print progress
    
    Returns:
        BenchmarkSuite with results
    """
    suite = BenchmarkSuite()
    
    if verbose:
        print("Running Standard Benchmarks...")
        print("=" * 60)
    
    # Benchmark 1: Candidate Generation
    result = benchmark_candidate_generation(target_grid, legal_universe, verbose)
    suite.add(result)
    
    # Benchmark 2: FFT Scoring
    result = benchmark_fft_scoring(50, verbose)
    suite.add(result)
    
    # Benchmark 3: Full Pipeline
    result = benchmark_full_pipeline(target_grid, legal_universe, verbose)
    suite.add(result)
    
    if verbose:
        print("=" * 60)
        print(suite.summary())
    
    return suite


def check_performance_targets(suite: BenchmarkSuite) -> bool:
    """Check if benchmark suite meets performance targets.
    
    From TDD §21.3.
    
    Args:
        suite: Benchmark suite
    
    Returns:
        True if all targets met
    """
    targets = {
        "Candidate Generation": 60.0,
        "FFT Scoring": 1.0,
        "Full Pipeline": 600.0,
    }
    
    status = suite.check_targets(targets)
    
    all_passed = all(status.values())
    
    print("\nPerformance Target Check:")
    print("=" * 60)
    for name, passed in status.items():
        result = suite.get_result(name)
        if result:
            target = targets[name]
            status_icon = "✓" if passed else "✗"
            print(f"{status_icon} {name}: {result.time_seconds:.2f}s / {target:.0f}s")
    print("=" * 60)
    
    if all_passed:
        print("✓ All performance targets met!")
    else:
        print("✗ Some performance targets not met")
    
    return all_passed


# ===========================================================================
# Bottleneck Detection
# ===========================================================================


@dataclass
class Bottleneck:
    """A performance bottleneck."""
    name: str
    time_seconds: float
    percentage: float
    suggestions: list[str] = field(default_factory=list)


def identify_bottlenecks(
    suite: BenchmarkSuite,
    threshold_percentage: float = 10.0,
) -> list[Bottleneck]:
    """Identify performance bottlenecks.
    
    Args:
        suite: Benchmark suite
        threshold_percentage: Minimum percentage to be considered bottleneck
    
    Returns:
        List of bottlenecks
    """
    total_time = sum(r.time_seconds for r in suite.results)
    
    bottlenecks = []
    for result in suite.results:
        percentage = (result.time_seconds / total_time * 100) if total_time > 0 else 0
        
        if percentage >= threshold_percentage:
            suggestions = []
            
            # Heuristic suggestions
            if "Candidate" in result.name:
                suggestions.append("Consider parallel candidate generation")
                suggestions.append("Implement candidate pruning")
                suggestions.append("Cache geometry computations")
            elif "FFT" in result.name:
                suggestions.append("Use GPU-accelerated FFT (cupy)")
                suggestions.append("Reduce grid resolution for initial screening")
            elif "Pipeline" in result.name:
                suggestions.append("Enable only necessary passes")
                suggestions.append("Set time limits on solver passes")
            
            bottlenecks.append(Bottleneck(
                name=result.name,
                time_seconds=result.time_seconds,
                percentage=percentage,
                suggestions=suggestions,
            ))
    
    return sorted(bottlenecks, key=lambda b: b.percentage, reverse=True)


def report_bottlenecks(bottlenecks: list[Bottleneck]):
    """Print bottleneck report.
    
    Args:
        bottlenecks: List of bottlenecks
    """
    print("\nBottleneck Analysis:")
    print("=" * 60)
    
    if not bottlenecks:
        print("No significant bottlenecks detected")
        return
    
    for i, bottleneck in enumerate(bottlenecks, 1):
        print(f"\n{i}. {bottleneck.name}")
        print(f"   Time: {bottleneck.time_seconds:.2f}s ({bottleneck.percentage:.1f}%)")
        
        if bottleneck.suggestions:
            print("   Suggestions:")
            for suggestion in bottleneck.suggestions:
                print(f"   - {suggestion}")
    
    print("=" * 60)

