"""Parameter tuning utilities for solver optimization.

From TDD §22 Phase 9.2-9.4: Parameter tuning
- Candidate pruning tuning
- Objective weight tuning
- Style penalty calibration

This module provides tools for:
- Grid search over parameter spaces
- Objective weight optimization
- Style penalty calibration
- Parameter sensitivity analysis
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable, Any
import numpy as np
from itertools import product


# ===========================================================================
# Tuning Configuration
# ===========================================================================


@dataclass
class ParameterRange:
    """Range of values for a parameter."""
    name: str
    values: list[Any]
    
    def __len__(self) -> int:
        return len(self.values)


@dataclass
class TuningConfig:
    """Configuration for parameter tuning."""
    # Parameter ranges
    parameters: list[ParameterRange] = field(default_factory=list)
    
    # Evaluation
    metric: str = "fidelity_error"  # Metric to optimize
    minimize: bool = True  # Minimize (True) or maximize (False)
    
    # Search
    max_evaluations: int = 100
    early_stopping: bool = True
    early_stopping_patience: int = 10
    
    # Validation
    use_validation_set: bool = True
    validation_split: float = 0.2
    
    def add_parameter(self, name: str, values: list[Any]):
        """Add a parameter to tune."""
        self.parameters.append(ParameterRange(name, values))
    
    def num_combinations(self) -> int:
        """Total number of parameter combinations."""
        if not self.parameters:
            return 0
        return np.prod([len(p) for p in self.parameters])


# ===========================================================================
# Tuning Results
# ===========================================================================


@dataclass
class TuningResult:
    """Result of parameter tuning."""
    best_parameters: dict[str, Any]
    best_score: float
    all_results: list[dict] = field(default_factory=list)
    
    def summary(self) -> str:
        """Generate summary report."""
        lines = [
            "Tuning Results:",
            "=" * 60,
            f"Best Score: {self.best_score:.4f}",
            "Best Parameters:",
        ]
        
        for name, value in self.best_parameters.items():
            lines.append(f"  {name}: {value}")
        
        lines.append("=" * 60)
        lines.append(f"Total Evaluations: {len(self.all_results)}")
        
        return "\n".join(lines)


# ===========================================================================
# Grid Search
# ===========================================================================


def grid_search(
    config: TuningConfig,
    evaluate_fn: Callable[[dict], float],
    verbose: bool = True,
) -> TuningResult:
    """Perform grid search over parameter space.
    
    Args:
        config: Tuning configuration
        evaluate_fn: Function that takes parameters dict and returns score
        verbose: Print progress
    
    Returns:
        TuningResult with best parameters
    """
    if not config.parameters:
        raise ValueError("No parameters specified for tuning")
    
    # Generate all combinations
    param_names = [p.name for p in config.parameters]
    param_values = [p.values for p in config.parameters]
    combinations = list(product(*param_values))
    
    # Limit to max_evaluations
    if len(combinations) > config.max_evaluations:
        # Random sample
        indices = np.random.choice(
            len(combinations),
            config.max_evaluations,
            replace=False
        )
        combinations = [combinations[i] for i in indices]
    
    if verbose:
        print(f"Grid Search: {len(combinations)} combinations")
        print("=" * 60)
    
    # Evaluate all combinations
    best_score = float('inf') if config.minimize else float('-inf')
    best_params = {}
    all_results = []
    
    no_improvement_count = 0
    
    for i, values in enumerate(combinations):
        params = dict(zip(param_names, values))
        
        try:
            score = evaluate_fn(params)
        except Exception as e:
            if verbose:
                print(f"✗ Evaluation {i+1}/{len(combinations)} failed: {e}")
            continue
        
        all_results.append({
            'parameters': params.copy(),
            'score': score,
        })
        
        # Check if best
        is_better = (score < best_score) if config.minimize else (score > best_score)
        
        if is_better:
            best_score = score
            best_params = params.copy()
            no_improvement_count = 0
            
            if verbose:
                print(f"✓ New best: {score:.4f} {params}")
        else:
            no_improvement_count += 1
        
        # Early stopping
        if config.early_stopping and no_improvement_count >= config.early_stopping_patience:
            if verbose:
                print(f"Early stopping after {i+1} evaluations")
            break
        
        if verbose and (i + 1) % 10 == 0:
            print(f"Progress: {i+1}/{len(combinations)}")
    
    if verbose:
        print("=" * 60)
    
    return TuningResult(
        best_parameters=best_params,
        best_score=best_score,
        all_results=all_results,
    )


# ===========================================================================
# Objective Weight Tuning
# ===========================================================================


def create_objective_weight_config(
    coverage_range: Optional[list[float]] = None,
    fidelity_range: Optional[list[float]] = None,
    cost_range: Optional[list[float]] = None,
    structural_range: Optional[list[float]] = None,
) -> TuningConfig:
    """Create tuning config for objective weights.
    
    From TDD §22 Phase 9.3.
    
    Args:
        coverage_range: Range for coverage weight
        fidelity_range: Range for surface fidelity weight
        cost_range: Range for cost weight
        structural_range: Range for structural weight
    
    Returns:
        TuningConfig
    """
    config = TuningConfig(
        metric="fidelity_error",
        minimize=True,
        max_evaluations=50,
    )
    
    # Default ranges
    if coverage_range is None:
        coverage_range = [0.5, 1.0, 2.0]
    if fidelity_range is None:
        fidelity_range = [0.5, 1.0, 2.0]
    if cost_range is None:
        cost_range = [0.1, 0.5, 1.0]
    if structural_range is None:
        structural_range = [0.5, 1.0, 2.0]
    
    config.add_parameter("coverage_weight", coverage_range)
    config.add_parameter("fidelity_weight", fidelity_range)
    config.add_parameter("cost_weight", cost_range)
    config.add_parameter("structural_weight", structural_range)
    
    return config


def tune_objective_weights(
    evaluate_fn: Callable[[dict], float],
    config: Optional[TuningConfig] = None,
    verbose: bool = True,
) -> TuningResult:
    """Tune objective weights.
    
    Args:
        evaluate_fn: Function that takes weight dict and returns score
        config: Optional tuning config
        verbose: Print progress
    
    Returns:
        TuningResult with best weights
    """
    if config is None:
        config = create_objective_weight_config()
    
    if verbose:
        print("Tuning Objective Weights...")
    
    return grid_search(config, evaluate_fn, verbose)


# ===========================================================================
# Style Penalty Calibration
# ===========================================================================


def create_style_penalty_config(
    technic_penalty_range: Optional[list[float]] = None,
    modified_penalty_range: Optional[list[float]] = None,
    rare_penalty_range: Optional[list[float]] = None,
) -> TuningConfig:
    """Create tuning config for style penalties.
    
    From TDD §22 Phase 9.4.
    
    Args:
        technic_penalty_range: Range for technic part penalty
        modified_penalty_range: Range for modified part penalty
        rare_penalty_range: Range for rare part penalty
    
    Returns:
        TuningConfig
    """
    config = TuningConfig(
        metric="style_score",
        minimize=True,
        max_evaluations=30,
    )
    
    # Default ranges
    if technic_penalty_range is None:
        technic_penalty_range = [0.0, 0.1, 0.2, 0.5]
    if modified_penalty_range is None:
        modified_penalty_range = [0.0, 0.1, 0.2]
    if rare_penalty_range is None:
        rare_penalty_range = [0.0, 0.05, 0.1, 0.2]
    
    config.add_parameter("technic_penalty", technic_penalty_range)
    config.add_parameter("modified_penalty", modified_penalty_range)
    config.add_parameter("rare_penalty", rare_penalty_range)
    
    return config


def calibrate_style_penalties(
    evaluate_fn: Callable[[dict], float],
    config: Optional[TuningConfig] = None,
    verbose: bool = True,
) -> TuningResult:
    """Calibrate style penalties.
    
    Args:
        evaluate_fn: Function that takes penalty dict and returns score
        config: Optional tuning config
        verbose: Print progress
    
    Returns:
        TuningResult with best penalties
    """
    if config is None:
        config = create_style_penalty_config()
    
    if verbose:
        print("Calibrating Style Penalties...")
    
    return grid_search(config, evaluate_fn, verbose)


# ===========================================================================
# Candidate Pruning Tuning
# ===========================================================================


def create_candidate_pruning_config(
    max_candidates_range: Optional[list[int]] = None,
    score_threshold_range: Optional[list[float]] = None,
    diversity_factor_range: Optional[list[float]] = None,
) -> TuningConfig:
    """Create tuning config for candidate pruning.
    
    From TDD §22 Phase 9.2.
    
    Args:
        max_candidates_range: Range for max candidates
        score_threshold_range: Range for score threshold
        diversity_factor_range: Range for diversity factor
    
    Returns:
        TuningConfig
    """
    config = TuningConfig(
        metric="solve_time",
        minimize=True,
        max_evaluations=40,
    )
    
    # Default ranges
    if max_candidates_range is None:
        max_candidates_range = [100, 500, 1000, 5000]
    if score_threshold_range is None:
        score_threshold_range = [0.1, 0.3, 0.5, 0.7]
    if diversity_factor_range is None:
        diversity_factor_range = [0.5, 1.0, 2.0]
    
    config.add_parameter("max_candidates", max_candidates_range)
    config.add_parameter("score_threshold", score_threshold_range)
    config.add_parameter("diversity_factor", diversity_factor_range)
    
    return config


def tune_candidate_pruning(
    evaluate_fn: Callable[[dict], float],
    config: Optional[TuningConfig] = None,
    verbose: bool = True,
) -> TuningResult:
    """Tune candidate pruning parameters.
    
    Args:
        evaluate_fn: Function that takes pruning params and returns solve time
        config: Optional tuning config
        verbose: Print progress
    
    Returns:
        TuningResult with best pruning parameters
    """
    if config is None:
        config = create_candidate_pruning_config()
    
    if verbose:
        print("Tuning Candidate Pruning...")
    
    return grid_search(config, evaluate_fn, verbose)


# ===========================================================================
# Sensitivity Analysis
# ===========================================================================


@dataclass
class SensitivityResult:
    """Result of sensitivity analysis."""
    parameter: str
    baseline_score: float
    sensitivities: dict[Any, float] = field(default_factory=dict)
    
    def most_sensitive_value(self) -> tuple[Any, float]:
        """Get value with highest sensitivity."""
        if not self.sensitivities:
            return None, 0.0
        
        max_value = None
        max_sensitivity = 0.0
        
        for value, sensitivity in self.sensitivities.items():
            if abs(sensitivity) > abs(max_sensitivity):
                max_sensitivity = sensitivity
                max_value = value
        
        return max_value, max_sensitivity


def sensitivity_analysis(
    parameter: ParameterRange,
    baseline_params: dict[str, Any],
    evaluate_fn: Callable[[dict], float],
    verbose: bool = True,
) -> SensitivityResult:
    """Perform sensitivity analysis on a single parameter.
    
    Args:
        parameter: Parameter to analyze
        baseline_params: Baseline parameter values
        evaluate_fn: Evaluation function
        verbose: Print progress
    
    Returns:
        SensitivityResult
    """
    # Evaluate baseline
    baseline_score = evaluate_fn(baseline_params)
    
    sensitivities = {}
    
    for value in parameter.values:
        # Create modified params
        params = baseline_params.copy()
        params[parameter.name] = value
        
        # Evaluate
        score = evaluate_fn(params)
        
        # Compute sensitivity (relative change)
        sensitivity = (score - baseline_score) / baseline_score if baseline_score != 0 else 0
        sensitivities[value] = sensitivity
        
        if verbose:
            print(f"{parameter.name}={value}: score={score:.4f}, sensitivity={sensitivity:.2%}")
    
    return SensitivityResult(
        parameter=parameter.name,
        baseline_score=baseline_score,
        sensitivities=sensitivities,
    )

