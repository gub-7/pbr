"""Error handling and graceful degradation utilities.

From TDD §22 Phase 9.6: Error handling and graceful degradation

This module provides:
- Robust error handling
- Graceful degradation strategies
- Error recovery mechanisms
- Validation and sanity checks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable, Any
import traceback
import logging


# ===========================================================================
# Error Severity
# ===========================================================================


class ErrorSeverity(Enum):
    """Error severity levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Error:
    """An error or warning."""
    severity: ErrorSeverity
    message: str
    exception: Optional[Exception] = None
    context: dict = field(default_factory=dict)
    traceback_str: Optional[str] = None
    
    def __str__(self) -> str:
        """String representation."""
        return f"[{self.severity.value.upper()}] {self.message}"


# ===========================================================================
# Error Handler
# ===========================================================================


class ErrorHandler:
    """Centralized error handling."""
    
    def __init__(self, verbose: bool = True):
        """Initialize error handler.
        
        Args:
            verbose: Print errors to console
        """
        self.verbose = verbose
        self.errors: list[Error] = []
        self.logger = logging.getLogger(__name__)
    
    def add_error(
        self,
        severity: ErrorSeverity,
        message: str,
        exception: Optional[Exception] = None,
        context: Optional[dict] = None,
    ):
        """Add an error.
        
        Args:
            severity: Error severity
            message: Error message
            exception: Optional exception
            context: Optional context dict
        """
        traceback_str = None
        if exception:
            traceback_str = traceback.format_exc()
        
        error = Error(
            severity=severity,
            message=message,
            exception=exception,
            context=context or {},
            traceback_str=traceback_str,
        )
        
        self.errors.append(error)
        
        if self.verbose:
            print(error)
        
        # Log to logger
        if severity == ErrorSeverity.DEBUG:
            self.logger.debug(message)
        elif severity == ErrorSeverity.INFO:
            self.logger.info(message)
        elif severity == ErrorSeverity.WARNING:
            self.logger.warning(message)
        elif severity == ErrorSeverity.ERROR:
            self.logger.error(message)
        elif severity == ErrorSeverity.CRITICAL:
            self.logger.critical(message)
    
    def has_errors(self) -> bool:
        """Check if any errors occurred."""
        return any(e.severity in [ErrorSeverity.ERROR, ErrorSeverity.CRITICAL] 
                  for e in self.errors)
    
    def has_critical_errors(self) -> bool:
        """Check if any critical errors occurred."""
        return any(e.severity == ErrorSeverity.CRITICAL for e in self.errors)
    
    def get_errors(self, severity: Optional[ErrorSeverity] = None) -> list[Error]:
        """Get errors, optionally filtered by severity.
        
        Args:
            severity: Optional severity filter
        
        Returns:
            List of errors
        """
        if severity is None:
            return self.errors
        return [e for e in self.errors if e.severity == severity]
    
    def clear(self):
        """Clear all errors."""
        self.errors = []
    
    def summary(self) -> str:
        """Generate error summary."""
        if not self.errors:
            return "No errors"
        
        counts = {}
        for error in self.errors:
            counts[error.severity] = counts.get(error.severity, 0) + 1
        
        lines = ["Error Summary:"]
        for severity in ErrorSeverity:
            count = counts.get(severity, 0)
            if count > 0:
                lines.append(f"  {severity.value}: {count}")
        
        return "\n".join(lines)


# ===========================================================================
# Graceful Degradation
# ===========================================================================


class DegradationStrategy(Enum):
    """Degradation strategies."""
    FAIL_FAST = "fail_fast"  # Fail immediately
    FALLBACK = "fallback"  # Try fallback approach
    SKIP = "skip"  # Skip failed component
    RETRY = "retry"  # Retry with different parameters


@dataclass
class DegradationConfig:
    """Configuration for graceful degradation."""
    strategy: DegradationStrategy = DegradationStrategy.FALLBACK
    max_retries: int = 3
    retry_delay_seconds: float = 0.1
    fallback_value: Any = None
    raise_on_critical: bool = True


def with_degradation(
    func: Callable,
    config: Optional[DegradationConfig] = None,
    error_handler: Optional[ErrorHandler] = None,
    context: Optional[dict] = None,
) -> Callable:
    """Decorator for graceful degradation.
    
    Args:
        func: Function to wrap
        config: Degradation config
        error_handler: Error handler
        context: Optional context
    
    Returns:
        Wrapped function
    """
    if config is None:
        config = DegradationConfig()
    
    if error_handler is None:
        error_handler = ErrorHandler()
    
    def wrapper(*args, **kwargs):
        attempts = 0
        last_exception = None
        
        while attempts < config.max_retries:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                attempts += 1
                
                error_handler.add_error(
                    ErrorSeverity.ERROR,
                    f"{func.__name__} failed (attempt {attempts}/{config.max_retries}): {e}",
                    exception=e,
                    context=context,
                )
                
                if config.strategy == DegradationStrategy.FAIL_FAST:
                    raise
                elif config.strategy == DegradationStrategy.RETRY:
                    if attempts < config.max_retries:
                        import time
                        time.sleep(config.retry_delay_seconds)
                        continue
                    else:
                        if config.raise_on_critical:
                            raise
                        return config.fallback_value
                elif config.strategy == DegradationStrategy.FALLBACK:
                    return config.fallback_value
                elif config.strategy == DegradationStrategy.SKIP:
                    return None
        
        # All retries failed
        if config.raise_on_critical:
            raise last_exception
        return config.fallback_value
    
    return wrapper


# ===========================================================================
# Validation
# ===========================================================================


@dataclass
class ValidationResult:
    """Result of validation."""
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    
    def add_error(self, message: str):
        """Add an error."""
        self.errors.append(message)
        self.valid = False
    
    def add_warning(self, message: str):
        """Add a warning."""
        self.warnings.append(message)
    
    def summary(self) -> str:
        """Generate summary."""
        if self.valid:
            msg = "✓ Validation passed"
            if self.warnings:
                msg += f" ({len(self.warnings)} warnings)"
            return msg
        else:
            return f"✗ Validation failed ({len(self.errors)} errors)"


def validate_grid(grid: Any) -> ValidationResult:
    """Validate a voxel grid.
    
    Args:
        grid: Voxel grid (numpy array or FeatureVoxelGrid)
    
    Returns:
        ValidationResult
    """
    import numpy as np
    
    result = ValidationResult(valid=True)
    
    # Check if grid is valid
    if grid is None:
        result.add_error("Grid is None")
        return result
    
    # Get occupancy array
    if hasattr(grid, 'occupancy'):
        occupancy = grid.occupancy
    elif isinstance(grid, np.ndarray):
        occupancy = grid
    else:
        result.add_error(f"Invalid grid type: {type(grid)}")
        return result
    
    # Check shape
    if occupancy.ndim != 3:
        result.add_error(f"Grid must be 3D, got {occupancy.ndim}D")
    
    # Check size
    if occupancy.size == 0:
        result.add_error("Grid is empty")
    
    # Check for any occupied voxels
    if np.sum(occupancy) == 0:
        result.add_warning("Grid has no occupied voxels")
    
    # Check for reasonable size
    max_dim = max(occupancy.shape) if occupancy.ndim == 3 else 0
    if max_dim > 200:
        result.add_warning(f"Grid is very large ({max_dim} max dimension)")
    
    return result


def validate_legal_universe(universe: Any) -> ValidationResult:
    """Validate a legal universe.
    
    Args:
        universe: LegalUniverse
    
    Returns:
        ValidationResult
    """
    result = ValidationResult(valid=True)
    
    # Check if universe exists
    if universe is None:
        result.add_error("Legal universe is None")
        return result
    
    # Check parts
    if not hasattr(universe, 'parts'):
        result.add_error("Legal universe has no 'parts' attribute")
        return result
    
    if len(universe.parts) == 0:
        result.add_error("Legal universe has no parts")
    elif len(universe.parts) < 10:
        result.add_warning(f"Legal universe has only {len(universe.parts)} parts")
    
    return result


def validate_pipeline_config(config: Any) -> ValidationResult:
    """Validate pipeline configuration.
    
    Args:
        config: PipelineConfig
    
    Returns:
        ValidationResult
    """
    result = ValidationResult(valid=True)
    
    # Check if config exists
    if config is None:
        result.add_error("Pipeline config is None")
        return result
    
    # Check mode
    if not hasattr(config, 'mode'):
        result.add_error("Config has no 'mode' attribute")
    
    # Check for conflicting settings
    if hasattr(config, 'enable_master_solver') and hasattr(config, 'enable_fallback_to_greedy'):
        if not config.enable_master_solver and not config.enable_fallback_to_greedy:
            result.add_warning("Both master solver and greedy fallback disabled")
    
    # Check time limits
    if hasattr(config, 'time_limit_seconds'):
        if config.time_limit_seconds is not None and config.time_limit_seconds <= 0:
            result.add_error("Time limit must be positive")
    
    return result


# ===========================================================================
# Sanity Checks
# ===========================================================================


def sanity_check_solution(
    placements: list,
    target_grid: Any,
    legal_universe: Any,
) -> ValidationResult:
    """Perform sanity checks on a solution.
    
    Args:
        placements: List of placements
        target_grid: Target voxel grid
        legal_universe: Legal universe
    
    Returns:
        ValidationResult
    """
    result = ValidationResult(valid=True)
    
    # Check placements exist
    if not placements:
        result.add_warning("Solution has no placements")
        return result
    
    # Check for duplicate positions
    positions = set()
    for p in placements:
        if hasattr(p, 'position'):
            pos = p.position
        elif hasattr(p, 'x') and hasattr(p, 'y') and hasattr(p, 'z'):
            pos = (p.x, p.y, p.z)
        else:
            continue
        
        if pos in positions:
            result.add_warning(f"Duplicate placement at {pos}")
        positions.add(pos)
    
    # Check parts are in legal universe
    if legal_universe and hasattr(legal_universe, 'parts'):
        legal_part_ids = {p.id for p in legal_universe.parts}
        
        for p in placements:
            part_id = p.part_id if hasattr(p, 'part_id') else p.part.id if hasattr(p, 'part') else None
            
            if part_id and part_id not in legal_part_ids:
                result.add_error(f"Part {part_id} not in legal universe")
    
    return result

