"""Tests for Phase 7: Scale Search & Macro Passes.

Tests cover:
- Scale search modes (fixed, range, macro-aware)
- Candidate scale generation
- Resonant scale computation
- Pareto frontier filtering
- Scale evaluation
"""

from __future__ import annotations

import pytest
import numpy as np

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


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def mesh_bounds():
    """Simple mesh bounds (100mm x 100mm x 100mm)."""
    return (100.0, 100.0, 100.0)


@pytest.fixture
def fixed_config():
    """Fixed scale configuration."""
    return ScaleSearchConfig(
        mode=ScaleMode.FIXED,
        fixed_studs=32,
    )


@pytest.fixture
def range_config():
    """Range scale configuration."""
    return ScaleSearchConfig(
        mode=ScaleMode.RANGE,
        range_min=20,
        range_max=40,
        range_step=4,
    )


@pytest.fixture
def macro_aware_config():
    """Macro-aware scale configuration."""
    return ScaleSearchConfig(
        mode=ScaleMode.MACRO_AWARE,
        range_min=20,
        range_max=40,
        range_step=4,
        enable_macro_aware=True,
        resonance_delta=1,
    )


@pytest.fixture
def simple_primitive():
    """Simple primitive fit."""
    return PrimitiveFit(
        primitive_type="cuboid",
        bbox_min=(0, 0, 0),
        bbox_max=(10, 10, 10),
        size_mm=(50.0, 50.0, 50.0),
        fit_energy=0.1,
        volume_coverage=0.9,
        matching_parts=[],
    )


@pytest.fixture
def primitive_with_parts(simple_primitive):
    """Primitive with matching macro parts."""
    # Mock part
    class MockPart:
        def __init__(self, size):
            self.size_studs = (size, size, size)
            self.geometry = type('obj', (object,), {
                'bounding_box': (size, size, size)
            })()
    
    simple_primitive.matching_parts = [
        MockPart(6),
        MockPart(8),
    ]
    return simple_primitive


# ===========================================================================
# Test Scale Mode Configuration
# ===========================================================================


def test_fixed_mode_config(fixed_config):
    """Test fixed mode configuration."""
    assert fixed_config.mode == ScaleMode.FIXED
    assert fixed_config.fixed_studs == 32


def test_range_mode_config(range_config):
    """Test range mode configuration."""
    assert range_config.mode == ScaleMode.RANGE
    assert range_config.range_min == 20
    assert range_config.range_max == 40
    assert range_config.range_step == 4


def test_macro_aware_mode_config(macro_aware_config):
    """Test macro-aware mode configuration."""
    assert macro_aware_config.mode == ScaleMode.MACRO_AWARE
    assert macro_aware_config.enable_macro_aware is True
    assert macro_aware_config.resonance_delta == 1


# ===========================================================================
# Test Candidate Scale Generation
# ===========================================================================


def test_generate_fixed_scale(mesh_bounds, fixed_config):
    """Test fixed scale generation."""
    scales = generate_candidate_scales(mesh_bounds, fixed_config)
    assert scales == [32]


def test_generate_range_scales(mesh_bounds, range_config):
    """Test range scale generation."""
    scales = generate_candidate_scales(mesh_bounds, range_config)
    
    # Should include min, max, and intermediate steps
    assert 20 in scales
    assert 40 in scales
    assert len(scales) >= 3  # At least min, one middle, max
    
    # Should be sorted
    assert scales == sorted(scales)
    
    # Should respect step size (approximately)
    for i in range(len(scales) - 1):
        assert scales[i+1] - scales[i] <= range_config.range_step + 1


def test_generate_macro_aware_scales_no_primitives(mesh_bounds, macro_aware_config):
    """Test macro-aware scale generation without primitives."""
    scales = generate_candidate_scales(mesh_bounds, macro_aware_config, None)
    
    # Should fall back to range mode
    assert 20 in scales
    assert 40 in scales
    assert len(scales) >= 3


def test_generate_macro_aware_scales_with_primitives(
    mesh_bounds, macro_aware_config, primitive_with_parts
):
    """Test macro-aware scale generation with primitives."""
    scales = generate_candidate_scales(
        mesh_bounds, macro_aware_config, [primitive_with_parts]
    )
    
    # Should include base range scales
    assert 20 in scales
    assert 40 in scales
    
    # Should include resonant scales (and nearby)
    # Primitive is 50mm (0.5 of mesh), parts are 6 and 8 studs
    # Resonant scales: 6/0.5 = 12, 8/0.5 = 16
    # These are outside range [20, 40], so won't be added
    # But if they were in range, they'd be there
    
    assert len(scales) >= 3
    assert scales == sorted(set(scales))


def test_generate_scales_max_limit(mesh_bounds):
    """Test that max_scales_to_evaluate is respected."""
    config = ScaleSearchConfig(
        mode=ScaleMode.RANGE,
        range_min=10,
        range_max=100,
        range_step=1,  # Would generate 91 scales
        max_scales_to_evaluate=10,
    )

    scales = generate_candidate_scales(mesh_bounds, config)

    # Should be limited to ~10 scales (may be 11 if endpoint added)
    assert len(scales) <= 11

    # Should still include endpoints
    assert 10 in scales
    assert 100 in scales


# ===========================================================================
# Test Resonant Scale Computation
# ===========================================================================


def test_compute_resonant_scales_simple(mesh_bounds, primitive_with_parts, macro_aware_config):
    """Test resonant scale computation."""
    resonant = compute_resonant_scales(primitive_with_parts, mesh_bounds, macro_aware_config)
    
    # Primitive is 50mm (0.5 of 100mm mesh), parts are 6 and 8 studs
    # Resonant scales: 6/0.5 = 12, 8/0.5 = 16
    assert 12 in resonant
    assert 16 in resonant


def test_compute_resonant_scales_no_parts(mesh_bounds, simple_primitive, macro_aware_config):
    """Test resonant scale computation with no matching parts."""
    resonant = compute_resonant_scales(simple_primitive, mesh_bounds, macro_aware_config)
    
    # Should return empty list
    assert resonant == []


# ===========================================================================
# Test Pareto Frontier
# ===========================================================================


def test_scale_result_dominates():
    """Test Pareto dominance check."""
    # Create two results
    r1 = ScaleResult(
        scale_studs=20,
        fidelity_error=0.1,
        total_cost_usd=10.0,
        part_count=100,
        stability_score=0.8,  # Will be negated to -0.8
        rarity_penalty=0.05,
        instruction_complexity=50.0,
        style_penalty=0.02,
        solve_time=1.0,
        converged=True,
        num_placements=100,
    )
    
    r2 = ScaleResult(
        scale_studs=30,
        fidelity_error=0.2,  # Worse
        total_cost_usd=8.0,  # Better
        part_count=90,  # Better
        stability_score=0.7,  # Worse (will be negated to -0.7)
        rarity_penalty=0.06,  # Worse
        instruction_complexity=45.0,  # Better
        style_penalty=0.03,  # Worse
        solve_time=1.5,
        converged=True,
        num_placements=90,
    )
    
    # Neither dominates the other (mixed better/worse)
    objectives = ['fidelity', 'cost', 'part', 'stability']
    assert not r1.dominates(r2, objectives)
    assert not r2.dominates(r1, objectives)


def test_pareto_filter_single_result():
    """Test Pareto filter with single result."""
    results = [
        ScaleResult(
            scale_studs=20,
            fidelity_error=0.1,
            total_cost_usd=10.0,
            part_count=100,
            stability_score=0.8,
            rarity_penalty=0.05,
            instruction_complexity=50.0,
            style_penalty=0.02,
            solve_time=1.0,
            converged=True,
            num_placements=100,
        )
    ]
    
    pareto = pareto_filter(results, ['fidelity', 'cost'])
    assert len(pareto) == 1
    assert pareto[0] is results[0]


def test_pareto_filter_dominated():
    """Test Pareto filter with dominated result."""
    r1 = ScaleResult(
        scale_studs=20,
        fidelity_error=0.1,  # Better
        total_cost_usd=10.0,  # Better
        part_count=100,
        stability_score=0.8,
        rarity_penalty=0.05,
        instruction_complexity=50.0,
        style_penalty=0.02,
        solve_time=1.0,
        converged=True,
        num_placements=100,
    )
    
    r2 = ScaleResult(
        scale_studs=30,
        fidelity_error=0.2,  # Worse
        total_cost_usd=15.0,  # Worse
        part_count=120,
        stability_score=0.7,
        rarity_penalty=0.06,
        instruction_complexity=60.0,
        style_penalty=0.03,
        solve_time=1.5,
        converged=True,
        num_placements=120,
    )
    
    results = [r1, r2]
    pareto = pareto_filter(results, ['fidelity', 'cost'])
    
    # r1 dominates r2 on both objectives
    assert len(pareto) == 1
    assert pareto[0] is r1


def test_pareto_filter_non_dominated():
    """Test Pareto filter with non-dominated results."""
    r1 = ScaleResult(
        scale_studs=20,
        fidelity_error=0.1,  # Better fidelity
        total_cost_usd=15.0,  # Worse cost
        part_count=100,
        stability_score=0.8,
        rarity_penalty=0.05,
        instruction_complexity=50.0,
        style_penalty=0.02,
        solve_time=1.0,
        converged=True,
        num_placements=100,
    )
    
    r2 = ScaleResult(
        scale_studs=30,
        fidelity_error=0.2,  # Worse fidelity
        total_cost_usd=10.0,  # Better cost
        part_count=90,
        stability_score=0.7,
        rarity_penalty=0.06,
        instruction_complexity=45.0,
        style_penalty=0.03,
        solve_time=1.5,
        converged=True,
        num_placements=90,
    )
    
    results = [r1, r2]
    pareto = pareto_filter(results, ['fidelity', 'cost'])
    
    # Neither dominates, both on Pareto frontier
    assert len(pareto) == 2
    assert r1 in pareto
    assert r2 in pareto


# ===========================================================================
# Test Scale Evaluation
# ===========================================================================


def test_evaluate_scale(mesh_bounds, fixed_config):
    """Test scale evaluation."""
    result = evaluate_scale(32, mesh_bounds, fixed_config)
    
    assert result.scale_studs == 32
    assert result.fidelity_error >= 0
    assert result.total_cost_usd >= 0
    assert result.part_count >= 0
    assert result.solve_time >= 0
    assert result.converged is True


# ===========================================================================
# Test Scale Search
# ===========================================================================


def test_search_scales_fixed(mesh_bounds, fixed_config):
    """Test scale search in fixed mode."""
    result = search_scales(mesh_bounds, fixed_config)
    
    assert result.mode == ScaleMode.FIXED
    assert result.best_scale == 32
    assert result.total_scales_evaluated == 1
    assert len(result.all_results) == 1
    assert len(result.pareto_frontier) == 1


def test_search_scales_range(mesh_bounds, range_config):
    """Test scale search in range mode."""
    result = search_scales(mesh_bounds, range_config)
    
    assert result.mode == ScaleMode.RANGE
    assert 20 <= result.best_scale <= 40
    assert result.total_scales_evaluated >= 3
    assert len(result.all_results) >= 3
    assert len(result.pareto_frontier) >= 1
    assert len(result.pareto_frontier) <= len(result.all_results)


def test_search_scales_macro_aware(mesh_bounds, macro_aware_config, primitive_with_parts):
    """Test scale search in macro-aware mode."""
    result = search_scales(mesh_bounds, macro_aware_config, [primitive_with_parts])
    
    assert result.mode == ScaleMode.MACRO_AWARE
    assert 20 <= result.best_scale <= 40
    assert result.total_scales_evaluated >= 3
    assert len(result.pareto_frontier) >= 1


# ===========================================================================
# Test Error Handling
# ===========================================================================


def test_fixed_mode_missing_studs(mesh_bounds):
    """Test fixed mode with missing fixed_studs."""
    config = ScaleSearchConfig(mode=ScaleMode.FIXED)
    
    with pytest.raises(ValueError, match="fixed_studs required"):
        generate_candidate_scales(mesh_bounds, config)


def test_range_mode_missing_bounds(mesh_bounds):
    """Test range mode with missing bounds."""
    config = ScaleSearchConfig(mode=ScaleMode.RANGE)
    
    with pytest.raises(ValueError, match="range_min and range_max required"):
        generate_candidate_scales(mesh_bounds, config)


def test_macro_aware_mode_missing_bounds(mesh_bounds):
    """Test macro-aware mode with missing bounds."""
    config = ScaleSearchConfig(mode=ScaleMode.MACRO_AWARE)
    
    with pytest.raises(ValueError, match="range_min and range_max required"):
        generate_candidate_scales(mesh_bounds, config)

