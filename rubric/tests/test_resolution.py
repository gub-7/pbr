"""Tests for rubric.analysis.resolution — resolution sweep and selection.

Verifies:
- Candidate generation produces reasonable values
- Resolution sweep evaluates multiple candidates
- N selection strategies (min/opt/max) work correctly
- Sweep results can be serialized to JSON
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric.analysis.resolution import (
    CandidateResult,
    SweepResult,
    generate_candidates,
    _select_n_min,
    _select_n_opt,
    _select_n_max,
)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

class TestGenerateCandidates:
    def test_explicit_candidates(self) -> None:
        candidates = generate_candidates(explicit=[8, 16, 32])
        assert candidates == [8, 16, 32]

    def test_default_sweep(self) -> None:
        candidates = generate_candidates()
        assert len(candidates) >= 5
        assert all(c >= 4 for c in candidates)
        assert candidates == sorted(candidates)

    def test_feature_estimate_included(self) -> None:
        candidates = generate_candidates(feature_estimate=24)
        assert 24 in candidates

    def test_feature_estimate_neighbors(self) -> None:
        candidates = generate_candidates(feature_estimate=20)
        # Should include neighbors around 20
        assert any(15 <= c <= 17 for c in candidates)  # ~0.8*20
        assert any(23 <= c <= 25 for c in candidates)  # ~1.2*20

    def test_max_studs_clamp(self) -> None:
        candidates = generate_candidates(
            explicit=[100, 200, 300],
            max_studs=150,
        )
        assert all(c <= 150 for c in candidates)


# ---------------------------------------------------------------------------
# N selection strategies
# ---------------------------------------------------------------------------

class TestNSelection:
    def test_select_n_min_first_passing(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        results = [
            CandidateResult(
                n_studs=8, grid_dims=(8, 8, 8), n_occupied=100, n_parts=50,
                metrics=AggregateMetrics(all_features_pass=False),
                elapsed_s=0.1, passes_features=False,
            ),
            CandidateResult(
                n_studs=16, grid_dims=(16, 16, 16), n_occupied=200, n_parts=100,
                metrics=AggregateMetrics(all_features_pass=True),
                elapsed_s=0.2, passes_features=True,
            ),
            CandidateResult(
                n_studs=32, grid_dims=(32, 32, 32), n_occupied=400, n_parts=200,
                metrics=AggregateMetrics(all_features_pass=True),
                elapsed_s=0.4, passes_features=True,
            ),
        ]
        n_min = _select_n_min(results)
        assert n_min == 16

    def test_select_n_min_none_pass(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        results = [
            CandidateResult(
                n_studs=8, grid_dims=(8, 8, 8), n_occupied=100, n_parts=50,
                metrics=AggregateMetrics(all_features_pass=False),
                elapsed_s=0.1, passes_features=False,
            ),
        ]
        n_min = _select_n_min(results)
        assert n_min == 8  # fallback to smallest with occupied voxels

    def test_select_n_opt_single_candidate(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        results = [
            CandidateResult(
                n_studs=16, grid_dims=(16, 16, 16), n_occupied=200, n_parts=100,
                metrics=AggregateMetrics(mean_shape_error=0.1, mean_color_error=5.0),
                elapsed_s=0.2, passes_features=True,
            ),
        ]
        n_opt = _select_n_opt(results)
        assert n_opt == 16

    def test_select_n_max_within_budget(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        results = [
            CandidateResult(
                n_studs=8, grid_dims=(8, 8, 8), n_occupied=100, n_parts=50,
                metrics=AggregateMetrics(),
                elapsed_s=0.1, passes_features=True,
            ),
            CandidateResult(
                n_studs=16, grid_dims=(16, 16, 16), n_occupied=200, n_parts=100,
                metrics=AggregateMetrics(),
                elapsed_s=0.2, passes_features=True,
            ),
            CandidateResult(
                n_studs=32, grid_dims=(32, 32, 32), n_occupied=400, n_parts=300,
                metrics=AggregateMetrics(),
                elapsed_s=0.4, passes_features=True,
            ),
        ]
        n_max = _select_n_max(results, max_parts=150)
        assert n_max == 16  # 32 exceeds budget

    def test_select_n_max_no_budget(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        results = [
            CandidateResult(
                n_studs=8, grid_dims=(8, 8, 8), n_occupied=100, n_parts=50,
                metrics=AggregateMetrics(),
                elapsed_s=0.1, passes_features=True,
            ),
            CandidateResult(
                n_studs=32, grid_dims=(32, 32, 32), n_occupied=400, n_parts=200,
                metrics=AggregateMetrics(),
                elapsed_s=0.4, passes_features=True,
            ),
        ]
        n_max = _select_n_max(results, max_parts=None)
        assert n_max == 32


# ---------------------------------------------------------------------------
# SweepResult
# ---------------------------------------------------------------------------

class TestSweepResult:
    def test_to_dict(self) -> None:
        from rubric.analysis.metrics import AggregateMetrics

        result = CandidateResult(
            n_studs=16, grid_dims=(16, 16, 16), n_occupied=200, n_parts=100,
            metrics=AggregateMetrics(mean_shape_error=0.1, mean_color_error=5.0),
            elapsed_s=0.2, passes_features=True,
        )
        sweep = SweepResult(
            candidates=[result],
            n_min=16, n_opt=16, n_max=16,
            total_elapsed_s=0.5,
        )
        d = sweep.to_dict()
        assert d["n_min"] == 16
        assert d["n_opt"] == 16
        assert d["n_max"] == 16
        assert len(d["candidates"]) == 1
        assert d["candidates"][0]["n_studs"] == 16

    def test_save_json(self, tmp_path) -> None:
        import json
        from rubric.analysis.metrics import AggregateMetrics

        result = CandidateResult(
            n_studs=16, grid_dims=(16, 16, 16), n_occupied=200, n_parts=100,
            metrics=AggregateMetrics(),
            elapsed_s=0.2, passes_features=True,
        )
        sweep = SweepResult(candidates=[result], n_min=16, n_opt=16, n_max=16)

        path = tmp_path / "sweep.json"
        sweep.save_json(path)

        assert path.exists()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["n_min"] == 16

