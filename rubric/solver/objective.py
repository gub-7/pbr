"""Objective function implementation for master solver.

From TDD §10: Master Optimization: Set Cover / Set Partitioning
From TDD §22 Phase 4.1: Objective function implementation

The objective function balances multiple competing goals:
1. Coverage: Maximize voxels filled
2. Fidelity: Match target surface accurately
3. Cost: Minimize part count and total cost
4. Structure: Prefer structurally sound placements
5. Aesthetics: Prefer visually appealing solutions
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from rubric.solver.frontier import Candidate
from rubric.grid.feature_grid import FeatureVoxelGrid


@dataclass
class ObjectiveWeights:
    """Weights for multi-objective optimization.
    
    From TDD §10.2: Objective function components.
    """
    # Coverage and fidelity
    coverage: float = 1000.0          # Points per voxel covered
    surface_fidelity: float = 500.0   # Bonus for matching surface normals
    interior_penalty: float = 100.0    # Penalty for filling interior voxels
    
    # Cost minimization
    part_count: float = 10.0          # Penalty per part used
    total_cost_usd: float = 100.0     # Penalty per dollar of cost
    rare_part_penalty: float = 50.0   # Extra penalty for rare parts
    
    # Structural quality
    structural_integrity: float = 200.0  # Bonus for good structural connections
    plate_lock_bonus: float = 100.0      # Bonus for plate-locking patterns
    cantilever_penalty: float = 300.0    # Penalty for unsupported cantilevers
    
    # Aesthetic quality
    large_part_bonus: float = 50.0    # Bonus for using larger parts
    surface_smoothness: float = 100.0  # Bonus for smooth surfaces
    symmetry_bonus: float = 150.0      # Bonus for respecting symmetry
    color_consistency: float = 75.0    # Bonus for consistent colors
    
    # Constraints (soft)
    overlap_penalty: float = 10000.0   # Huge penalty for overlapping parts
    out_of_bounds_penalty: float = 10000.0  # Huge penalty for parts outside target


@dataclass
class ObjectiveTerms:
    """Individual terms of the objective function.
    
    Used for debugging and analysis.
    """
    coverage_score: float = 0.0
    surface_fidelity_score: float = 0.0
    interior_penalty_score: float = 0.0
    part_count_score: float = 0.0
    total_cost_score: float = 0.0
    rare_part_score: float = 0.0
    structural_score: float = 0.0
    plate_lock_score: float = 0.0
    cantilever_score: float = 0.0
    large_part_score: float = 0.0
    surface_smoothness_score: float = 0.0
    symmetry_score: float = 0.0
    color_consistency_score: float = 0.0
    overlap_score: float = 0.0
    out_of_bounds_score: float = 0.0
    
    def total(self) -> float:
        """Compute total objective value."""
        return (
            self.coverage_score +
            self.surface_fidelity_score -
            self.interior_penalty_score -
            self.part_count_score -
            self.total_cost_score -
            self.rare_part_score +
            self.structural_score +
            self.plate_lock_score -
            self.cantilever_score +
            self.large_part_score +
            self.surface_smoothness_score +
            self.symmetry_score +
            self.color_consistency_score -
            self.overlap_score -
            self.out_of_bounds_score
        )


def compute_coverage_score(
    candidate: Candidate,
    target_grid: FeatureVoxelGrid,
    weights: ObjectiveWeights,
) -> float:
    """Compute coverage score for a candidate.
    
    Args:
        candidate: Candidate placement
        target_grid: Target voxel grid
        weights: Objective weights
        
    Returns:
        Coverage score (positive = good)
    """
    # Get voxels covered by this candidate
    part = candidate.part
    mask = part.geometry.occupancy_masks[candidate.rotation]
    pos = candidate.position
    
    covered_voxels = 0
    for dz in range(mask.shape[2]):
        for dy in range(mask.shape[1]):
            for dx in range(mask.shape[0]):
                if not mask[dx, dy, dz]:
                    continue
                    
                x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                
                # Check bounds
                if (0 <= x < target_grid.occupancy.shape[0] and
                    0 <= y < target_grid.occupancy.shape[1] and
                    0 <= z < target_grid.occupancy.shape[2]):
                    
                    if target_grid.occupancy[x, y, z]:
                        covered_voxels += 1
    
    return covered_voxels * weights.coverage


def compute_surface_fidelity_score(
    candidate: Candidate,
    target_grid: FeatureVoxelGrid,
    weights: ObjectiveWeights,
) -> float:
    """Compute surface fidelity score for a candidate.
    
    Measures how well the candidate matches the target surface normals.
    
    Args:
        candidate: Candidate placement
        target_grid: Target voxel grid
        weights: Objective weights
        
    Returns:
        Surface fidelity score (positive = good)
    """
    # Get voxels covered by this candidate
    part = candidate.part
    mask = part.geometry.occupancy_masks[candidate.rotation]
    pos = candidate.position
    
    fidelity_sum = 0.0
    surface_voxels = 0
    
    for dz in range(mask.shape[2]):
        for dy in range(mask.shape[1]):
            for dx in range(mask.shape[0]):
                if not mask[dx, dy, dz]:
                    continue
                    
                x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                
                # Check bounds
                if (0 <= x < target_grid.occupancy.shape[0] and
                    0 <= y < target_grid.occupancy.shape[1] and
                    0 <= z < target_grid.occupancy.shape[2]):
                    
                    # Check if this is a surface voxel
                    if target_grid.boundary_mask[x, y, z]:
                        surface_voxels += 1
                        # For now, just count surface voxels
                        # TODO: Compare normals when part has surface normal info
                        fidelity_sum += 1.0
    
    if surface_voxels == 0:
        return 0.0
    
    return (fidelity_sum / surface_voxels) * weights.surface_fidelity


def compute_interior_penalty(
    candidate: Candidate,
    target_grid: FeatureVoxelGrid,
    weights: ObjectiveWeights,
) -> float:
    """Compute interior penalty for a candidate.
    
    Penalizes filling interior voxels that shouldn't be visible.
    
    Args:
        candidate: Candidate placement
        target_grid: Target voxel grid
        weights: Objective weights
        
    Returns:
        Interior penalty (positive = bad, should be subtracted)
    """
    # Get voxels covered by this candidate
    part = candidate.part
    mask = part.geometry.occupancy_masks[candidate.rotation]
    pos = candidate.position
    
    interior_voxels = 0
    
    for dz in range(mask.shape[2]):
        for dy in range(mask.shape[1]):
            for dx in range(mask.shape[0]):
                if not mask[dx, dy, dz]:
                    continue
                    
                x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                
                # Check bounds
                if (0 <= x < target_grid.occupancy.shape[0] and
                    0 <= y < target_grid.occupancy.shape[1] and
                    0 <= z < target_grid.occupancy.shape[2]):
                    
                    # Check if this is an interior voxel (not on boundary)
                    if target_grid.occupancy[x, y, z] and not target_grid.boundary_mask[x, y, z]:
                        interior_voxels += 1
    
    return interior_voxels * weights.interior_penalty


def compute_cost_score(
    candidate: Candidate,
    weights: ObjectiveWeights,
) -> tuple[float, float, float]:
    """Compute cost-related scores for a candidate.
    
    Args:
        candidate: Candidate placement
        weights: Objective weights
        
    Returns:
        Tuple of (part_count_penalty, cost_penalty, rarity_penalty)
    """
    part = candidate.part
    
    # Part count penalty (always 1 part)
    part_count_penalty = weights.part_count
    
    # Total cost penalty
    cost_penalty = part.scoring.avg_cost_usd * weights.total_cost_usd
    
    # Rarity penalty
    rarity_penalty = part.scoring.rarity_penalty * weights.rare_part_penalty
    
    return part_count_penalty, cost_penalty, rarity_penalty


def compute_structural_score(
    candidate: Candidate,
    weights: ObjectiveWeights,
) -> tuple[float, float]:
    """Compute structural quality scores for a candidate.
    
    Args:
        candidate: Candidate placement
        weights: Objective weights
        
    Returns:
        Tuple of (structural_bonus, plate_lock_bonus)
    """
    part = candidate.part
    
    # Structural integrity bonus
    structural_bonus = part.scoring.structural_score * weights.structural_integrity
    
    # Plate lock bonus
    plate_lock_bonus = part.capabilities.plate_lock * weights.plate_lock_bonus
    
    return structural_bonus, plate_lock_bonus


def compute_aesthetic_score(
    candidate: Candidate,
    weights: ObjectiveWeights,
) -> tuple[float, float]:
    """Compute aesthetic quality scores for a candidate.
    
    Args:
        candidate: Candidate placement
        weights: Objective weights
        
    Returns:
        Tuple of (large_part_bonus, surface_smoothness_bonus)
    """
    part = candidate.part
    
    # Large part bonus (based on volume)
    volume = part.geometry.convex_hull_volume
    large_part_bonus = np.log1p(volume) * weights.large_part_bonus
    
    # Surface smoothness bonus
    smoothness_bonus = part.capabilities.surface_smoother * weights.surface_smoothness
    
    return large_part_bonus, smoothness_bonus


def compute_candidate_objective(
    candidate: Candidate,
    target_grid: FeatureVoxelGrid,
    weights: ObjectiveWeights,
    occupied_grid: Optional[np.ndarray] = None,
) -> ObjectiveTerms:
    """Compute full objective function for a candidate.
    
    Args:
        candidate: Candidate placement
        target_grid: Target voxel grid
        weights: Objective weights
        occupied_grid: Grid of already-placed parts (for overlap detection)
        
    Returns:
        ObjectiveTerms with all components computed
    """
    terms = ObjectiveTerms()
    
    # Coverage and fidelity
    terms.coverage_score = compute_coverage_score(candidate, target_grid, weights)
    terms.surface_fidelity_score = compute_surface_fidelity_score(candidate, target_grid, weights)
    terms.interior_penalty_score = compute_interior_penalty(candidate, target_grid, weights)
    
    # Cost
    part_count, cost, rarity = compute_cost_score(candidate, weights)
    terms.part_count_score = part_count
    terms.total_cost_score = cost
    terms.rare_part_score = rarity
    
    # Structure
    structural, plate_lock = compute_structural_score(candidate, weights)
    terms.structural_score = structural
    terms.plate_lock_score = plate_lock
    
    # Aesthetics
    large_part, smoothness = compute_aesthetic_score(candidate, weights)
    terms.large_part_score = large_part
    terms.surface_smoothness_score = smoothness
    
    # Check for overlap if occupied_grid provided
    if occupied_grid is not None:
        overlap_count = check_overlap(candidate, occupied_grid)
        terms.overlap_score = overlap_count * weights.overlap_penalty
    
    # Check for out-of-bounds
    out_of_bounds_count = check_out_of_bounds(candidate, target_grid)
    terms.out_of_bounds_score = out_of_bounds_count * weights.out_of_bounds_penalty
    
    return terms


def check_overlap(candidate: Candidate, occupied_grid: np.ndarray) -> int:
    """Check if candidate overlaps with already-placed parts.
    
    Args:
        candidate: Candidate placement
        occupied_grid: Boolean grid of occupied voxels
        
    Returns:
        Number of overlapping voxels
    """
    part = candidate.part
    mask = part.geometry.occupancy_masks[candidate.rotation]
    pos = candidate.position
    
    overlap_count = 0
    
    for dz in range(mask.shape[2]):
        for dy in range(mask.shape[1]):
            for dx in range(mask.shape[0]):
                if not mask[dx, dy, dz]:
                    continue
                    
                x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                
                # Check bounds
                if (0 <= x < occupied_grid.shape[0] and
                    0 <= y < occupied_grid.shape[1] and
                    0 <= z < occupied_grid.shape[2]):
                    
                    if occupied_grid[x, y, z]:
                        overlap_count += 1
    
    return overlap_count


def check_out_of_bounds(candidate: Candidate, target_grid: FeatureVoxelGrid) -> int:
    """Check if candidate extends outside target grid.
    
    Args:
        candidate: Candidate placement
        target_grid: Target voxel grid
        
    Returns:
        Number of voxels outside target
    """
    part = candidate.part
    mask = part.geometry.occupancy_masks[candidate.rotation]
    pos = candidate.position
    
    out_of_bounds_count = 0
    
    for dz in range(mask.shape[2]):
        for dy in range(mask.shape[1]):
            for dx in range(mask.shape[0]):
                if not mask[dx, dy, dz]:
                    continue
                    
                x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                
                # Check if out of bounds
                if (x < 0 or x >= target_grid.occupancy.shape[0] or
                    y < 0 or y >= target_grid.occupancy.shape[1] or
                    z < 0 or z >= target_grid.occupancy.shape[2]):
                    out_of_bounds_count += 1
                    continue
                
                # Check if extends into empty space
                if not target_grid.occupancy[x, y, z]:
                    out_of_bounds_count += 1
    
    return out_of_bounds_count


def compute_solution_objective(
    candidates: list[Candidate],
    selection: np.ndarray,
    target_grid: FeatureVoxelGrid,
    weights: ObjectiveWeights,
) -> ObjectiveTerms:
    """Compute objective for a complete solution.
    
    Args:
        candidates: List of all candidates
        selection: Binary array indicating which candidates are selected
        target_grid: Target voxel grid
        weights: Objective weights
        
    Returns:
        ObjectiveTerms for the complete solution
    """
    total_terms = ObjectiveTerms()
    
    # Build occupied grid
    occupied_grid = np.zeros(target_grid.occupancy.shape, dtype=bool)
    
    # Accumulate terms for each selected candidate
    for i, selected in enumerate(selection):
        if not selected:
            continue
            
        candidate = candidates[i]
        terms = compute_candidate_objective(candidate, target_grid, weights, occupied_grid)
        
        # Add to total
        total_terms.coverage_score += terms.coverage_score
        total_terms.surface_fidelity_score += terms.surface_fidelity_score
        total_terms.interior_penalty_score += terms.interior_penalty_score
        total_terms.part_count_score += terms.part_count_score
        total_terms.total_cost_score += terms.total_cost_score
        total_terms.rare_part_score += terms.rare_part_score
        total_terms.structural_score += terms.structural_score
        total_terms.plate_lock_score += terms.plate_lock_score
        total_terms.cantilever_score += terms.cantilever_score
        total_terms.large_part_score += terms.large_part_score
        total_terms.surface_smoothness_score += terms.surface_smoothness_score
        total_terms.symmetry_score += terms.symmetry_score
        total_terms.color_consistency_score += terms.color_consistency_score
        total_terms.overlap_score += terms.overlap_score
        total_terms.out_of_bounds_score += terms.out_of_bounds_score
        
        # Update occupied grid
        part = candidate.part
        mask = part.geometry.occupancy_masks[candidate.rotation]
        pos = candidate.position
        
        for dz in range(mask.shape[2]):
            for dy in range(mask.shape[1]):
                for dx in range(mask.shape[0]):
                    if not mask[dx, dy, dz]:
                        continue
                        
                    x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                    
                    if (0 <= x < occupied_grid.shape[0] and
                        0 <= y < occupied_grid.shape[1] and
                        0 <= z < occupied_grid.shape[2]):
                        occupied_grid[x, y, z] = True
    
    return total_terms

