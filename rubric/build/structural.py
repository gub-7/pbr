"""Structural analysis and feedback for buildable LEGO models.

From TDD §13: Structural Feedback Module
From TDD §22 Phase 5: Structural Feedback

This module implements structural validation checks and generates feedback cuts
for the master solver. The key structural properties checked are:

1. Global Connectivity: All parts must be connected in a single component
2. Anchor Paths: Each part must have a stable path to the ground/baseplate
3. Cantilevers: Unsupported spans must be within LEGO clutch power limits
4. Seam Staggering: Adjacent layers should have staggered seams for strength

Feedback cuts are constraints added to the master MILP to forbid structurally
invalid combinations of parts.
"""

from dataclasses import dataclass, field
from typing import List, Set, Tuple, Dict, Optional
from enum import Enum
import numpy as np
from collections import deque

from rubric.solver.frontier import Candidate
from rubric.catalog.catalog import PartDef


class StructuralViolationType(Enum):
    """Type of structural violation."""
    DISCONNECTED = "disconnected"           # Parts not connected
    NO_ANCHOR_PATH = "no_anchor_path"       # No path to ground
    CANTILEVER = "cantilever"               # Unsupported overhang
    WEAK_SEAM = "weak_seam"                 # Aligned seams across layers
    INSUFFICIENT_SUPPORT = "insufficient_support"  # Support ratio too low
    UNSTABLE_STACK = "unstable_stack"       # Top-heavy or unbalanced


@dataclass
class StructuralViolation:
    """A structural violation in the model.
    
    From TDD §13.2: Violation reporting.
    """
    type: StructuralViolationType
    severity: float  # 0.0 = minor, 1.0 = critical
    description: str
    affected_candidates: List[int]  # Indices of candidates involved
    suggested_fix: Optional[str] = None


@dataclass
class FeedbackCut:
    """A constraint to add to the master MILP.
    
    From TDD §13.3: Feedback cut generation.
    
    Cuts are linear constraints of the form:
    ∑_{i ∈ forbidden_set} x_i ≤ |forbidden_set| - 1
    
    This forbids selecting all candidates in the forbidden set simultaneously.
    """
    forbidden_candidates: Set[int]  # Indices of candidates that can't all be selected
    reason: str  # Human-readable explanation
    violation_type: StructuralViolationType


@dataclass
class StructuralAnalysisConfig:
    """Configuration for structural analysis.
    
    From TDD §13.1: Analysis parameters.
    """
    # Connectivity
    require_single_component: bool = True
    allow_floating_islands: bool = False
    
    # Anchor paths
    require_ground_anchor: bool = True
    max_anchor_distance: int = 10  # Max layers from ground
    
    # Cantilevers
    max_cantilever_studs: int = 4  # Max unsupported span in studs
    min_support_ratio: float = 0.3  # Min ratio of supported studs
    
    # Seam staggering
    check_seam_alignment: bool = True
    min_seam_offset: int = 2  # Min offset between seams in adjacent layers
    
    # Severity thresholds
    critical_severity: float = 0.8  # Violations above this are critical
    warning_severity: float = 0.3   # Violations above this are warnings


@dataclass
class StructuralAnalysisResult:
    """Result of structural analysis."""
    valid: bool
    violations: List[StructuralViolation]
    feedback_cuts: List[FeedbackCut]
    connectivity_components: int
    max_cantilever_length: int
    support_ratio: float
    has_ground_anchor: bool


class StructuralAnalyzer:
    """Analyzes structural properties of part placements.
    
    From TDD §13: Structural Feedback Module.
    """
    
    def __init__(self, config: Optional[StructuralAnalysisConfig] = None):
        """Initialize structural analyzer.
        
        Args:
            config: Analysis configuration
        """
        self.config = config or StructuralAnalysisConfig()
    
    def analyze(
        self,
        candidates: List[Candidate],
        selection: np.ndarray,
        grid_shape: Tuple[int, int, int],
    ) -> StructuralAnalysisResult:
        """Perform structural analysis on selected candidates.
        
        Args:
            candidates: List of all candidates
            selection: Binary array indicating selected candidates
            grid_shape: Shape of the voxel grid (X, Y, Z)
            
        Returns:
            StructuralAnalysisResult with violations and cuts
        """
        violations = []
        feedback_cuts = []
        
        # Get selected candidates
        selected_indices = np.where(selection)[0].tolist()
        selected_candidates = [candidates[i] for i in selected_indices]
        
        if len(selected_candidates) == 0:
            return StructuralAnalysisResult(
                valid=True,
                violations=[],
                feedback_cuts=[],
                connectivity_components=0,
                max_cantilever_length=0,
                support_ratio=1.0,
                has_ground_anchor=True,
            )
        
        # Build connectivity graph
        adjacency = self._build_adjacency_graph(selected_candidates, selected_indices)
        
        # Check 1: Global connectivity
        components = self._find_connected_components(adjacency)
        if self.config.require_single_component and len(components) > 1:
            violation, cuts = self._generate_disconnected_cuts(
                components,
                selected_indices,
            )
            violations.append(violation)
            feedback_cuts.extend(cuts)
        
        # Check 2: Anchor paths
        has_anchor, anchor_violations, anchor_cuts = self._check_anchor_paths(
            selected_candidates,
            selected_indices,
            adjacency,
            grid_shape,
        )
        violations.extend(anchor_violations)
        feedback_cuts.extend(anchor_cuts)
        
        # Check 3: Cantilevers
        max_cantilever, support_ratio, cantilever_violations, cantilever_cuts = (
            self._check_cantilevers(
                selected_candidates,
                selected_indices,
                grid_shape,
            )
        )
        violations.extend(cantilever_violations)
        feedback_cuts.extend(cantilever_cuts)
        
        # Check 4: Seam staggering
        if self.config.check_seam_alignment:
            seam_violations, seam_cuts = self._check_seam_staggering(
                selected_candidates,
                selected_indices,
            )
            violations.extend(seam_violations)
            feedback_cuts.extend(seam_cuts)
        
        # Determine overall validity
        critical_violations = [
            v for v in violations
            if v.severity >= self.config.critical_severity
        ]
        valid = len(critical_violations) == 0
        
        return StructuralAnalysisResult(
            valid=valid,
            violations=violations,
            feedback_cuts=feedback_cuts,
            connectivity_components=len(components),
            max_cantilever_length=max_cantilever,
            support_ratio=support_ratio,
            has_ground_anchor=has_anchor,
        )
    
    def _build_adjacency_graph(
        self,
        candidates: List[Candidate],
        indices: List[int],
    ) -> Dict[int, Set[int]]:
        """Build adjacency graph of connected parts.
        
        Two parts are connected if they share a stud connection or are
        vertically adjacent (plate-lock).
        
        Args:
            candidates: Selected candidates
            indices: Indices of selected candidates
            
        Returns:
            Adjacency dict: index -> set of connected indices
        """
        adjacency = {idx: set() for idx in indices}
        
        # Build occupancy map with part indices
        occupancy_map = {}  # (x, y, z) -> candidate_index
        
        for idx, candidate in zip(indices, candidates):
            part = candidate.part
            mask = part.geometry.occupancy_masks[candidate.rotation]
            pos = candidate.position
            
            for dz in range(mask.shape[2]):
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        if mask[dx, dy, dz]:
                            voxel = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
                            occupancy_map[voxel] = idx
        
        # Check for connections
        for idx, candidate in zip(indices, candidates):
            part = candidate.part
            mask = part.geometry.occupancy_masks[candidate.rotation]
            pos = candidate.position
            
            for dz in range(mask.shape[2]):
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        if not mask[dx, dy, dz]:
                            continue
                        
                        x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                        
                        # Check 6-connected neighbors
                        for dx2, dy2, dz2 in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
                            neighbor = (x + dx2, y + dy2, z + dz2)
                            if neighbor in occupancy_map:
                                neighbor_idx = occupancy_map[neighbor]
                                if neighbor_idx != idx:
                                    adjacency[idx].add(neighbor_idx)
                                    adjacency[neighbor_idx].add(idx)
        
        return adjacency
    
    def _find_connected_components(
        self,
        adjacency: Dict[int, Set[int]],
    ) -> List[Set[int]]:
        """Find connected components using BFS.
        
        Args:
            adjacency: Adjacency graph
            
        Returns:
            List of components (each is a set of indices)
        """
        visited = set()
        components = []
        
        for start_idx in adjacency.keys():
            if start_idx in visited:
                continue
            
            # BFS from start_idx
            component = set()
            queue = deque([start_idx])
            
            while queue:
                idx = queue.popleft()
                if idx in visited:
                    continue
                
                visited.add(idx)
                component.add(idx)
                
                for neighbor in adjacency[idx]:
                    if neighbor not in visited:
                        queue.append(neighbor)
            
            components.append(component)
        
        return components
    
    def _generate_disconnected_cuts(
        self,
        components: List[Set[int]],
        selected_indices: List[int],
    ) -> Tuple[StructuralViolation, List[FeedbackCut]]:
        """Generate cuts to prevent disconnected components.
        
        Args:
            components: List of disconnected components
            selected_indices: All selected indices
            
        Returns:
            Tuple of (violation, list of cuts)
        """
        violation = StructuralViolation(
            type=StructuralViolationType.DISCONNECTED,
            severity=1.0,  # Critical
            description=f"Model has {len(components)} disconnected components",
            affected_candidates=selected_indices,
            suggested_fix="Add connecting parts between components",
        )
        
        # Generate cuts: forbid selecting all parts from multiple components
        cuts = []
        if len(components) >= 2:
            # Forbid the combination of the two largest components
            sorted_components = sorted(components, key=len, reverse=True)
            for i in range(len(sorted_components) - 1):
                forbidden = sorted_components[i] | sorted_components[i + 1]
                cut = FeedbackCut(
                    forbidden_candidates=forbidden,
                    reason=f"Components {i} and {i+1} are disconnected",
                    violation_type=StructuralViolationType.DISCONNECTED,
                )
                cuts.append(cut)
        
        return violation, cuts
    
    def _check_anchor_paths(
        self,
        candidates: List[Candidate],
        indices: List[int],
        adjacency: Dict[int, Set[int]],
        grid_shape: Tuple[int, int, int],
    ) -> Tuple[bool, List[StructuralViolation], List[FeedbackCut]]:
        """Check that all parts have paths to ground anchors.
        
        Args:
            candidates: Selected candidates
            indices: Indices of selected candidates
            adjacency: Adjacency graph
            grid_shape: Grid shape
            
        Returns:
            Tuple of (has_anchor, violations, cuts)
        """
        violations = []
        cuts = []
        
        # Find ground-level parts (z = 0)
        ground_parts = set()
        for idx, candidate in zip(indices, candidates):
            if candidate.position[2] == 0:
                ground_parts.add(idx)
        
        has_anchor = len(ground_parts) > 0
        
        if not has_anchor and self.config.require_ground_anchor:
            violation = StructuralViolation(
                type=StructuralViolationType.NO_ANCHOR_PATH,
                severity=1.0,
                description="No parts anchored to ground (z=0)",
                affected_candidates=indices,
                suggested_fix="Add parts at ground level",
            )
            violations.append(violation)
            
            # No specific cut - just report the violation
        
        # Check that all parts can reach ground
        if has_anchor:
            reachable = self._find_reachable_from_ground(
                ground_parts,
                adjacency,
            )
            
            unreachable = set(indices) - reachable
            if unreachable:
                violation = StructuralViolation(
                    type=StructuralViolationType.NO_ANCHOR_PATH,
                    severity=0.9,
                    description=f"{len(unreachable)} parts not connected to ground",
                    affected_candidates=list(unreachable),
                    suggested_fix="Add connecting parts to ground",
                )
                violations.append(violation)
                
                # Generate cut: forbid unreachable parts without ground connection
                cut = FeedbackCut(
                    forbidden_candidates=unreachable,
                    reason="Parts not connected to ground anchor",
                    violation_type=StructuralViolationType.NO_ANCHOR_PATH,
                )
                cuts.append(cut)
        
        return has_anchor, violations, cuts
    
    def _find_reachable_from_ground(
        self,
        ground_parts: Set[int],
        adjacency: Dict[int, Set[int]],
    ) -> Set[int]:
        """Find all parts reachable from ground via BFS.
        
        Args:
            ground_parts: Set of ground-level part indices
            adjacency: Adjacency graph
            
        Returns:
            Set of reachable part indices
        """
        visited = set()
        queue = deque(ground_parts)
        
        while queue:
            idx = queue.popleft()
            if idx in visited:
                continue
            
            visited.add(idx)
            
            for neighbor in adjacency.get(idx, set()):
                if neighbor not in visited:
                    queue.append(neighbor)
        
        return visited
    
    def _check_cantilevers(
        self,
        candidates: List[Candidate],
        indices: List[int],
        grid_shape: Tuple[int, int, int],
    ) -> Tuple[int, float, List[StructuralViolation], List[FeedbackCut]]:
        """Check for unsupported cantilevers.
        
        Args:
            candidates: Selected candidates
            indices: Indices of selected candidates
            grid_shape: Grid shape
            
        Returns:
            Tuple of (max_cantilever, support_ratio, violations, cuts)
        """
        violations = []
        cuts = []
        
        # Build support map: which voxels have support below
        support_grid = np.zeros(grid_shape, dtype=bool)
        
        # Ground level has support
        support_grid[:, :, 0] = True
        
        # Propagate support upward layer by layer
        for z in range(1, grid_shape[2]):
            for idx, candidate in zip(indices, candidates):
                part = candidate.part
                mask = part.geometry.occupancy_masks[candidate.rotation]
                pos = candidate.position
                
                # Check if this part is at this layer
                if pos[2] > z or pos[2] + mask.shape[2] <= z:
                    continue
                
                # Check support for each voxel
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        dz = z - pos[2]
                        if dz < 0 or dz >= mask.shape[2]:
                            continue
                        
                        if mask[dx, dy, dz]:
                            x, y = pos[0] + dx, pos[1] + dy
                            
                            # Check if voxel below has support
                            if z > 0 and support_grid[x, y, z - 1]:
                                support_grid[x, y, z] = True
        
        # Check each part for cantilevers
        max_cantilever = 0
        total_voxels = 0
        supported_voxels = 0
        
        for idx, candidate in zip(indices, candidates):
            part = candidate.part
            mask = part.geometry.occupancy_masks[candidate.rotation]
            pos = candidate.position
            
            part_voxels = 0
            part_supported = 0
            max_unsupported_span = 0
            current_span = 0
            
            for dz in range(mask.shape[2]):
                for dy in range(mask.shape[1]):
                    for dx in range(mask.shape[0]):
                        if not mask[dx, dy, dz]:
                            continue
                        
                        x, y, z = pos[0] + dx, pos[1] + dy, pos[2] + dz
                        part_voxels += 1
                        total_voxels += 1
                        
                        if z == 0 or (z > 0 and support_grid[x, y, z - 1]):
                            part_supported += 1
                            supported_voxels += 1
                            current_span = 0
                        else:
                            current_span += 1
                            max_unsupported_span = max(max_unsupported_span, current_span)
            
            max_cantilever = max(max_cantilever, max_unsupported_span)
            
            # Check if part violates cantilever limits
            if max_unsupported_span > self.config.max_cantilever_studs:
                violation = StructuralViolation(
                    type=StructuralViolationType.CANTILEVER,
                    severity=0.8,
                    description=f"Part has {max_unsupported_span}-stud cantilever (max {self.config.max_cantilever_studs})",
                    affected_candidates=[idx],
                    suggested_fix="Add support below or reduce overhang",
                )
                violations.append(violation)
                
                # Generate cut: forbid this part alone
                cut = FeedbackCut(
                    forbidden_candidates={idx},
                    reason=f"Excessive cantilever: {max_unsupported_span} studs",
                    violation_type=StructuralViolationType.CANTILEVER,
                )
                cuts.append(cut)
            
            # Check support ratio
            if part_voxels > 0:
                part_support_ratio = part_supported / part_voxels
                if part_support_ratio < self.config.min_support_ratio:
                    violation = StructuralViolation(
                        type=StructuralViolationType.INSUFFICIENT_SUPPORT,
                        severity=0.6,
                        description=f"Part has {part_support_ratio:.1%} support (min {self.config.min_support_ratio:.1%})",
                        affected_candidates=[idx],
                        suggested_fix="Add support below part",
                    )
                    violations.append(violation)
        
        support_ratio = supported_voxels / total_voxels if total_voxels > 0 else 1.0
        
        return max_cantilever, support_ratio, violations, cuts
    
    def _check_seam_staggering(
        self,
        candidates: List[Candidate],
        indices: List[int],
    ) -> Tuple[List[StructuralViolation], List[FeedbackCut]]:
        """Check for aligned seams across adjacent layers.
        
        Args:
            candidates: Selected candidates
            indices: Indices of selected candidates
            
        Returns:
            Tuple of (violations, cuts)
        """
        violations = []
        cuts = []
        
        # Group parts by layer
        layers = {}
        for idx, candidate in zip(indices, candidates):
            z = candidate.position[2]
            if z not in layers:
                layers[z] = []
            layers[z].append((idx, candidate))
        
        # Check adjacent layers for aligned seams
        sorted_layers = sorted(layers.keys())
        for i in range(len(sorted_layers) - 1):
            z1, z2 = sorted_layers[i], sorted_layers[i + 1]
            
            # Find seams (edges between parts) in each layer
            seams1 = self._find_seams(layers[z1])
            seams2 = self._find_seams(layers[z2])
            
            # Check for alignment
            aligned_seams = self._find_aligned_seams(seams1, seams2)
            
            if aligned_seams:
                # Report violation
                affected = set()
                for seam1, seam2 in aligned_seams:
                    affected.update(seam1[2])  # indices from layer 1
                    affected.update(seam2[2])  # indices from layer 2
                
                violation = StructuralViolation(
                    type=StructuralViolationType.WEAK_SEAM,
                    severity=0.4,
                    description=f"{len(aligned_seams)} aligned seams between layers {z1} and {z2}",
                    affected_candidates=list(affected),
                    suggested_fix="Offset parts to stagger seams",
                )
                violations.append(violation)
                
                # Generate cuts: forbid combinations with aligned seams
                for seam1, seam2 in aligned_seams:
                    forbidden = set(seam1[2]) | set(seam2[2])
                    cut = FeedbackCut(
                        forbidden_candidates=forbidden,
                        reason=f"Aligned seams at layers {z1}-{z2}",
                        violation_type=StructuralViolationType.WEAK_SEAM,
                    )
                    cuts.append(cut)
        
        return violations, cuts
    
    def _find_seams(
        self,
        layer_parts: List[Tuple[int, Candidate]],
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int], List[int]]]:
        """Find seams (edges between parts) in a layer.
        
        Args:
            layer_parts: List of (index, candidate) for parts in layer
            
        Returns:
            List of seams: ((x1, y1), (x2, y2), [indices])
        """
        # Simplified: just return empty for now
        # Full implementation would detect edges between parts
        return []
    
    def _find_aligned_seams(
        self,
        seams1: List,
        seams2: List,
    ) -> List[Tuple]:
        """Find seams that are vertically aligned.
        
        Args:
            seams1: Seams from layer 1
            seams2: Seams from layer 2
            
        Returns:
            List of (seam1, seam2) pairs that are aligned
        """
        # Simplified: just return empty for now
        return []


def check_structural_validity(
    candidates: List[Candidate],
    selection: np.ndarray,
    grid_shape: Tuple[int, int, int],
    config: Optional[StructuralAnalysisConfig] = None,
) -> StructuralAnalysisResult:
    """Convenience function to check structural validity.
    
    Args:
        candidates: List of all candidates
        selection: Binary array indicating selected candidates
        grid_shape: Shape of the voxel grid
        config: Optional configuration
        
    Returns:
        StructuralAnalysisResult
    """
    analyzer = StructuralAnalyzer(config)
    return analyzer.analyze(candidates, selection, grid_shape)

