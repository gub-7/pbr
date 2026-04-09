"""Rubric: 3D mesh to buildable LEGO model converter.

**Phase 1 TDD**: Extended with capability-driven architecture.
"""

__version__ = "1.0.0-phase1"

# Legacy exports (preserved for backward compatibility)
from rubric.catalog.catalog import (
    Catalog,
    GridQuantum,
    PartDef,
    load_catalog,
)

# Phase 1 TDD: New exports
from rubric.catalog.catalog import (
    PartGeometry,
    PartInterfaces,
    PartCapabilities,
    PartScoring,
)

from rubric.catalog.ingest import (
    CompiledCatalog,
    BrickLinkPart,
    compile_catalog_from_bricklink,
    ingest_bricklink_data,
)

from rubric.catalog.capabilities import compute_capabilities

from rubric.catalog.scoring import compute_scoring

from rubric.catalog.universe import (
    SolverMode,
    LegalUniverse,
    compile_legal_universe,
    get_sculpture_mode,
    get_vehicle_mode,
    get_architecture_mode,
    get_mechanical_mode,
    get_display_mode,
)

from rubric.grid.feature_grid import (
    FeatureVoxelGrid,
    compute_feature_grid,
    compute_sdf,
    compute_boundary_mask,
    compute_surface_normals,
    compute_curvature,
    compute_thickness,
    detect_symmetry,
    compute_accessibility,
    compute_voxel_weights,
)

from rubric.grid.hierarchy import (
    VoxelHierarchy,
    build_voxel_hierarchy,
    compute_hierarchy_statistics,
    print_hierarchy_statistics,
)

__all__ = [
    # Legacy
    "Catalog",
    "GridQuantum",
    "PartDef",
    "load_catalog",
    # Phase 1 TDD
    "PartGeometry",
    "PartInterfaces",
    "PartCapabilities",
    "PartScoring",
    "CompiledCatalog",
    "BrickLinkPart",
    "compile_catalog_from_bricklink",
    "ingest_bricklink_data",
    "compute_capabilities",
    "compute_scoring",
    "SolverMode",
    "LegalUniverse",
    "compile_legal_universe",
    "get_sculpture_mode",
    "get_vehicle_mode",
    "get_architecture_mode",
    "get_mechanical_mode",
    "get_display_mode",
    "FeatureVoxelGrid",
    "compute_feature_grid",
    "compute_sdf",
    "compute_boundary_mask",
    "compute_surface_normals",
    "compute_curvature",
    "compute_thickness",
    "detect_symmetry",
    "compute_accessibility",
    "compute_voxel_weights",
    "VoxelHierarchy",
    "build_voxel_hierarchy",
    "compute_hierarchy_statistics",
    "print_hierarchy_statistics",
]

