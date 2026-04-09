# RUBRIC NEXT-GENERATION ARCHITECTURE: TECHNICAL DESIGN DOCUMENT

## Capability-Driven Multi-Pass Optimization Pipeline with Broad BrickLink Category Support

**Version:** 1.0
**Date:** 2026-03-05
**Status:** Implementation Specification
**Audience:** Rubric engineering team

---

## TABLE OF CONTENTS

1. Executive Summary
2. Current State Analysis
3. Target Architecture Overview
4. BrickLink Category Classification
5. Part Capability Schema & Ingestion Pipeline
6. Feature-Rich Multiresolution Voxel Representation
7. Region Labeling (MRF-Style Segmentation)
8. Primitive Fitting & Cuboid Decomposition
9. Candidate Placement Engine & Conflict Graph
10. Master Optimization: Set Cover / Set Partitioning
11. Column Generation / Branch-and-Price
12. FFT-Based Translation Scoring
13. Structural Feedback Module
14. Local Repair Engine (CP-SAT / MILP)
15. Large Neighborhood Search (LNS)
16. Scale Search: Fixed, Range, Macro-Aware
17. New Pass Pipeline (Passes 0–8)
18. Instruction & Buildability Integration
19. Data Schemas
20. Module Map & File Layout
21. Test Plan
22. Implementation Phases
23. Appendix A: Mathematical Reference
24. Appendix B: Full Category Classification Table
25. Appendix C: Algorithm Pseudocode Reference

---

## 1. EXECUTIVE SUMMARY

Rubric currently converts 3D meshes into LEGO models using a 6-phase greedy pipeline operating over a flat binary voxel grid with a catalog of 7 standard brick/plate parts. This TDD specifies a complete architectural rework to support hundreds of BrickLink part categories through a capability-driven, multi-stage optimization system.

**The core shift is from:**
- Category-driven part lists → Capability-driven part modeling
- Greedy volumetric fill → Candidate-placement optimization (set cover/partition)
- Flat binary voxels → Multiresolution feature-rich voxel hierarchy
- Post-hoc buildability checks → Structural/buildability feedback inside the solve loop
- Fixed 7-part catalog → Phased ingestion of 50+ BrickLink categories (hundreds of parts)
- Fixed scale only → Discrete scale search with macro-part-aware candidate scales

**Key mathematical frameworks:**
- Weighted set covering / set partitioning (master placement problem)
- Column generation / branch-and-price (tractable candidate management)
- FFT-based correlation (fast macro-part translation screening)
- MRF energy minimization (region labeling)
- Benders-style decomposition (geometry ↔ structure feedback)
- CP-SAT / MILP (local exact repair)
- Large Neighborhood Search (global iterative improvement)

---

## 2. CURRENT STATE ANALYSIS

### 2.1 Existing Module Map

```
rubric/
├── catalog/
│   ├── catalog.py          # PartDef, Catalog, GridQuantum, load_catalog()
│   └── __init__.py
├── io/
│   ├── mesh_load.py        # MeshData, GridTransform, load_mesh(), center_and_scale()
│   └── texture_load.py
├── grid/
│   ├── voxelizer.py        # VoxelizerBackend(AUTO|SDF|FLOODFILL), voxelize() → UnifiedVoxelResult
│   ├── sdf_voxelizer.py    # SDF backend
│   ├── floodfill_voxelizer.py  # Floodfill backend
│   ├── grid.py             # OccupancyGrid helpers
│   └── debug.py
├── color/
│   ├── quantize.py         # Palette, perceptual LCH matching
│   ├── sample.py           # Texture/vertex color sampling
│   └── compat.py
├── pack/
│   ├── pack_1x1.py         # Placement dataclass, PackResult, pack_1x1() column-wise greedy
│   ├── pack_general.py     # PackerGrid, pack_general() largest-first with hollowing
│   ├── pack_multipass_v2.py # MultipassV2Config, PhaseResult, pack_multipass_v2() 6-phase
│   ├── placement_grid.py   # PlacementGrid (occupied/part_idx/color_id 3D grids)
│   ├── phase1_5_hollowing.py  # Shell identification + structural supports
│   ├── phase2_color.py     # Color sampling + brick-to-plate splitting
│   ├── phase3_overhang.py  # Overhang detection + support network
│   ├── phase4_slopes.py    # Surface normal matching + slope placement
│   ├── phase5_consolidation.py  # Greedy largest-first consolidation
│   └── phase6_buildability.py   # Buildability verification
├── build/
│   ├── buildability.py     # BuildPolicy, BuildabilityReport, repair_model()
│   └── __init__.py
├── analysis/
│   ├── features.py         # Boundary maps, feature extraction
│   ├── metrics.py          # Color/shape error, aggregate metrics
│   ├── resolution.py       # Auto-resolution sweep, candidate evaluation
│   └── relief.py
├── export/
│   ├── ldraw.py            # export_ldr() → .ldr file
│   └── bom.py              # BOM computation + CSV export
├── instructions/
│   ├── decompose.py        # Frontier-based step construction, tiered buildability
│   ├── ordering.py         # Stud connectivity ordering
│   ├── generate.py         # Instruction PDF generation orchestrator
│   ├── render.py           # Blender rendering
│   ├── layout.py           # PDF layout with fpdf2
│   ├── visibility.py       # Visibility analysis
│   └── blender_script.py   # Blender script template
├── render/
│   └── views.py            # View direction rendering
├── scripts/
│   └── populate_catalog_quantities.py
├── cli.py                  # argparse CLI entry point
└── __init__.py
```

### 2.2 Current Data Structures

**PartDef** (frozen dataclass in `catalog.py`):
```python
@dataclass(frozen=True)
class PartDef:
    id: str                    # e.g. "brick_1x1x1"
    type: str                  # "brick" | "plate" | "slope" | ...
    size_studs: tuple[int,int] # (width, depth) in studs
    height_plates: int         # height in plate units (brick=3, plate=1)
    rotations: list[int]       # allowed rotations [0], [0,90], [0,90,180,270]
    cost: float                # estimated cost
    ldraw_id: str              # LDraw part number
    slope_angle: float | None  # for slopes
    slope_direction: str | None # "north"|"south"|"east"|"west"
    available_colors: list[int] | None
```

**Placement** (frozen dataclass in `pack_1x1.py`):
```python
@dataclass(frozen=True)
class Placement:
    part_id: str     # references PartDef.id
    x: int           # grid x
    y: int           # grid y (depth)
    z: int           # grid z (height in plates)
    rotation: int    # degrees (0, 90, 180, 270)
    color_id: int    # BrickLink color id
```

**Catalog** (in `catalog.py`):
```python
@dataclass
class Catalog:
    parts: dict[str, PartDef]
    quantum: GridQuantum
    default_color: int
    palette: list[int] | None
```

**GridQuantum** (in `catalog.py`):
```python
@dataclass(frozen=True)
class GridQuantum:
    stud_pitch_mm: float    # 8.0
    plate_height_mm: float  # 3.2
```

**PlacementGrid** (in `placement_grid.py`):
- `occupied: np.ndarray` (bool, shape [X, Y, Z])
- `part_idx: np.ndarray` (int32, shape [X, Y, Z]) — index into placements list
- `color_id: np.ndarray` (int16, shape [X, Y, Z])
- `placements: list[Placement]`

**MultipassV2Config** (in `pack_multipass_v2.py`):
```python
@dataclass
class MultipassV2Config:
    enable_hollowing: bool = True
    shell_thickness: int = 2
    enable_color: bool = True
    enable_overhang: bool = True
    enable_slopes: bool = True
    enable_consolidation: bool = True
    enable_buildability: bool = True
    support_color_id: int = 71  # light bluish gray
    slope_angle_tolerance: float = 15.0
    max_slope_angle: float = 65.0
    min_slope_angle: float = 20.0
    consolidation_min_improvement: int = 2
    overhang_max_span: int = 4
    overhang_support_spacing: int = 4
```

### 2.3 Current Pipeline Flow

```
CLI (cli.py)
  → load_mesh()           # MeshData
  → center_and_scale()    # MeshData + GridTransform
  → voxelize()            # binary occupancy np.ndarray [X,Y,Z]
  → load_catalog()        # Catalog with 7 parts
  → pack_multipass_v2()   # 6-phase greedy pipeline
    Phase 1:   Ground truth (1×1 fill, column-wise)
    Phase 1.5: Hollowing (shell + internal supports)
    Phase 2:   Color & split (texture sampling, brick→plate splitting)
    Phase 3:   Overhang support (gap analysis, support columns/spans)
    Phase 4:   Slope placement (surface normal → slope matching)
    Phase 5:   Consolidation (greedy largest-first merge)
    Phase 6:   Buildability (verification + repair)
  → repair_model()        # buildability repair (lateral merge, bridging)
  → export_ldr()          # LDraw output
  → export_bom_csv()      # BOM output
  → generate_instructions() # PDF instructions
```

### 2.4 Current Catalog: 7 Parts Only

From `catalogs/basic_standard.json`:
| Part ID | Type | Size (studs) | Height (plates) | LDraw |
|---------|------|-------------|-----------------|-------|
| brick_1x1x1 | brick | 1×1 | 3 | 3005 |
| brick_1x4x1 | brick | 1×4 | 3 | 3010 |
| brick_2x4x1 | brick | 2×4 | 3 | 3001 |
| plate_1x1x1 | plate | 1×1 | 1 | 3024 |
| plate_2x2x1 | plate | 2×2 | 1 | 3022 |
| plate_4x4x1 | plate | 4×4 | 1 | 3031 |
| plate_4x8x1 | plate | 4×8 | 1 | 3035 |

### 2.5 Available BrickLink Data

Located in `utils/brick_data/`:
- **categories.csv**: 200+ categories (category_id, category_name, part_count)
- **colors.csv**: 254 BrickLink colors (color_id, color_name)
- **color_names.json**: Color name mappings
- **~200 category CSV files**: Each named `category_{id}_{name}.csv`

Category CSV format (e.g. `category_5_Brick.csv`):
```
part_no,part_name,part_url,image_url,available_color_ids,page_number
3003,Brick 2 x 2,/v2/catalog/catalogitem.page?P=3003,...,"[11,85,86,...]",1
3004,Brick 1 x 2,/v2/catalog/catalogitem.page?P=3004,...,"[1,2,3,...]",1
...
```

### 2.6 Limitations of Current Architecture

| Limitation | Impact |
|-----------|--------|
| Only 7 parts | Cannot represent slopes, curves, panels, brackets, arches, etc. |
| Flat binary voxels | No surface distance, curvature, thickness, or structural depth info |
| Greedy fill only | No optimization; cannot backtrack or globally improve |
| No macro-part support | Large shells/hulls/panels cannot be placed before fill |
| No capability tagging | Cannot filter by structural role, interface type, or solver mode |
| No scale search | Fixed scale; cannot find "magic sizes" where large parts fit |
| No structural feedback loop | Structure checked post-hoc, not inside optimization |
| No candidate-placement model | Cannot formulate as optimization over placement variables |
| No region labeling | All voxels treated identically regardless of structural role |

---

## 3. TARGET ARCHITECTURE OVERVIEW

### 3.1 High-Level Pipeline

```
[0] Part Universe Compilation
    ↓
[1] Mesh Load + Feature-Rich Voxelization (multiresolution)
    ↓
[2] Region Labeling (MRF segmentation)
    ↓
[3] Primitive Fitting / Cuboid Decomposition
    ↓
[4] Scale Search (if range mode)
    ↓
[5] Macro Candidate Generation + Placement (FFT-accelerated)
    ↓
[6] Structural Skeleton Planning
    ↓
[7] Master Placement Optimization (set cover/partition + column generation)
    ↓
[8] Surface Refinement + SNOT Pass
    ↓
[9] Structural/Buildability Validation + Feedback Cuts
    ↓
[10] Local Repair (CP-SAT/MILP) + LNS
    ↓
[11] Instruction Generation + Buildability Enforcement
    ↓
[12] Export (LDraw + BOM + PDF)
```

### 3.2 Core Principle: Alternating Geometry ↔ Structure Passes

The solver alternates between:
1. **Geometry master**: chooses placements for shape/cost/color quality
2. **Structure subproblem**: tests connectivity, stability, anchor paths
3. **Feedback**: returns cuts/constraints to geometry master
4. **Local repair**: fixes bad neighborhoods exactly

This is **Benders-style decomposition**: the master makes discrete design choices, the subproblem tests feasibility, and infeasibility returns constraints (cuts) back to the master.

### 3.3 Core Principle: Capability Tags, Not Categories

BrickLink categories are marketplace labels. The solver consumes **capability tags**:

```
fills_volume, surface_smoother, large_shell, structural_beam, plate_lock,
snot_anchor, side_stud, modified_geometry, rotational_joint, linear_motion,
drive_transmission, electrical_power, electrical_signal, transparent_surface,
decorative_only, figure_only, textile_only, sticker_only, legacy_system,
oversized_system, non_system_connection, fragile_or_low_clutch, passive_special
```

### 3.4 Core Principle: Technic and SNOT Are Optional

The legal part universe is:
```
P = {p : tags(p) ⊆ T_allow AND category(p) ∉ C_excluded}
```

If `allow_technic=False`, no Technic placements enter the candidate pool. If `allow_snot=False`, no side-stud/bracket placements enter. Repair stages inherit the same legal universe and **cannot introduce forbidden part types**.

---

## 4. BRICKLINK CATEGORY CLASSIFICATION

### 4.1 Hard Exclude (Never Ingest for Solver)

These categories use incompatible systems, scales, materials, or are purely decorative/collectible noise. They should **never** enter the solver universe.

| Category ID | Category Name | Reason |
|------------|--------------|--------|
| 167 | DUPLO | Different scale/system |
| 417 | DUPLO, Brick | Different scale |
| 440 | DUPLO, Brick, Decorated | Different scale + decorated |
| 487 | DUPLO, Plate | Different scale |
| 488 | DUPLO, Vehicle | Different scale |
| 506 | DUPLO, Brick, Promotional | Different scale |
| 524 | DUPLO, Toolo | Different scale |
| 538 | DUPLO, Tile, Decorated | Different scale |
| 585 | DUPLO, Figure Wear & Utensil | Different scale |
| 639 | DUPLO, Boat | Different scale |
| 640 | DUPLO, Aircraft | Different scale |
| 641 | DUPLO, Furniture | Different scale |
| 707 | DUPLO, Doll | Different scale |
| 845 | DUPLO, Cloth | Different scale |
| 846 | DUPLO, Baseplate | Different scale |
| 1037 | DUPLO, Plant | Different scale |
| 1038 | DUPLO, Food | Different scale |
| 1121 | DUPLO, Building | Different scale |
| 420 | DUPLO, Animal | Different scale |
| 441 | DUPLO, Train | Different scale |
| 537 | Quatro | Different scale |
| 294 | Primo | Different scale |
| 429 | Jumbo Bricks | Different scale |
| 439 | Soft Bricks | Non-rigid |
| 273 | BIONICLE | Non-system connection |
| 235 | BIONICLE, Kanohi Mask | Non-system |
| 749 | Hero Factory | Non-system connection |
| 444 | Galidor | Non-system |
| 152 | Znap | Non-system connection |
| 48 | Belville | Different scale |
| 412 | Belville, Figure Accessory | Different scale |
| 102 | Scala | Different scale |
| 413 | Scala, Figure Accessory | Different scale |
| 153 | Fabuland | Different scale |
| 490 | Clikits | Non-system |
| 575 | Clikits, Icon | Non-system |
| 1059 | Clikits, Icon Accent | Non-system |
| 85 | Homemaker | Legacy incompatible |
| 727 | Modulex | Different scale |
| 729 | Modulex, Brick | Different scale |
| 728 | Modulex, Tile, Decorated | Different scale |
| 730 | Modulex, Window | Different scale |
| 394 | Minitalia | Different scale |
| 1253 | Brick, Braille | Specialized |
| 160 | Sticker Sheet | Not a brick |
| 582 | Stickered Assembly | Not a brick |
| 246 | Paper | Not a brick |
| 1078 | Felt | Not a brick |
| 234 | Foam | Not a brick |
| 1060 | Cardboard Sleeve | Not a brick |
| 161 | Plastic | Packaging |
| 1215 | Human Jewelry | Not a brick |
| 150 | Minifigure, Torso | Figure only |
| 1097 | Minifigure, Torso Assembly, Decor. | Figure only |
| 238 | Minifigure, Head | Figure only |
| 606 | Minifigure, Head, Modified | Figure only |
| 847 | Minifigure, Hair | Figure only |
| 16 | Minifigure, Headgear | Figure only |
| 636 | Minifigure, Headgear Accessory | Figure only |
| 20 | Minifigure, Body Part | Figure only |
| 142 | Minifigure, Body Wear | Figure only |
| 484 | Minifigure, Legs | Figure only |
| 1098 | Minifigure, Legs, Decorated | Figure only |
| 1116 | Minifigure, Legs, Modified | Figure only |
| 1118 | Minifigure, Legs, Modified, Decorated | Figure only |
| 485 | Minifigure, Torso Assembly | Figure only |
| 418 | Minifigure, Shield | Figure only |
| 19 | Minifigure, Weapon | Figure only |
| 18 | Minifigure, Utensil | Figure only |
| 943 | Minifigure, Utensil, Decorated | Figure only |
| 917 | Mini Doll, Torso | Figure only |
| 916 | Mini Doll, Legs | Figure only |
| 914 | Mini Doll, Head | Figure only |
| 1283 | Mini Doll, Head, Modified | Figure only |
| 913 | Mini Doll, Hair | Figure only |
| 912 | Mini Doll, Body Wear | Figure only |
| 911 | Mini Doll, Body Part | Figure only |
| 915 | Mini Doll, Headgear | Figure only |
| 1252 | Mini Doll, Utensil | Figure only |
| 1082 | Micro Doll, Body Part | Figure only |
| 242 | Technic, Figure Accessory | Figure only |
| 424 | HO 1:87 Vehicles | Legacy incompatible |
| 437 | Explore | Non-standard |
| 771 | Friends | Mostly figure accessories |
| 423 | Classic | Mostly packaging/sets |
| 600 | Town Plan | Legacy |
| 999 | Slide | Non-standard |
| 514 | Throwing Disk | Non-standard |
| 473 | Sports | Non-standard |
| 961 | Special Assembly | Set-specific |
| 143 | (Other) | Uncategorized noise |

**All decorated variants** of otherwise-included categories should also be excluded from the solver (they are visual variants with identical geometry to the base part):

| Category ID | Category Name |
|------------|--------------|
| 118 | Brick, Decorated |
| 535 | Brick, Modified, Decorated |
| 736 | Brick, Round, Decorated |
| 534 | Brick, Promotional |
| 885 | Plate, Decorated |
| 890 | Plate, Modified, Decorated |
| 1090 | Plate, Round, Decorated |
| 33 | Slope, Decorated |
| 775 | Slope, Curved, Decorated |
| 776 | Slope, Inverted, Decorated |
| 39 | Tile, Decorated |
| 778 | Tile, Modified, Decorated |
| 812 | Tile, Round, Decorated |
| 1039 | Tile, Promotional |
| 461 | Panel, Decorated |
| 578 | Wedge, Decorated |
| 1093 | Wedge, Plate, Decorated |
| 966 | Arch, Decorated |
| 83 | Hinge, Decorated |
| 738 | Flag, Decorated |
| 741 | Tail, Decorated |
| 740 | Technic, Panel, Decorated |
| 777 | Technic, Liftarm, Decorated |
| 779 | Dish, Decorated |
| 926 | Cylinder, Decorated |
| 974 | Cone, Decorated |
| 780 | Vehicle, Mudguard, Decorated |
| 579 | Windscreen, Decorated |
| 84 | Window, Decorated |
| 132 | Window, Glass & Shutter, Decorated |
| 642 | Door, Decorated |
| 643 | Container, Decorated |
| 1012 | Aircraft, Decorated |
| 1048 | Road Sign, Decorated |
| 1128 | Animal, Body Part, Decorated |

### 4.2 Phase 1: Core Include (Immediate — Highest Value)

These are standard LEGO System parts with reliable stud/anti-stud connections. They should be the first expansion beyond the current 7-part catalog.

| Category ID | Category Name | Solver Role | Priority |
|------------|--------------|-------------|----------|
| 5 | Brick | fills_volume, structural_beam | P0 |
| 7 | Brick, Modified | fills_volume, snot_anchor, modified_geometry | P0 |
| 8 | Brick, Round | fills_volume, surface_smoother | P0 |
| 26 | Plate | fills_volume, plate_lock | P0 |
| 27 | Plate, Modified | fills_volume, snot_anchor, modified_geometry | P0 |
| 28 | Plate, Round | fills_volume, surface_smoother | P0 |
| 37 | Tile | surface_smoother | P0 |
| 38 | Tile, Modified | surface_smoother, modified_geometry | P0 |
| 117 | Tile, Round | surface_smoother | P0 |
| 31 | Slope | surface_smoother | P0 |
| 438 | Slope, Curved | surface_smoother | P0 |
| 32 | Slope, Inverted | surface_smoother, structural_beam | P0 |
| 42 | Wedge | surface_smoother | P0 |
| 583 | Wedge, Plate | surface_smoother | P0 |
| 6 | Arch | surface_smoother, structural_beam | P0 |
| 91 | Panel | large_shell, surface_smoother | P0 |
| 4 | Bracket | snot_anchor | P0 |
| 22 | Hinge | rotational_joint | P0 |
| 105 | Support | structural_beam | P0 |
| 40 | Turntable | rotational_joint | P0 |
| 21 | Cone | surface_smoother | P0 |
| 11 | Cylinder | surface_smoother, fills_volume | P0 |
| 116 | Dish | surface_smoother | P0 |
| 46 | Bar | snot_anchor, structural_beam | P1 |
| 1 | Antenna | decorative_only | P1 |
| 135 | Technic, Brick | structural_beam, fills_volume | P1 |
| 133 | Technic, Connector | structural_beam | P1 |
| 139 | Technic, Pin | structural_beam | P1 |
| 134 | Technic, Axle | structural_beam | P1 |
| 137 | Technic, Liftarm | structural_beam | P1 |

### 4.3 Phase 2: Shell & Specialized Geometry (Behind Dedicated Passes)

| Category ID | Category Name | Solver Role | Gate |
|------------|--------------|-------------|------|
| 479 | Cockpit | large_shell | macro_pass + style check |
| 115 | Windscreen | large_shell, transparent_surface | macro_pass + style check |
| 114 | Wing | large_shell | macro_pass + style check |
| 131 | Vehicle, Base | large_shell, structural_beam | macro_pass |
| 3 | Boat | large_shell | macro_pass + style check |
| 93 | Aircraft | large_shell | macro_pass + style check |
| 77 | Vehicle, Mudguard | surface_smoother | vehicle_mode |
| 113 | Window | transparent_surface | architecture_mode |
| 81 | Window, Glass & Shutter | transparent_surface | architecture_mode |
| 540 | Door, Frame | fills_volume | architecture_mode |
| 12 | Door | fills_volume | architecture_mode |
| 99 | Rock | large_shell | organic_mode + style check |
| 243 | Baseplate, Raised | large_shell | terrain_mode |
| 2 | Baseplate | structural_beam | display_mode |
| 379 | Roof | large_shell | architecture_mode |
| 106 | Tail | surface_smoother | macro_pass + style check |
| 43 | Wheel | passive_special | vehicle_mode |
| 111 | Wheel, Tire & Tread | passive_special | vehicle_mode |
| 532 | Wheel & Tire Assembly | passive_special | vehicle_mode |
| 1027 | Wheel, Accessory | passive_special | vehicle_mode |

### 4.4 Phase 3: Mechanics (Behind Explicit Mode Gate)

**Only if `allow_mechanics=True`:**

| Category ID | Category Name | Solver Role |
|------------|--------------|-------------|
| 36 | Technic | structural_beam |
| 136 | Technic, Gear | drive_transmission |
| 138 | Technic, Link | linear_motion |
| 141 | Technic, Steering | linear_motion |
| 542 | Technic, Shock Absorber | linear_motion |
| 140 | Technic, Plate | structural_beam |
| 154 | Technic, Panel | large_shell |
| 638 | Technic, Disk | passive_special |
| 483 | Technic, Flex Cable | passive_special |
| 159 | Pneumatic | linear_motion |
| 530 | Hose, Pneumatic 4mm D. | linear_motion |
| 504 | Motor, Non-Electric | drive_transmission |
| 993 | Spring | linear_motion |
| 229 | Rubber Band & Belt | drive_transmission |
| 88 | String Reel / Winch | drive_transmission |
| 991 | Chain | drive_transmission |
| 30 | Propeller | passive_special |
| 225 | Riding Cycle | passive_special |
| 992 | Projectile Launcher | passive_special |
| 74 | Crane | passive_special |
| 73 | Conveyor | passive_special |

### 4.5 Phase 4: Electronics (Behind Explicit Mode Gate)

**Only if `allow_electronics=True`** (currently out of scope):

| Category ID | Category Name |
|------------|--------------|
| 119 | Electric |
| 411 | Electric, Battery Box |
| 121 | Electric, Motor |
| 123 | Electric, Light & Sound |
| 463 | Electric, Programmable |
| 735 | Electric, Wire & Connector |
| 122 | Electric, Train |
| 646 | Electronics |

### 4.6 Phase 5: Organic/Specialized Salvage (Behind Explicit Mode Gate)

**Only if `allow_organic_salvage=True`:**

| Category ID | Category Name | Solver Role |
|------------|--------------|-------------|
| 569 | Large Figure Part | large_shell |
| 147 | Animal, Land | large_shell |
| 146 | Animal, Air | large_shell |
| 145 | Animal, Water | large_shell |
| 148 | Animal, Body Part | large_shell |
| 184 | Animal, Dinosaur | large_shell |
| 86 | Animal, Accessory | decorative_only |
| 25 | Plant | decorative_only |
| 95 | Plant, Tree | decorative_only |
| 162 | Cloth | textile_only |
| 231 | String & Net | textile_only |
| 175 | Food & Drink | decorative_only |
| 10 | Container | fills_volume |

### 4.7 Remaining Categories: Selective/Niche

| Category ID | Category Name | Decision |
|------------|--------------|----------|
| 76 | Flag | Decorative only, exclude from solver |
| 98 | Road Sign | Decorative only, exclude |
| 130 | Baseplate, Road | Specialized, terrain_mode only |
| 45 | Arm | Legacy, exclude |
| 978 | Ball | Niche, include if joint needed |
| 989 | Ring | Niche, exclude |
| 994 | Energy Effect | Decorative, exclude |
| 990 | Human Tool | Niche, exclude |
| 79 | Garage | Legacy, exclude |
| 103 | Stairs | Architecture mode only |
| 90 | Ladder | Niche, exclude |
| 112 | Hook | Niche, include with Bar |
| 13 | Fence | Architecture mode only |
| 14 | Magnet | Niche, exclude |
| 107 | Tap | Niche, exclude |
| 87 | Hose | Niche, mechanics mode |
| 522 | Hose, Ribbed 7mm D. | Niche, mechanics mode |
| 527 | Hose, Soft Axle | Niche, mechanics mode |
| 528 | Hose, Rigid 3mm D. | Niche, mechanics mode |
| 529 | Hose, Soft 3mm D. | Niche, mechanics mode |
| 124 | Train | Specialized, train_mode only |
| 128 | Train, Track | Specialized, train_mode only |
| 237 | Monorail | Specialized, exclude |
| 450 | Track System | Specialized, exclude |
| 72 | Vehicle | Specialized, vehicle_mode only |

---

## 5. PART CAPABILITY SCHEMA & INGESTION PIPELINE

### 5.1 New `PartDef` Schema

Replace the current 10-field `PartDef` with a comprehensive capability-tagged schema:

```python
@dataclass(frozen=True)
class PartGeometry:
    """Voxelized geometry of a part at solver resolution."""
    size_studs: tuple[int, int]        # (width, depth) footprint
    height_plates: int                  # height in plate units
    occupancy_masks: dict[int, np.ndarray]  # rotation_deg → bool[W,D,H] voxel mask
    bounding_box: tuple[int, int, int]  # (W, D, H) in grid units
    convex_hull_volume: int             # convex hull voxel count
    shell_vs_solid_ratio: float         # 0.0 = solid, 1.0 = pure shell

@dataclass(frozen=True)
class PartInterfaces:
    """Connection interfaces for a part."""
    stud_positions: list[tuple[int, int, int]]      # (x, y, z) of each stud top
    anti_stud_positions: list[tuple[int, int, int]]  # (x, y, z) of each anti-stud
    technic_holes: list[tuple[int, int, int, str]]   # (x, y, z, axis) Technic holes
    bar_sockets: list[tuple[int, int, int]]          # bar/clip attachment points
    hinge_points: list[tuple[int, int, int, str]]    # hinge attachment (x,y,z,type)
    side_stud_positions: list[tuple[int, int, int, tuple[int,int,int]]]  # (x,y,z,normal)
    stud_directions: list[tuple[int, int, int]]      # normal vectors of stud faces

@dataclass(frozen=True)
class PartCapabilities:
    """Solver-facing capability tags."""
    fills_volume: float          # 0.0–1.0 how well it fills volume
    surface_smoother: float      # 0.0–1.0 surface quality contribution
    large_shell: bool            # can serve as macro shell piece
    structural_beam: float       # 0.0–1.0 structural contribution
    plate_lock: float            # 0.0–1.0 layer-locking ability
    snot_anchor: bool            # enables side-building
    side_stud: bool              # has side studs
    modified_geometry: bool      # non-standard brick/plate shape
    rotational_joint: bool       # hinge/turntable
    linear_motion: bool          # mechanical linear DOF
    drive_transmission: bool     # gear/axle/chain
    electrical_power: bool       # power source/conductor
    electrical_signal: bool      # signal/programmable
    transparent_surface: bool    # transparent/translucent
    decorative_only: bool        # no structural value
    passive_special: bool        # special geometry, no active function
    fragile_or_low_clutch: bool  # weak connection
    non_system_connection: bool  # non-standard LEGO connection

@dataclass(frozen=True)
class PartScoring:
    """Pre-computed scoring metadata."""
    structural_score: float      # 0.0–1.0
    surface_score: float         # 0.0–1.0
    snot_score: float            # 0.0–1.0
    mechanical_score: float      # 0.0–1.0
    decorative_score: float      # 0.0–1.0
    rarity_penalty: float        # 0.0–1.0 (higher = rarer)
    avg_cost_usd: float          # average market cost
    color_availability: int      # number of available colors
    instruction_complexity: float # 0.0–1.0
    clutch_confidence: float     # 0.0–1.0
    style_penalty: float         # 0.0–1.0 (higher = more "kitbash")

@dataclass(frozen=True)
class PartDef:
    """Complete part definition for the solver."""
    # Identity
    id: str                      # internal id (e.g. "brick_2x4x1")
    bricklink_id: str            # BrickLink part number (e.g. "3001")
    ldraw_id: str                # LDraw part number
    name: str                    # human-readable name
    category_id: int             # BrickLink category id
    category_name: str           # BrickLink category name

    # System
    system_family: str           # "standard" | "technic" | "duplo" | "excluded"

    # Geometry
    geometry: PartGeometry

    # Interfaces
    interfaces: PartInterfaces

    # Capabilities
    capabilities: PartCapabilities

    # Scoring
    scoring: PartScoring

    # Colors
    available_colors: frozenset[int]

    # Rotations
    rotations: tuple[int, ...]   # allowed rotation angles

    # Mode gating
    allowed_modes: frozenset[str]  # {"sculpture","vehicle","architecture",...}

    # Legacy compatibility
    type: str                    # "brick"|"plate"|"slope"|... for backward compat
    size_studs: tuple[int, int]  # backward compat
    height_plates: int           # backward compat
    slope_angle: float | None    # backward compat
    slope_direction: str | None  # backward compat
    cost: float                  # backward compat
```

### 5.2 Ingestion Pipeline

New module: `rubric/catalog/ingest.py`

```
Input: utils/brick_data/category_{id}_{name}.csv files
       utils/brick_data/colors.csv
       utils/brick_data/color_names.json
       LDraw parts library (for geometry)

Pipeline:
  1. Read categories.csv → filter by classification table (§4)
  2. For each allowed category:
     a. Read category CSV → list of (part_no, part_name, available_colors)
     b. Look up LDraw geometry for each part_no
     c. Voxelize part geometry at solver resolution
     d. Extract interfaces (studs, anti-studs, Technic holes, bar/clip, hinge)
     e. Compute capabilities from category + geometry + interfaces
     f. Compute scoring from capabilities + market data + color availability
     g. Assign mode gating from category classification
  3. Build PartDef for each part
  4. Write compiled catalog to binary cache (e.g. .npz or .parquet)

Output: CompiledCatalog with all PartDef objects + spatial indices
```

### 5.3 LDraw Geometry Extraction

For each BrickLink part number, the ingestion pipeline needs the 3D geometry. The approach:

1. **Map BrickLink → LDraw part numbers** using existing BrickLink↔LDraw mapping tables
2. **Parse LDraw .dat files** to extract:
   - Vertex positions → compute bounding box, stud positions, anti-stud positions
   - Subpart references → identify Technic holes, clip/bar sockets, hinge points
3. **Voxelize at solver resolution** (typically 1 stud = 1 voxel XY, 1 plate = 1 voxel Z):
   - For each allowed rotation, store the binary occupancy mask
4. **Extract interface positions** from LDraw primitives:
   - `stud.dat` → stud position
   - `stud2.dat`, `stud4.dat` → anti-stud position
   - `peghole.dat`, `axlehole.dat` → Technic hole
   - Known subpart patterns → bar/clip/hinge

### 5.4 Capability Computation Rules

```python
def compute_capabilities(category_id: int, category_name: str,
                         geometry: PartGeometry, interfaces: PartInterfaces) -> PartCapabilities:
    """Derive capability tags from category + geometry + interfaces."""

    # fills_volume: ratio of occupied voxels to bounding box
    vol = geometry.occupancy_masks[0].sum()
    bbox_vol = np.prod(geometry.bounding_box)
    fills_volume = vol / bbox_vol if bbox_vol > 0 else 0.0

    # surface_smoother: slopes, curves, tiles, dishes, cones have high values
    surface_categories = {31, 438, 32, 37, 38, 117, 42, 583, 6, 21, 116}
    surface_smoother = 0.8 if category_id in surface_categories else 0.0

    # large_shell: panels, cockpits, windscreens, hulls, vehicle bases
    shell_categories = {91, 479, 115, 114, 131, 3, 93, 99, 379, 569}
    large_shell = category_id in shell_categories and max(geometry.bounding_box) >= 4

    # structural_beam: bricks, supports, technic, arches
    struct_categories = {5, 7, 8, 105, 135, 133, 134, 137, 6, 32}
    structural_beam = 0.7 if category_id in struct_categories else 0.0

    # plate_lock: plates that bridge seams
    plate_lock = 0.8 if category_id in {26, 27, 28} else 0.0

    # snot_anchor: brackets, modified bricks/plates with side studs
    snot_anchor = (category_id == 4 or  # Bracket
                   len(interfaces.side_stud_positions) > 0)

    # side_stud: has studs facing non-vertical directions
    side_stud = len(interfaces.side_stud_positions) > 0

    # modified_geometry: Modified categories
    modified_geometry = category_id in {7, 27, 38}

    # ... (remaining tags derived similarly)

    return PartCapabilities(
        fills_volume=fills_volume,
        surface_smoother=surface_smoother,
        large_shell=large_shell,
        structural_beam=structural_beam,
        plate_lock=plate_lock,
        snot_anchor=snot_anchor,
        side_stud=side_stud,
        modified_geometry=modified_geometry,
        # ...
    )
```

### 5.5 Legal Universe Compiler

New module: `rubric/catalog/universe.py`

```python
@dataclass
class SolverMode:
    """User-controlled mode flags."""
    style: str = "sculpture"  # "sculpture"|"vehicle"|"architecture"|"mechanical"|"display"
    allow_technic: bool = False
    allow_snot: bool = True
    allow_side_studs: bool = True
    allow_modified_parts: bool = True
    allow_mechanics: bool = False
    allow_electronics: bool = False
    allow_organic_salvage: bool = False
    allow_macro_shells: bool = True
    excluded_categories: frozenset[int] = frozenset()
    excluded_tags: frozenset[str] = frozenset()
    required_tags: frozenset[str] = frozenset()
    max_part_cost_usd: float | None = None
    max_rarity_penalty: float | None = None
    structural_mode: str = "standard_enhanced"  # "brick_only"|"standard_enhanced"|"full"

def compile_legal_universe(
    compiled_catalog: CompiledCatalog,
    mode: SolverMode,
) -> LegalUniverse:
    """
    Filter compiled catalog to produce the legal part universe for this solve.

    P = {p : tags(p) ⊆ T_allow AND category(p) ∉ C_excluded
           AND mode_compatible(p, mode) AND cost_ok(p) AND rarity_ok(p)}
    """
    legal_parts = []
    for part in compiled_catalog.parts:
        # Check category exclusion
        if part.category_id in mode.excluded_categories:
            continue
        # Check tag exclusions
        if not mode.allow_technic and part.system_family == "technic":
            continue
        if not mode.allow_snot and part.capabilities.snot_anchor:
            continue
        if not mode.allow_side_studs and part.capabilities.side_stud:
            continue
        if not mode.allow_modified_parts and part.capabilities.modified_geometry:
            continue
        if not mode.allow_mechanics and part.capabilities.linear_motion:
            continue
        if not mode.allow_electronics and part.capabilities.electrical_power:
            continue
        # Check mode compatibility
        if mode.style not in part.allowed_modes:
            continue
        # Check cost/rarity
        if mode.max_part_cost_usd and part.scoring.avg_cost_usd > mode.max_part_cost_usd:
            continue
        if mode.max_rarity_penalty and part.scoring.rarity_penalty > mode.max_rarity_penalty:
            continue
        # Check required tags
        # ...
        legal_parts.append(part)

    return LegalUniverse(parts=legal_parts, mode=mode)
```

---

## 6. FEATURE-RICH MULTIRESOLUTION VOXEL REPRESENTATION

### 6.1 Current State

Rubric currently produces a single binary occupancy grid `np.ndarray[bool]` of shape `[X, Y, Z]` from `voxelize()`. No surface distance, curvature, thickness, or structural depth information is stored.

### 6.2 New Representation: `FeatureVoxelGrid`

New module: `rubric/grid/feature_grid.py`

```python
@dataclass
class FeatureVoxelGrid:
    """Feature-rich voxel representation at a single resolution level."""
    # Core occupancy
    occupancy: np.ndarray          # bool [X, Y, Z]

    # Signed distance field (negative inside, positive outside)
    sdf: np.ndarray                # float32 [X, Y, Z]

    # Boundary / visible surface
    boundary_mask: np.ndarray      # bool [X, Y, Z] — True for surface voxels

    # Surface normals (estimated from SDF gradient)
    surface_normals: np.ndarray    # float32 [X, Y, Z, 3] — unit normal at boundary

    # Curvature / cornerness proxy
    curvature: np.ndarray          # float32 [X, Y, Z] — mean curvature magnitude

    # Thickness / structural depth from exterior
    thickness: np.ndarray          # int32 [X, Y, Z] — min distance to exterior

    # Connected component labels
    component_labels: np.ndarray   # int32 [X, Y, Z]
    n_components: int

    # Symmetry confidence per voxel
    symmetry_score: np.ndarray     # float32 [X, Y, Z]

    # Build accessibility (can a hand reach this voxel from above/sides?)
    accessibility: np.ndarray      # float32 [X, Y, Z] — 0=trapped, 1=fully accessible

    # Voxel importance weight (for objective function)
    weight: np.ndarray             # float32 [X, Y, Z]

    # Grid metadata
    shape: tuple[int, int, int]
    stud_pitch_mm: float
    plate_height_mm: float
    level: int                     # resolution level (0=finest)
```

### 6.3 Multiresolution Hierarchy

```python
@dataclass
class VoxelHierarchy:
    """Coarse-to-fine voxel hierarchy."""
    levels: list[FeatureVoxelGrid]  # level 0 = finest, level L = coarsest
    n_levels: int

    @property
    def finest(self) -> FeatureVoxelGrid:
        return self.levels[0]

    @property
    def coarsest(self) -> FeatureVoxelGrid:
        return self.levels[-1]
```

### 6.4 Computing Each Field

#### 6.4.1 Signed Distance Field (SDF)

The SDF at each voxel `v` gives the signed distance to the nearest surface:
- **Negative** inside the object
- **Positive** outside
- **Zero** at the boundary

**Algorithm**: Use `scipy.ndimage.distance_transform_edt` on both the occupancy and its complement, then combine:

```python
def compute_sdf(occupancy: np.ndarray) -> np.ndarray:
    """Compute signed distance field from binary occupancy."""
    # Distance from each occupied voxel to nearest unoccupied
    dist_inside = scipy.ndimage.distance_transform_edt(occupancy)
    # Distance from each unoccupied voxel to nearest occupied
    dist_outside = scipy.ndimage.distance_transform_edt(~occupancy)
    # SDF: negative inside, positive outside
    sdf = dist_outside - dist_inside
    return sdf.astype(np.float32)
```

**Mathematics**: For a voxel set V ⊂ Z³, the SDF is:

```
d(v) = min_{u ∈ ∂V} ||v - u||₂  if v ∉ V
     = -min_{u ∈ ∂V} ||v - u||₂  if v ∈ V
```

where ∂V is the boundary (occupied voxels adjacent to unoccupied voxels).

#### 6.4.2 Boundary Mask

A voxel is a boundary voxel if it is occupied and has at least one 6-connected unoccupied neighbor:

```python
def compute_boundary_mask(occupancy: np.ndarray) -> np.ndarray:
    """Identify surface/boundary voxels."""
    # Erode by 1 voxel
    eroded = scipy.ndimage.binary_erosion(occupancy, structure=np.ones((3,3,3)))
    # Boundary = occupied AND NOT eroded
    return occupancy & ~eroded
```

#### 6.4.3 Surface Normals from SDF Gradient

At boundary voxels, the SDF gradient approximates the outward surface normal:

```python
def compute_surface_normals(sdf: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """Estimate surface normals from SDF gradient at boundary voxels."""
    # Compute gradient using central differences
    gx = np.gradient(sdf, axis=0)
    gy = np.gradient(sdf, axis=1)
    gz = np.gradient(sdf, axis=2)

    normals = np.stack([gx, gy, gz], axis=-1)  # [X, Y, Z, 3]

    # Normalize at boundary voxels
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normals = normals / norms

    # Zero out non-boundary voxels
    normals[~boundary_mask] = 0.0
    return normals.astype(np.float32)
```

**Mathematics**: The gradient of the SDF at a point x is the unit outward normal to the level set:

```
n(x) = ∇d(x) / ||∇d(x)||
```

For discrete voxels, use central differences:

```
∂d/∂x ≈ (d(x+1,y,z) - d(x-1,y,z)) / 2
```

#### 6.4.4 Curvature Proxy

Mean curvature can be approximated from the SDF Laplacian:

```python
def compute_curvature(sdf: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """Approximate mean curvature from SDF Laplacian at boundary."""
    # Laplacian = sum of second derivatives
    laplacian = scipy.ndimage.laplace(sdf)

    # Curvature magnitude (meaningful only at boundary)
    curvature = np.abs(laplacian)
    curvature[~boundary_mask] = 0.0
    return curvature.astype(np.float32)
```

**Mathematics**: For a surface implicitly defined by d(x) = 0, the mean curvature H is:

```
H = ∇ · (∇d / ||∇d||)
```

For the discrete approximation, the Laplacian ∇²d at the zero level set approximates 2H (when ||∇d|| ≈ 1 near the surface).

#### 6.4.5 Thickness / Structural Depth

The thickness at each occupied voxel is the distance to the nearest non-occupied voxel:

```python
def compute_thickness(occupancy: np.ndarray) -> np.ndarray:
    """Distance from each occupied voxel to nearest exterior."""
    dist = scipy.ndimage.distance_transform_edt(occupancy)
    return dist.astype(np.int32)
```

This identifies:
- **Thin regions** (thickness 1–2): appendages, fins, delicate features
- **Medium regions** (thickness 3–5): standard walls, shells
- **Thick regions** (thickness 6+): core mass, structural bulk

#### 6.4.6 Symmetry Detection

Detect bilateral symmetry planes from PCA of occupied voxels:

```python
def detect_symmetry(occupancy: np.ndarray) -> tuple[np.ndarray, float]:
    """Detect dominant bilateral symmetry plane.

    Returns:
        plane_normal: unit normal of best symmetry plane
        confidence: 0.0–1.0 symmetry confidence
    """
    # Get occupied voxel coordinates
    coords = np.argwhere(occupancy).astype(np.float64)  # [N, 3]
    centroid = coords.mean(axis=0)
    centered = coords - centroid

    # PCA: eigenvectors of covariance matrix
    cov = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Test each principal axis as a potential symmetry plane
    best_confidence = 0.0
    best_normal = eigenvectors[:, 0]

    for i in range(3):
        normal = eigenvectors[:, i]
        # Reflect all voxels across the plane through centroid
        reflected = centered - 2 * np.outer(centered @ normal, normal)
        reflected_coords = np.round(reflected + centroid).astype(int)

        # Count how many reflected voxels are also occupied
        n_matched = 0
        for rc in reflected_coords:
            if (0 <= rc[0] < occupancy.shape[0] and
                0 <= rc[1] < occupancy.shape[1] and
                0 <= rc[2] < occupancy.shape[2] and
                occupancy[rc[0], rc[1], rc[2]]):
                n_matched += 1

        confidence = n_matched / len(coords)
        if confidence > best_confidence:
            best_confidence = confidence
            best_normal = normal

    return best_normal, best_confidence
```

**Mathematics**: Given occupied voxel coordinates {v₁, ..., vₙ}, compute the centroid μ = (1/n)Σvᵢ and covariance matrix C = (1/n)Σ(vᵢ-μ)(vᵢ-μ)ᵀ. The eigenvectors of C are the principal axes. For each candidate symmetry plane with normal n through μ, reflect all points: v' = v - 2(v·n)n. The symmetry confidence is the fraction of reflected points that land on occupied voxels.

#### 6.4.7 Accessibility

Accessibility measures how easily a builder's hand can reach a voxel from outside:

```python
def compute_accessibility(occupancy: np.ndarray) -> np.ndarray:
    """Compute build accessibility score for each voxel.

    A voxel is accessible if there exists a clear path from outside
    the model to that voxel's neighborhood, primarily from above (z+)
    or from the sides.
    """
    X, Y, Z = occupancy.shape
    accessibility = np.zeros_like(occupancy, dtype=np.float32)

    for x in range(X):
        for y in range(Y):
            if not occupancy[x, y, :].any():
                continue
            # For each occupied column, check accessibility from above
            for z in range(Z - 1, -1, -1):
                if not occupancy[x, y, z]:
                    continue
                # Count clear directions (above, 4 sides)
                clear_dirs = 0
                # Above
                if z == Z - 1 or not occupancy[x, y, z + 1]:
                    clear_dirs += 2  # above is most important
                # Sides
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < X and 0 <= ny < Y) or not occupancy[nx, ny, z]:
                        clear_dirs += 1
                accessibility[x, y, z] = clear_dirs / 6.0

    return accessibility
```

#### 6.4.8 Voxel Importance Weight

Combine all features into a single importance weight per voxel:

```python
def compute_voxel_weights(grid: FeatureVoxelGrid,
                          lambda_boundary: float = 3.0,
                          lambda_curvature: float = 2.0,
                          lambda_saliency: float = 1.5) -> np.ndarray:
    """
    Compute per-voxel importance weight for the objective function.

    w(v) = 1 + λ_b · 1[v ∈ ∂V] + λ_κ · κ(v) + λ_s · σ(v)

    where:
      ∂V = boundary voxels
      κ(v) = curvature magnitude (normalized)
      σ(v) = symmetry score
    """
    w = np.ones_like(grid.occupancy, dtype=np.float32)
    w += lambda_boundary * grid.boundary_mask.astype(np.float32)

    # Normalize curvature to [0, 1]
    kmax = grid.curvature.max()
    if kmax > 0:
        w += lambda_curvature * (grid.curvature / kmax)

    w += lambda_saliency * grid.symmetry_score

    return w
```

**Mathematics**: The importance weight for each voxel v is:

```
w(v) = 1 + λ_b · 𝟙[v ∈ ∂V] + λ_κ · κ̃(v) + λ_s · σ(v)
```

where:
- `𝟙[v ∈ ∂V]` = 1 if v is a boundary voxel, 0 otherwise
- `κ̃(v) = κ(v) / max_v κ(v)` = normalized curvature
- `σ(v)` = symmetry score at v
- `λ_b, λ_κ, λ_s` = tunable hyperparameters

This ensures that missing a sharp visible ridge, nose tip, or silhouette edge hurts much more than missing a deep interior voxel.

### 6.5 Multiresolution Construction

```python
def build_voxel_hierarchy(
    finest_grid: FeatureVoxelGrid,
    n_levels: int = 3,
) -> VoxelHierarchy:
    """Build coarse-to-fine hierarchy by 2× downsampling."""
    levels = [finest_grid]

    for level in range(1, n_levels):
        prev = levels[-1]
        # Downsample occupancy by 2× using majority vote
        coarse_occ = scipy.ndimage.uniform_filter(
            prev.occupancy.astype(float), size=2
        )[::2, ::2, ::2] > 0.5

        # Recompute all features at coarse level
        coarse_grid = compute_feature_grid(coarse_occ, prev.stud_pitch_mm * 2,
                                            prev.plate_height_mm * 2, level)
        levels.append(coarse_grid)

    return VoxelHierarchy(levels=levels, n_levels=n_levels)
```

**Why multiresolution matters**: Coarse levels reduce variable count for macro-part decisions and scale search. Fine levels handle silhouette repair and local detail. The LEGO optimization literature uses aggregation to keep structural models tractable, and voxel-based packing work uses discretization hierarchies to manage scale.

---

## 7. REGION LABELING (MRF-STYLE SEGMENTATION)

### 7.1 Purpose

Before candidate generation, partition the voxel object into semantic regions so different regions allow different part families. This prevents, for example, placing structural Technic beams on visible surfaces or using decorative tiles deep inside the core.

### 7.2 Label Set

```python
class RegionLabel(IntEnum):
    CORE = 0          # Deep interior, structural fill
    SHELL = 1         # Outer 1-3 voxels, visible surface
    APPENDAGE = 2     # Thin branches (thickness ≤ 2)
    CAVITY = 3        # Internal void (if hollowed)
    DETAIL = 4        # High-saliency surface features
    RESERVED = 5      # Mechanics/electronics corridors (future)
```

### 7.3 MRF Energy Formulation

The label assignment is formulated as a Markov Random Field (MRF) energy minimization:

```
E_MRF(y) = Σ_v ψ_v(y_v) + Σ_{(u,v)∈N} ψ_uv(y_u, y_v)
```

where:
- `y_v ∈ {CORE, SHELL, APPENDAGE, CAVITY, DETAIL, RESERVED}` is the label at voxel v
- `ψ_v(y_v)` is the **unary cost** (data term) based on local features
- `ψ_uv(y_u, y_v)` is the **pairwise cost** (smoothness term) penalizing label disagreement between neighbors
- `N` is the 6-connected neighborhood

#### 7.3.1 Unary Cost (Data Term)

For each voxel v and each label l, define the unary cost based on thickness, boundary status, curvature, and accessibility:

```python
def compute_unary_costs(grid: FeatureVoxelGrid) -> np.ndarray:
    """Compute unary MRF costs. Shape: [X, Y, Z, n_labels]"""
    X, Y, Z = grid.shape
    n_labels = 6
    costs = np.full((X, Y, Z, n_labels), 1e6, dtype=np.float32)  # high default

    for v in occupied_voxels(grid):
        t = grid.thickness[v]  # structural depth
        b = grid.boundary_mask[v]  # is boundary?
        k = grid.curvature[v]  # curvature
        a = grid.accessibility[v]  # accessibility

        # CORE: deep interior, high thickness
        costs[v][RegionLabel.CORE] = max(0, 3.0 - t) + 2.0 * b

        # SHELL: boundary voxels with moderate thickness
        costs[v][RegionLabel.SHELL] = max(0, t - 3.0) + 2.0 * (1 - b)

        # APPENDAGE: thin regions
        costs[v][RegionLabel.APPENDAGE] = max(0, t - 2.0) + 1.0 * (1 - b)

        # CAVITY: non-occupied (handled separately)
        costs[v][RegionLabel.CAVITY] = 0.0 if not grid.occupancy[v] else 1e6

        # DETAIL: high curvature + boundary
        k_norm = k / max(grid.curvature.max(), 1e-8)
        costs[v][RegionLabel.DETAIL] = 2.0 * (1 - k_norm) + 1.0 * (1 - b)

        # RESERVED: high cost by default (only set explicitly)
        costs[v][RegionLabel.RESERVED] = 10.0

    return costs
```

**Mathematics**: The unary cost encodes local evidence:

```
ψ_v(CORE) = max(0, 3 - t(v)) + 2 · 𝟙[v ∈ ∂V]
ψ_v(SHELL) = max(0, t(v) - 3) + 2 · 𝟙[v ∉ ∂V]
ψ_v(APPENDAGE) = max(0, t(v) - 2) + 𝟙[v ∉ ∂V]
ψ_v(DETAIL) = 2(1 - κ̃(v)) + 𝟙[v ∉ ∂V]
```

where t(v) = thickness, κ̃(v) = normalized curvature.

#### 7.3.2 Pairwise Cost (Smoothness Term)

The Potts model penalizes neighboring voxels with different labels:

```
ψ_uv(y_u, y_v) = λ_smooth · 𝟙[y_u ≠ y_v] · exp(-β · |d(u) - d(v)|)
```

where:
- `λ_smooth` = smoothness weight (typically 1.0–5.0)
- `β` = contrast sensitivity (typically 0.5)
- `|d(u) - d(v)|` = SDF difference between neighbors (high difference = natural boundary, lower penalty for label change)

This is the **contrast-sensitive Potts model**: label changes are penalized less at natural boundaries (where the SDF changes rapidly) and more in smooth regions.

```python
def compute_pairwise_costs(grid: FeatureVoxelGrid,
                           lambda_smooth: float = 2.0,
                           beta: float = 0.5) -> dict:
    """Compute pairwise MRF costs for 6-connected neighbors."""
    pairwise = {}
    for (u, v) in neighbor_pairs_6connected(grid):
        sdf_diff = abs(grid.sdf[u] - grid.sdf[v])
        cost = lambda_smooth * np.exp(-beta * sdf_diff)
        pairwise[(u, v)] = cost
    return pairwise
```

#### 7.3.3 Solving the MRF

Use **alpha-expansion** or **graph cuts** to minimize the MRF energy. For the Potts model with metric pairwise costs, alpha-expansion gives a solution within a factor of 2 of optimal.

**Algorithm: Alpha-Expansion (Boykov, Veksler, Zabih 2001)**

```
Input: unary costs ψ_v(l), pairwise costs ψ_uv(l_u, l_v), initial labeling y⁰
Output: locally optimal labeling y*

1. y ← y⁰ (initialize, e.g., all CORE)
2. repeat
3.   improved ← false
4.   for each label α ∈ {CORE, SHELL, APPENDAGE, DETAIL, RESERVED}:
5.     Construct binary graph-cut problem:
6.       For each voxel v, decide: keep y_v or switch to α
7.       s-t edges encode unary costs for keeping vs switching
8.       n-links encode pairwise costs
9.     Solve min-cut (e.g., Boykov-Kolmogorov max-flow)
10.    If energy decreased: y ← new labeling, improved ← true
11. until not improved
12. return y
```

**Complexity**: O(n_labels × max_flow_iterations × |V|). For typical voxel grids (10K–100K occupied voxels) and 5 labels, this runs in seconds.

**Implementation**: Use the `pygco` library (Python wrapper for GCO: Graph Cuts Optimization) or implement using `networkx` / custom max-flow.

**Practical simplification**: If MRF is too heavy for initial implementation, use a simpler rule-based labeling:

```python
def simple_region_labeling(grid: FeatureVoxelGrid) -> np.ndarray:
    """Simple rule-based region labeling (no MRF)."""
    labels = np.full(grid.shape, RegionLabel.CORE, dtype=np.int32)
    labels[grid.boundary_mask] = RegionLabel.SHELL
    labels[grid.thickness <= 2] = RegionLabel.APPENDAGE
    labels[grid.boundary_mask & (grid.curvature > grid.curvature.max() * 0.5)] = RegionLabel.DETAIL
    labels[~grid.occupancy] = RegionLabel.CAVITY
    return labels
```

---

## 8. PRIMITIVE FITTING & CUBOID DECOMPOSITION

### 8.1 Purpose

Before placing individual LEGO parts, decompose the voxel object into large axis-aligned primitives (cuboids, wedges, cylinders). This:
1. Seeds macro-part candidates (hulls, panels, vehicle bases)
2. Provides lower bounds on part count and cost
3. Isolates "boxy" from "non-boxy" regions
4. Guides scale search toward "resonant" scales

### 8.2 Maximal Cuboid Extraction

**Problem**: Find the set of maximal axis-aligned cuboids that cover the occupied voxel set.

**Algorithm: Greedy Maximal Box Extraction**

```
Input: occupancy grid O[X, Y, Z]
Output: list of cuboids [(x_min, y_min, z_min, x_max, y_max, z_max), ...]

1. remaining ← copy(O)
2. cuboids ← []
3. while remaining.any():
4.   # Find the largest axis-aligned box in remaining
5.   best_box ← None
6.   best_volume ← 0
7.   for each occupied voxel (x, y, z) in remaining:
8.     # Extend in each direction as far as possible
9.     box ← grow_box(remaining, x, y, z)
10.    if volume(box) > best_volume:
11.      best_box ← box
12.      best_volume ← volume(box)
13.  cuboids.append(best_box)
14.  # Remove covered voxels
15.  remaining[best_box.slice] = False
16. return cuboids
```

**Efficient `grow_box` algorithm** (sweep-based):

```python
def grow_box(occ: np.ndarray, x0: int, y0: int, z0: int) -> tuple:
    """Grow the largest axis-aligned box starting from (x0, y0, z0).

    Uses the standard maximal rectangle algorithm extended to 3D:
    1. Fix z-range, find max 2D rectangle in each XY slice
    2. Extend z-range while rectangle remains valid
    """
    X, Y, Z = occ.shape

    best_vol = 0
    best_box = (x0, y0, z0, x0, y0, z0)

    # For each z-start
    for z1 in range(z0, Z):
        if not occ[x0, y0, z1]:
            break
        # Find max rectangle in XY plane for z-range [z0, z1]
        # All voxels in [x_min:x_max, y_min:y_max, z0:z1+1] must be occupied
        x_min, x_max = x0, x0
        y_min, y_max = y0, y0

        # Extend x+
        while x_max + 1 < X and all(occ[x_max+1, y0, z0:z1+1]):
            x_max += 1
        # Extend x-
        while x_min - 1 >= 0 and all(occ[x_min-1, y0, z0:z1+1]):
            x_min -= 1
        # Extend y+ (constrained by x range)
        while y_max + 1 < Y and all(occ[x_min:x_max+1, y_max+1, z0:z1+1]):
            y_max += 1
        # Extend y-
        while y_min - 1 >= 0 and all(occ[x_min:x_max+1, y_min-1, z0:z1+1]):
            y_min -= 1

        vol = (x_max - x_min + 1) * (y_max - y_min + 1) * (z1 - z0 + 1)
        if vol > best_vol:
            best_vol = vol
            best_box = (x_min, y_min, z0, x_max, y_max, z1)

    return best_box
```

**Better algorithm**: Use the **3D maximal empty rectangle** approach. For each layer z, maintain a histogram of consecutive occupied voxels above, then apply the 2D maximal rectangle in histogram algorithm (O(XY) per layer). Extend to 3D by iterating over z-ranges.

**Complexity**: O(X·Y·Z²) for the full sweep, which is acceptable for typical LEGO grids (≤ 200³).

### 8.3 Primitive Fitting Energy

For each candidate primitive type (cuboid, wedge, cylinder, cone, shell), define a fitting energy:

```
E_prim(θ; R) = λ₁ · VolMiss(g_θ, R) + λ₂ · VolOver(g_θ, R)
             + λ₃ · SurfMiss(g_θ, R) + λ₄ · NormalMismatch(g_θ, R)
```

where:
- `g_θ` = primitive with parameters θ (position, size, orientation)
- `R ⊆ V` = target voxel region
- `VolMiss = |R \ g_θ|` = voxels in R not covered by primitive
- `VolOver = |g_θ \ R|` = voxels in primitive not in R
- `SurfMiss` = boundary voxels of R not approximated by primitive surface
- `NormalMismatch` = average angular error between primitive surface normals and target normals at boundary

**Cuboid fitting**: θ = (x_min, y_min, z_min, x_max, y_max, z_max). Fitting is exact from the maximal box extraction.

**Wedge fitting**: θ = (base_box, slope_direction, slope_angle). Fit by testing each face of a cuboid with a sloped cut:

```python
def fit_wedge(region_occ: np.ndarray, region_normals: np.ndarray) -> WedgeFit:
    """Fit a wedge primitive to a voxel region."""
    # Start from the bounding box of the region
    bbox = bounding_box(region_occ)

    # For each face of the bounding box, try a sloped cut
    best_fit = None
    best_energy = float('inf')

    for face in ['x+', 'x-', 'y+', 'y-', 'z+', 'z-']:
        for angle in [30, 45, 60]:
            wedge = generate_wedge_voxels(bbox, face, angle)
            energy = compute_primitive_energy(wedge, region_occ, region_normals)
            if energy < best_energy:
                best_energy = energy
                best_fit = WedgeFit(bbox, face, angle, energy)

    return best_fit
```

**Cylinder fitting**: θ = (center_x, center_y, z_min, z_max, radius). Fit by:
1. Project region onto XY plane
2. Fit circle using least-squares on boundary pixels
3. Extend vertically

### 8.4 Primitive Decomposition as Set Cover

Given fitted primitives, select a subset that covers the target with minimum cost:

```
min Σ_i c_i · x_i
s.t. Σ_{i: v ∈ g_i} x_i ≥ 1  ∀ v ∈ V
     x_i ∈ {0, 1}
```

This is a weighted set cover problem. Use the **greedy approximation** (O(log n) approximation ratio):

```
1. remaining ← V
2. selected ← []
3. while remaining is not empty:
4.   Choose primitive i maximizing |g_i ∩ remaining| / c_i
5.   selected.append(i)
6.   remaining ← remaining \ g_i
7. return selected
```

### 8.5 Output

The primitive decomposition produces:
- List of fitted primitives with types, parameters, and fit energies
- Residual voxels not well-explained by any primitive
- Lower bound on part count (each primitive ≥ 1 part)
- Candidate regions for macro parts (large primitives → potential hull/panel/cockpit candidates)

---

## 9. CANDIDATE PLACEMENT ENGINE & CONFLICT GRAPH

### 9.1 Purpose

Generate all legal candidate placements of all allowed parts at all valid positions and orientations, then build data structures for efficient optimization.

### 9.2 Candidate Placement Definition

```python
@dataclass(frozen=True)
class CandidatePlacement:
    """A potential placement of a part in the voxel grid."""
    # Identity
    index: int                   # unique index in candidate pool
    part: PartDef               # which part
    orientation: int             # rotation in degrees
    translation: tuple[int, int, int


### 9.2 Candidate Placement Definition (continued)

```python
@dataclass(frozen=True)
class CandidatePlacement:
    """A potential placement of a part in the voxel grid."""
    # Identity
    index: int                          # unique index in candidate pool
    part: PartDef                       # which part
    orientation: int                    # rotation in degrees
    translation: tuple[int, int, int]   # (x, y, z) grid position

    # Precomputed geometry
    occupied_voxels: frozenset[tuple[int,int,int]]  # set of voxels this placement fills
    visible_faces: frozenset[tuple[int,int,int,int,int,int]]  # (x,y,z,nx,ny,nz) exposed faces

    # Precomputed scores
    coverage_score: float       # weighted voxels covered (using w(v))
    surface_score: float        # visible-face normal agreement
    region_compatibility: float # how well it fits its region label
    interface_utility: float    # stud/anti-stud connections offered
    cost: float                 # part cost
    style_penalty: float        # kitbash/semantic penalty
    conflict_count: int         # number of conflicting placements (approx)

    # Region membership
    primary_region: int         # dominant region label of covered voxels
```

### 9.3 Candidate Generation Algorithm

```
Input: FeatureVoxelGrid G, LegalUniverse U, RegionLabels R
Output: CandidatePool P

1. P ← empty list
2. For each part p in U.parts:
3.   For each orientation o in p.rotations:
4.     mask ← p.geometry.occupancy_masks[o]  # bool[W,D,H]
5.     W, D, H = mask.shape
6.     # Scan all valid translations
7.     For x in range(0, G.shape[0] - W + 1):
8.       For y in range(0, G.shape[1] - D + 1):
9.         For z in range(0, G.shape[2] - H + 1):
10.          # Quick rejection: does this overlap target at all?
11.          target_overlap = count_overlap(G.occupancy, mask, x, y, z)
12.          if target_overlap == 0:
13.            continue  # placement covers no target voxels
14.
15.          # Quick rejection: does it spill too far outside target?
16.          total_voxels = mask.sum()
17.          spill = total_voxels - target_overlap
18.          if spill / total_voxels > 0.3:  # >30% outside target
19.            continue
20.
21.          # Region compatibility check
22.          region_compat = compute_region_compatibility(R, mask, x, y, z)
23.          if region_compat < 0.3:
24.            continue
25.
26.          # Compute full scores
27.          cp = build_candidate(p, o, (x,y,z), G, R, mask)
28.          P.append(cp)
29.
30. # Prune: keep top-K candidates per region per part family
31. P ← prune_candidates(P, max_per_region_family=500)
32. return P
```

**Complexity**: For a grid of size N³ and M parts with average K orientations, the naive scan is O(M·K·N³). For N=50 and M=200, K=4, this is ~10⁹ operations — too slow.

**Acceleration strategies**:
1. **Bounding-box pre-filter**: Only scan positions where the part's bounding box overlaps the target's bounding box
2. **Occupancy integral image**: Precompute 3D prefix sums for O(1) overlap counting
3. **FFT for large parts**: Use convolution-based scoring (§12)
4. **Region-guided scanning**: Only generate candidates in compatible regions
5. **Coarse-to-fine**: Generate at coarse level first, refine at fine level

### 9.4 3D Prefix Sum for Fast Overlap Counting

```python
def build_prefix_sum_3d(grid: np.ndarray) -> np.ndarray:
    """Build 3D prefix sum (integral image) for O(1) box queries.

    For any axis-aligned box [x1:x2, y1:y2, z1:z2], the sum of
    values in that box can be computed in O(1) using inclusion-exclusion.
    """
    return grid.astype(np.int64).cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)

def query_box_sum(prefix: np.ndarray, x1, y1, z1, x2, y2, z2) -> int:
    """Query sum in box [x1, y1, z1] to [x2, y2, z2] inclusive. O(1)."""
    def S(x, y, z):
        if x < 0 or y < 0 or z < 0:
            return 0
        return prefix[min(x, prefix.shape[0]-1),
                      min(y, prefix.shape[1]-1),
                      min(z, prefix.shape[2]-1)]

    return (S(x2,y2,z2) - S(x1-1,y2,z2) - S(x2,y1-1,z2) - S(x2,y2,z1-1)
            + S(x1-1,y1-1,z2) + S(x1-1,y2,z1-1) + S(x2,y1-1,z1-1)
            - S(x1-1,y1-1,z1-1))
```

**Mathematics**: The 3D prefix sum P(x,y,z) = Σ_{i≤x,j≤y,k≤z} A(i,j,k). By inclusion-exclusion, the sum over any box [x₁,x₂]×[y₁,y₂]×[z₁,z₂] is computed from 8 prefix sum lookups.

### 9.5 Conflict Graph

Two candidate placements **conflict** if they occupy any common voxel:

```
conflict(p₁, p₂) ⟺ S_{p₁} ∩ S_{p₂} ≠ ∅
```

Build the conflict graph as an adjacency structure:

```python
@dataclass
class ConflictGraph:
    """Graph where nodes are candidate placements, edges are conflicts."""
    n_candidates: int
    # For each voxel, list of candidate indices that occupy it
    voxel_to_candidates: dict[tuple[int,int,int], list[int]]
    # For each candidate, set of conflicting candidate indices
    conflicts: dict[int, set[int]]

def build_conflict_graph(candidates: list[CandidatePlacement]) -> ConflictGraph:
    """Build conflict graph from candidate placements."""
    voxel_to_cands = defaultdict(list)

    # Index: which candidates occupy each voxel
    for cp in candidates:
        for v in cp.occupied_voxels:
            voxel_to_cands[v].append(cp.index)

    # Build adjacency: two candidates conflict if they share a voxel
    conflicts = defaultdict(set)
    for v, cand_list in voxel_to_cands.items():
        for i in range(len(cand_list)):
            for j in range(i + 1, len(cand_list)):
                conflicts[cand_list[i]].add(cand_list[j])
                conflicts[cand_list[j]].add(cand_list[i])

    return ConflictGraph(
        n_candidates=len(candidates),
        voxel_to_candidates=dict(voxel_to_cands),
        conflicts=dict(conflicts),
    )
```

### 9.6 Attachment Graph

Two candidate placements are **attached** if they share a stud-to-anti-stud connection:

```python
def build_attachment_graph(candidates: list[CandidatePlacement],
                           legal_universe: LegalUniverse) -> nx.Graph:
    """Build graph where edges = stud/anti-stud connections between placements."""
    G = nx.Graph()

    # Index stud and anti-stud positions by voxel
    stud_at: dict[tuple, list[int]] = defaultdict(list)
    anti_stud_at: dict[tuple, list[int]] = defaultdict(list)

    for cp in candidates:
        part = cp.part
        for stud_pos in transform_positions(part.interfaces.stud_positions,
                                             cp.orientation, cp.translation):
            stud_at[stud_pos].append(cp.index)
        for as_pos in transform_positions(part.interfaces.anti_stud_positions,
                                           cp.orientation, cp.translation):
            anti_stud_at[as_pos].append(cp.index)

    # Edge between candidates sharing stud↔anti-stud at same position
    for pos in stud_at:
        if pos in anti_stud_at:
            for s_idx in stud_at[pos]:
                for a_idx in anti_stud_at[pos]:
                    if s_idx != a_idx:
                        G.add_edge(s_idx, a_idx)

    return G
```

### 9.7 Neighborhood Index for Local Repair

For LNS and local repair, we need fast lookup of candidates near a given region:

```python
@dataclass
class SpatialIndex:
    """Spatial index for fast candidate lookup by region."""
    # Grid of cell size C, mapping cell → candidate indices
    cell_size: int  # typically 4–8 studs
    cells: dict[tuple[int,int,int], list[int]]

    def candidates_in_region(self, x_min, y_min, z_min,
                              x_max, y_max, z_max) -> set[int]:
        """Return all candidate indices overlapping the given box."""
        result = set()
        for cx in range(x_min // self.cell_size, x_max // self.cell_size + 1):
            for cy in range(y_min // self.cell_size, y_max // self.cell_size + 1):
                for cz in range(z_min // self.cell_size, z_max // self.cell_size + 1):
                    result.update(self.cells.get((cx, cy, cz), []))
        return result
```

---

## 10. MASTER OPTIMIZATION: SET COVER / SET PARTITIONING

### 10.1 The Core Mathematical Model

This is the central optimization formulation for Rubric. Let:

- V = set of occupied target voxels
- B ⊆ V = boundary (visible) voxels
- P = set of all candidate placements (after pruning)
- For each placement p ∈ P, let S_p ⊂ Z³ = occupied voxels of that placement
- x_p ∈ {0, 1} = decision variable: is placement p selected?

**Objective function** (minimize):

```
E(x) = α·E_vol(x) + β·E_surf(x) + γ·E_normal(x) + δ·E_topo(x)
     + ε·E_color(x) + ζ·E_cost(x) + η·E_parts(x) + θ·E_style(x)
     + ι·E_instr(x) + κ·E_struct(x)
```

Each term fully defined:

**Volume error** — penalizes uncovered target voxels and overfill outside target:

```
E_vol(x) = Σ_{v ∈ V} w_v^in · 𝟙[v ∉ U(x)] + λ_over · Σ_{v ∉ V} w_v^out · 𝟙[v ∈ U(x)]

where U(x) = ⋃_{p: x_p=1} S_p  (union of all selected placements)
```

In the MILP, introduce auxiliary binary variables `u_v` for each voxel v:
- `u_v = 1` if voxel v is covered by at least one selected placement
- Enforced by: `u_v ≤ Σ_{p: v ∈ S_p} x_p` and `u_v ≥ x_p` for each p covering v

Then: `E_vol = Σ_{v ∈ V} w_v^in · (1 - u_v) + λ_over · Σ_{v ∉ V} w_v^out · u_v`

**Surface error** — boundary voxels weighted more heavily:

```
E_surf(x) = Σ_{v ∈ B} w_v^surf · 𝟙[v ∉ U(x)] + λ_over' · Σ_{v ∈ U(x)\V} φ(d(v, ∂V))

where φ(d) = d²  (quadratic penalty for distance to boundary)
```

This makes being wrong near the visible surface much more costly than being wrong deep inside.

**Visible-face orientation error** — for each visible face of the selected placements, compare its normal to the target surface normal:

```
E_normal(x) = Σ_{f ∈ F_visible(x)} w_f · (1 - ⟨n_f, n̂_f^target⟩)

where:
  F_visible(x) = set of exposed faces of the selected placement arrangement
  n_f = outward normal of face f
  n̂_f^target = target surface normal at face f's position (from SDF gradient)
```

**Linearization**: Since this depends on which faces are exposed (which depends on the full solution), approximate by precomputing per-candidate normal agreement scores and adding them linearly:

```
E_normal(x) ≈ Σ_p normal_penalty_p · x_p
```

**Topology error** — preserve connected components and major tunnels:

```
E_topo(x) = μ₁ · |c(U(x)) - c(V)| + μ₂ · |t(U(x)) - t(V)|

where:
  c(·) = number of connected components
  t(·) = tunnel/void count (approximated by complement flood-fill)
```

**Note**: This is hard to linearize exactly. Use as a post-hoc penalty in the feedback loop rather than in the master MILP.

**Color error** — only on visible voxels:

```
E_color(x) = Σ_{q ∈ Q_visible} w_q · ColorDist(c_q(x), c_q^target)

where:
  Q_visible = visible voxel positions
  c_q(x) = color of the selected placement covering q
  c_q^target = target color at q (from texture sampling)
  ColorDist = perceptual color distance (CIEDE2000 or LCH)
```

**Linearization**: For each candidate placement p with color c_p, precompute:

```
color_penalty_p = Σ_{v ∈ S_p ∩ B} w_v · ColorDist(c_p, target_color(v))
```

Then: `E_color(x) ≈ Σ_p color_penalty_p · x_p`

**Cost penalty**:

```
E_cost(x) = Σ_p c_p · x_p

where c_p = market cost of the part used by placement p
```

**Part count penalty**:

```
E_parts(x) = Σ_p x_p
```

**Style penalty** — penalizes semantically weird part reuse:

```
E_style(x) = Σ_p s_p · x_p

where s_p = style_penalty of the part (high for aircraft hulls used as random filler, etc.)
```

**Instruction complexity proxy**:

```
E_instr(x) = ν₁ · estimated_steps(x) + ν₂ · fragile_joins(x)
```

Approximate by: `E_instr(x) ≈ Σ_p instr_penalty_p · x_p`

**Structural proxy** — coarse structural risk before full structural solve:

```
E_struct(x) = ρ₁ · isolated_islands(x) + ρ₂ · unsupported_spans(x)
            + ρ₃ · weak_seams(x) + ρ₄ · thin_appendage_risks(x)
```

Approximate linearly per candidate where possible.

### 10.2 Hard Constraints

**No overlap** — each voxel covered by at most one placement:

```
Σ_{p: v ∈ S_p} x_p ≤ 1    ∀ v ∈ grid
```

**Coverage requirement** — required voxels must be covered:

```
Σ_{p: v ∈ S_p} x_p ≥ 1    ∀ v ∈ V_required
```

where V_required ⊆ V is the set of voxels that must be filled (typically all boundary voxels, optionally all interior voxels).

**Inventory constraints** — if part i has stock limit L_i:

```
Σ_{p ∈ P_i} x_p ≤ L_i    ∀ part types i
```

**Symmetry ties** — if symmetry operator σ is accepted:

```
x_p = x_{σ(p)}    for all tied placement pairs
```

**Category/tag exclusion** — enforced by construction (excluded parts never enter P).

### 10.3 MILP Formulation

Combining the above into a single Mixed-Integer Linear Program:

```
minimize:
    Σ_p (α·cov_penalty_p + β·surf_penalty_p + γ·normal_penalty_p
        + ε·color_penalty_p + ζ·cost_p + η·1 + θ·style_p
        + ι·instr_p + κ·struct_proxy_p) · x_p
    + α·Σ_{v∈V} w_v · (1 - u_v)  # uncovered penalty

subject to:
    Σ_{p: v∈S_p} x_p ≤ 1              ∀ v       (no overlap)
    u_v ≤ Σ_{p: v∈S_p} x_p            ∀ v∈V     (coverage indicator)
    Σ_{p: v∈S_p} x_p ≥ 1              ∀ v∈V_req (required coverage)
    Σ_{p∈P_i} x_p ≤ L_i               ∀ i       (inventory)
    x_p = x_{σ(p)}                      symmetry  (optional)
    x_p ∈ {0, 1}                        ∀ p
    u_v ∈ {0, 1}                        ∀ v
```

**Solver**: Use Google OR-Tools CP-SAT solver (excellent for 0-1 problems with side constraints) or a commercial MILP solver (Gurobi, CPLEX) if available.

### 10.4 Practical Size Estimates

For a 40-stud model:
- Grid: ~40×40×60 = 96,000 voxels
- Occupied: ~20,000 voxels
- Boundary: ~8,000 voxels
- Candidate placements (after pruning): ~50,000–200,000
- Overlap constraints: ~20,000 (one per voxel)
- Variables: ~50,000–200,000 binary

This is **large but tractable** for CP-SAT with good pruning. The key is aggressive candidate pruning (§9.3) and column generation (§11).

### 10.5 Solving Strategy

1. **Relaxation**: Solve LP relaxation first for dual prices and lower bounds
2. **Rounding**: Round fractional solution, fix high-confidence variables
3. **Branch-and-bound**: Solve remaining with CP-SAT
4. **Time limit**: Set 60–300s time limit; return best incumbent
5. **Warm start**: Use greedy solution (current multipass output) as initial incumbent

---

## 11. COLUMN GENERATION / BRANCH-AND-PRICE

### 11.1 Why Column Generation

If Rubric supports hundreds of part types with multiple orientations, the candidate pool P can contain millions of placements. Enumerating all of them is impractical. Column generation solves this by:

1. Starting with a small working set P' ⊂ P
2. Solving the LP relaxation of the master problem over P'
3. Using dual prices to find promising new placements (pricing problem)
4. Adding those placements to P' and re-solving
5. Repeating until no improving placement exists

### 11.2 Mathematical Framework

**Restricted Master Problem (RMP)** — LP relaxation over current columns P':

```
minimize  Σ_{p∈P'} c̃_p · x_p + α·Σ_{v∈V} w_v·(1-u_v)
subject to:
    Σ_{p∈P': v∈S_p} x_p ≤ 1           ∀ v     → dual: π_v ≥ 0
    u_v ≤ Σ_{p∈P': v∈S_p} x_p         ∀ v∈V   → dual: μ_v ≥ 0
    Σ_{p∈P': v∈S_p} x_p ≥ 1           ∀ v∈V_req → dual: λ_v ≥ 0
    0 ≤ x_p ≤ 1, 0 ≤ u_v ≤ 1
```

where `c̃_p` is the combined per-placement cost (all linearized objective terms).

**Dual prices**:
- `π_v` = shadow price of the overlap constraint at voxel v (value of freeing voxel v)
- `μ_v` = shadow price of coverage linking
- `λ_v` = shadow price of required coverage at voxel v

**Reduced cost** of a new candidate placement p ∉ P':

```
c̄_p = c̃_p - Σ_{v∈S_p} (π_v + μ_v·𝟙[v∈V] + λ_v·𝟙[v∈V_req])
```

If `c̄_p < 0`, adding p to the master can improve the objective.

### 11.3 Pricing Subproblem

The pricing problem finds the placement with most negative reduced cost:

```
minimize  c̄_p = c̃_p - Σ_{v∈S_p} dual_value(v)
over:     all parts i ∈ LegalUniverse
          all orientations o ∈ i.rotations
          all translations t ∈ Z³ (valid positions)
```

This is a **combinatorial search** over (part, orientation, translation) triples. For each part-orientation pair, the reduced cost is:

```
c̄(i, o, t) = c̃(i, o) - Σ_{v∈mask(i,o)+t} dual_value(v)
```

where `mask(i,o)` is the voxelized footprint and `dual_value(v) = π_v + μ_v + λ_v`.

**Key insight**: For a fixed part-orientation pair, the reduced cost over all translations is a **correlation** between the part mask and the dual value field. This can be computed efficiently with FFT (§12).

### 11.4 Column Generation Algorithm

```
Input: LegalUniverse U, FeatureVoxelGrid G, initial candidates P'
Output: Optimal or near-optimal LP solution, enriched candidate pool

1. P' ← initial_candidates (e.g., greedy solution placements + random sample)
2. repeat:
3.   Solve RMP(P') → optimal LP solution x*, dual prices (π, μ, λ)
4.   Compute dual_field(v) = π_v + μ_v + λ_v for all v
5.
6.   # Pricing: find most negative reduced cost placement
7.   best_rc = 0  # threshold
8.   new_columns = []
9.   For each part i in U.parts:
10.    For each orientation o in i.rotations:
11.      # FFT-based scoring for all translations (§12)
12.      rc_field = fft_reduced_cost(mask(i,o), dual_field, c̃(i,o))
13.      # Find translations with rc < -ε
14.      neg_translations = argwhere(rc_field < -ε)
15.      For each t in top_K(neg_translations, K=10):
16.        cp = build_candidate(i, o, t, G)
17.        new_columns.append(cp)
18.
19.  if len(new_columns) == 0:
20.    break  # no improving columns → LP optimal
21.
22.  P' ← P' ∪ new_columns
23.
24. # Branch-and-bound on integer solution
25. Solve MILP(P') with warm start from LP solution
26. return solution
```

### 11.5 Convergence

Column generation converges when no placement has negative reduced cost. The LP relaxation is then solved to optimality over the full (implicit) candidate set. Branch-and-bound then finds the integer optimum.

**Practical notes**:
- Add multiple columns per iteration (multi-column generation) for faster convergence
- Use a column pool with aging: remove columns not selected in last K iterations
- Set iteration limit (e.g., 50 iterations) for practical runtime

---

## 12. FFT-BASED TRANSLATION SCORING

### 12.1 Mathematical Foundation

For a fixed part-orientation pair with voxel mask A[u] and a scoring field B[v] (e.g., dual values, occupancy, or weighted coverage), the score over all translations t is:

```
C(t) = Σ_u A(u) · B(u + t)
```

This is a **cross-correlation**, computable via FFT:

```
C = F⁻¹(F(A)* · F(B))
```

where:
- F = 3D discrete Fourier transform
- F⁻¹ = inverse DFT
- * = complex conjugate

### 12.2 Implementation

```python
def fft_translation_scores(
    part_mask: np.ndarray,    # bool [w, d, h] — part voxel mask
    score_field: np.ndarray,  # float [X, Y, Z] — scoring field
) -> np.ndarray:
    """Compute placement score for all translations using FFT.

    Returns: float [X, Y, Z] where result[x,y,z] = score of placing
             part with bottom-left corner at (x,y,z).

    Mathematics:
        C(t) = Σ_u A(u) · B(u + t) = (A ⋆ B)(t)

        Using cross-correlation theorem:
        C = IFFT(conj(FFT(A_padded)) · FFT(B))
    """
    X, Y, Z = score_field.shape
    w, d, h = part_mask.shape

    # Pad part mask to full grid size
    A_padded = np.zeros((X, Y, Z), dtype=np.float64)
    A_padded[:w, :d, :h] = part_mask.astype(np.float64)

    # FFT
    FA = np.fft.fftn(A_padded)
    FB = np.fft.fftn(score_field.astype(np.float64))

    # Cross-correlation
    C = np.real(np.fft.ifftn(np.conj(FA) * FB))

    return C.astype(np.float32)


def fft_overlap_count(
    part_mask: np.ndarray,    # bool [w, d, h]
    occupancy: np.ndarray,    # bool [X, Y, Z]
) -> np.ndarray:
    """Count how many part voxels overlap target for each translation.

    overlap(t) = Σ_u A(u) · O(u + t)
    """
    return fft_translation_scores(part_mask, occupancy.astype(np.float64))


def fft_collision_count(
    part_mask: np.ndarray,    # bool [w, d, h]
    placed_mask: np.ndarray,  # bool [X, Y, Z] — already placed voxels
) -> np.ndarray:
    """Count collisions with already-placed voxels for each translation."""
    return fft_translation_scores(part_mask, placed_mask.astype(np.float64))


def fft_reduced_cost(
    part_mask: np.ndarray,    # bool [w, d, h]
    dual_field: np.ndarray,   # float [X, Y, Z] — dual values
    base_cost: float,         # per-placement cost c̃
) -> np.ndarray:
    """Compute reduced cost for all translations.

    rc(t) = base_cost - Σ_u A(u) · dual_field(u + t)
    """
    dual_coverage = fft_translation_scores(part_mask, dual_field)
    return base_cost - dual_coverage
```

### 12.3 Complexity Analysis

- **Naive per-translation scoring**: O(|mask| · N³) for all N³ translations
- **FFT scoring**: O(N³ · log(N³)) for ALL translations simultaneously

For N=50: naive = 50³ · 50³ ≈ 10¹⁰; FFT = 50³ · log(50³) ≈ 2×10⁶. That is a **~5000× speedup**.

### 12.4 When to Use FFT

| Use Case | Benefit |
|----------|---------|
| Macro-part placement (hulls, panels, cockpits) | Huge — large masks, many translations |
| Column generation pricing | Critical — must evaluate all translations quickly |
| Initial candidate scoring | Useful — batch score all positions at once |
| Collision checking during LNS | Moderate — avoid per-voxel iteration |

**When NOT to use FFT**: For small parts (1×1, 1×2) where the mask is tiny, direct iteration is faster than the FFT overhead.

---

## 13. STRUCTURAL FEEDBACK MODULE

### 13.1 Purpose

After the geometry master selects a candidate arrangement, the structural module tests feasibility and returns **machine-readable feedback constraints** (cuts) to the master. This is the Benders-style decomposition loop.

### 13.2 Structural Checks

New module: `rubric/build/structural.py`

#### 13.2.1 Global Connectivity

The selected placements must form a single connected component in the attachment graph (stud-to-anti-stud connections):

```python
def check_global_connectivity(
    selected: list[CandidatePlacement],
    attachment_graph: nx.Graph,
) -> ConnectivityResult:
    """Check if selected placements form one connected component."""
    # Subgraph induced by selected placement indices
    selected_indices = {cp.index for cp in selected}
    subgraph = attachment_graph.subgraph(selected_indices)

    components = list(nx.connected_components(subgraph))

    if len(components) == 1:
        return ConnectivityResult(connected=True)

    # Return feedback: which components are disconnected
    return ConnectivityResult(
        connected=False,
        n_components=len(components),
        components=components,
        # Feedback cut: at least one bridge placement must be added
        # between each pair of adjacent components
        required_bridges=find_bridge_candidates(components, attachment_graph),
    )
```

**Feedback cut** (mathematical form):

For disconnected components C₁, C₂, add constraint:
```
Σ_{p ∈ P_bridge(C₁, C₂)} x_p ≥ 1
```
where P_bridge(C₁, C₂) = set of candidate placements that have stud connections to both C₁ and C₂.

#### 13.2.2 Anchor Path to Core

Every placement in a non-base region must have a path in the attachment graph to a stable core/base set (z=0 placements or explicitly designated anchors):

```python
def check_anchor_paths(
    selected: list[CandidatePlacement],
    attachment_graph: nx.Graph,
) -> AnchorResult:
    """Check that every placement has a path to the base."""
    base_indices = {cp.index for cp in selected if cp.translation[2] == 0}

    if not base_indices:
        return AnchorResult(all_anchored=False, unanchored=set(range(len(selected))))

    # BFS from base
    reachable = set()
    queue = deque(base_indices)
    while queue:
        node = queue.popleft()
        if node in reachable:
            continue
        reachable.add(node)
        for neighbor in attachment_graph.neighbors(node):
            if neighbor not in reachable and neighbor in {cp.index for cp in selected}:
                queue.append(neighbor)

    unanchored = {cp.index for cp in selected} - reachable

    if not unanchored:
        return AnchorResult(all_anchored=True)

    return AnchorResult(
        all_anchored=False,
        unanchored_indices=unanchored,
        # Feedback: require support in region around unanchored placements
        required_supports=compute_support_requirements(unanchored, selected, attachment_graph),
    )
```

**Feedback cut**: For each unanchored placement p, require at least one support path:
```
Σ_{q ∈ P_support(p)} x_q ≥ x_p
```
where P_support(p) = candidate placements that connect p to the reachable set.

#### 13.2.3 Cantilever / Unsupported Span Risk

For horizontal spans without vertical support, compute risk based on span length and thickness:

```python
def check_cantilever_risk(
    selected: list[CandidatePlacement],
    grid_shape: tuple[int, int, int],
) -> CantileverResult:
    """Identify unsupported horizontal spans."""
    # Build occupancy grid from selected placements
    occ = np.zeros(grid_shape, dtype=bool)
    for cp in selected:
        for v in cp.occupied_voxels:
            occ[v] = True

    risks = []
    # For each occupied voxel, check support below
    for x in range(grid_shape[0]):
        for y in range(grid_shape[1]):
            for z in range(1, grid_shape[2]):
                if occ[x, y, z] and not occ[x, y, z-1]:
                    # Unsupported voxel — find span length
                    span = measure_unsupported_span(occ, x, y, z)
                    if span > 4:  # configurable threshold
                        risks.append(CantileverRisk(x, y, z, span))

    return CantileverResult(risks=risks)
```

**Mathematics**: For an unsupported span of length L studs and thickness h plates, the structural risk is approximately:

```
risk(L, h) = (L / L_max)² · (1 / h)
```

where L_max is the maximum allowable unsupported span (typically 4–6 studs for standard bricks). The quadratic growth reflects that bending moment grows with L².

#### 13.2.4 Layer Locking / Seam Staggering

Check that horizontal seams between layers are staggered (bricks overlap across z-boundaries):

```python
def check_seam_staggering(
    selected: list[CandidatePlacement],
    grid_shape: tuple[int, int, int],
) -> SeamResult:
    """Check that horizontal seams are staggered across layers."""
    # Build per-layer placement maps
    # For each z-boundary, check that placements above and below overlap
    # (i.e., some placement spans across the boundary)

    weak_seams = []
    for z in range(1, grid_shape[2]):
        # Placements crossing this z-boundary
        crossing = [cp for cp in selected
                    if cp.translation[2] < z and
                    cp.translation[2] + cp.part.geometry.bounding_box[2] > z]

        # Voxels at this boundary that are occupied but not crossed
        # (seam exists here)
        for x in range(grid_shape[0]):
            for y in range(grid_shape[1]):
                # ... check if (x,y,z) and (x,y,z-1) are both occupied
                # but no single placement crosses the boundary at (x,y)
                pass

        # If too many uncrossed seam voxels, flag as weak
        # ...

    return SeamResult(weak_seams=weak_seams)
```

### 13.3 Feedback Cut Types

| Cut Type | Mathematical Form | When Generated |
|----------|------------------|----------------|
| Bridge requirement | Σ_{p∈P_bridge} x_p ≥ 1 | Disconnected components |
| Support requirement | Σ_{p∈P_support(q)} x_p ≥ x_q | Unanchored placement q |
| Forbidden combination | x_p₁ + x_p₂ ≤ 1 | Structurally incompatible pair |
| Seam lock requirement | Σ_{p∈P_cross(z)} x_p ≥ k | Weak seam at z-boundary |
| Region regeneration | remove all x_p for p in region R | Unfixable local region |
| Span support | Σ_{p∈P_column(x,y)} x_p ≥ 1 | Excessive cantilever at (x,y) |

### 13.4 The Alternating Algorithm

```
Input: FeatureVoxelGrid G, LegalUniverse U, SolverMode M
Output: Valid placement arrangement + build instructions

1. Generate initial candidates P (§9)
2. Solve master MILP → candidate solution x* (§10)
3. max_iterations ← 20
4. for iter in range(max_iterations):
5.   # Structural check
6.   result ← check_all_structural(x*, attachment_graph)
7.   if result.all_valid:
8.     break
9.   # Collect feedback cuts
10.  cuts ← result.feedback_cuts
11.  # Add cuts to master
12.  add_constraints(master, cuts)
13.  # Optionally generate new candidates in problem regions
14.  new_cands ← generate_repair_candidates(result.problem_regions, U, G)
15.  P ← P ∪ new_cands
16.  # Re-solve
17.  x* ← solve_master(P, cuts, warm_start=x*)
18.
19. if not result.all_valid:
20.  # Local repair (§14)
21.  x* ← local_repair(x*, result, U, G)
22.
23. return x*
```

---

## 14. LOCAL REPAIR ENGINE (CP-SAT / MILP)

### 14.1 Purpose

For bounded neighborhoods where the global solution has problems (structural failure, poor fidelity, ugly parts, instruction issues), freeze everything outside the neighborhood and solve a smaller exact subproblem.

### 14.2 Neighborhood Selection

```python
def select_repair_neighborhood(
    solution: list[CandidatePlacement],
    problems: list[StructuralProblem],
    grid_shape: tuple[int, int, int],
    max_neighborhood_size: int = 500,  # max candidate placements in neighborhood
) -> RepairNeighborhood:
    """Select a bounded region for local exact repair."""
    # Expand problem region by a margin
    margin = 3  # studs

    problem_voxels = set()
    for prob in problems:
        problem_voxels.update(prob.affected_voxels)

    # Bounding box of problem voxels + margin
    if not problem_voxels:
        return None

    coords = np.array(list(problem_voxels))
    x_min = max(0, coords[:, 0].min() - margin)
    x_max = min(grid_shape[0] - 1, coords[:, 0].max() + margin)
    y_min = max(0, coords[:, 1].min() - margin)
    y_max = min(grid_shape[1] - 1, coords[:, 1].max() + margin)
    z_min = max(0, coords[:, 2].min() - margin)
    z_max = min(grid_shape[2] - 1, coords[:, 2].max() + margin)

    return RepairNeighborhood(
        bounds=(x_min, y_min, z_min, x_max, y_max, z_max),
        frozen_placements=[cp for cp in solution if not overlaps_region(cp, bounds)],
        free_placements=[cp for cp in solution if overlaps_region(cp, bounds)],
    )
```

### 14.3 Local Exact Subproblem

```python
def local_repair(
    neighborhood: RepairNeighborhood,
    legal_universe: LegalUniverse,
    feature_grid: FeatureVoxelGrid,
    structural_requirements: list[Constraint],
) -> list[CandidatePlacement]:
    """Solve exact local repair using CP-SAT.

    Minimize local objective subject to:
    - No overlap within neighborhood
    - No overlap with frozen placements
    - Coverage targets for neighborhood voxels
    - Structural requirements (anchor paths, connectivity, seam locks)
    - User exclusion constraints (same legal universe)
    - Single-island buildability for affected instruction steps
    """
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()

    # Generate local candidates
    local_candidates = generate_candidates_in_region(
        neighborhood.bounds, legal_universe, feature_grid
    )

    # Decision variables
    x = {}
    for cp in local_candidates:
        x[cp.index] = model.NewBoolVar(f'x_{cp.index}')

    # No overlap with frozen placements
    frozen_voxels = set()
    for fp in neighborhood.frozen_placements:
        frozen_voxels.update(fp.occupied_voxels)

    for cp in local_candidates:
        if cp.occupied_voxels & frozen_voxels:
            model.Add(x[cp.index] == 0)  # cannot place here

    # No overlap between local candidates
    voxel_to_local = defaultdict(list)
    for cp in local_candidates:
        for v in cp.occupied_voxels:
            if v not in frozen_voxels:
                voxel_to_local[v].append(cp.index)

    for v, indices in voxel_to_local.items():
        if len(indices) > 1:
            model.Add(sum(x[i] for i in indices) <= 1)

    # Coverage requirement
    for v in neighborhood_target_voxels:
        covering = [i for i in voxel_to_local.get(v, [])]
        if covering:
            model.Add(sum(x[i] for i in covering) >= 1)

    # Structural requirements (from feedback)
    for constraint in structural_requirements:
        apply_structural_constraint(model, x, constraint, local_candidates)

    # Objective: minimize local cost + penalties
    obj_terms = []
    for cp in local_candidates:
        obj_terms.append(int(cp.cost * 1000) * x[cp.index])
    model.Minimize(sum(obj_terms))

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [cp for cp in local_candidates if solver.Value(x[cp.index]) == 1]
    else:
        return neighborhood.free_placements  # fallback: keep original
```

### 14.4 CP-SAT vs MILP Trade-offs

| Aspect | CP-SAT (OR-Tools) | MILP (Gurobi/CPLEX) |
|--------|-------------------|---------------------|
| Boolean variables | Native, very fast | Good |
| Arbitrary linear constraints | Good | Excellent |
| Non-linear constraints | Some support (intervals, etc.) | Requires linearization |
| Free/open source | Yes (OR-Tools) | No (academic licenses available) |
| Performance on 0-1 problems | Excellent | Excellent |
| Warm starting | Limited | Excellent |

**Recommendation**: Use CP-SAT (OR-Tools) for local repair subproblems. It is free, fast on boolean problems, and handles the constraints naturally.

---

## 15. LARGE NEIGHBORHOOD SEARCH (LNS)

### 15.1 Purpose

Once a good global incumbent exists, iteratively improve it by destroying and re-solving selected neighborhoods. This is more effective than global re-optimization because it preserves most of a good solution while allowing exact repairs.

### 15.2 Algorithm

```
Input: incumbent solution x*, FeatureVoxelGrid G, LegalUniverse U
Output: improved solution x**

1. x** ← x*
2. for iteration in range(max_lns_iterations):
3.   # Select destroy neighborhood
4.   D ← select_destroy_set(x**, G)
5.
6.   # Freeze everything outside D
7.   frozen ← {p ∈ x** : p ∉ D}
8.
9.   # Re-optimize D region exactly (§14)
10.  repaired ← local_repair(D, frozen, U, G)
11.
12.  # Evaluate
13.  x_new ← frozen ∪ repaired
14.  if objective(x_new) < objective(x**):
15.    x** ← x_new  # accept improvement
16.  elif accept_by_simulated_annealing(objective(x_new), objective(x**), T):
17.    x** ← x_new  # accept with probability (optional)
18.
19. return x**
```

### 15.3 Destroy Strategies

```python
class DestroyStrategy(Enum):
    WORST_FIDELITY = "worst_fidelity"      # region with highest shape error
    WORST_STRUCTURE = "worst_structure"      # region with structural stress
    HIGHEST_COST = "highest_cost"            # region with most expensive parts
    RANDOM_REGION = "random_region"          # random bounded box
    INSTRUCTION_FAILURE = "instruction_failure"  # region causing build issues
    UGLY_PARTS = "ugly_parts"                # region with high style penalty
    SYMMETRY_BREAK = "symmetry_break"        # region breaking detected symmetry

def select_destroy_set(
    solution: list[CandidatePlacement],
    grid: FeatureVoxelGrid,
    strategy: DestroyStrategy,
    destroy_size: int = 50,  # max placements to destroy
) -> list[CandidatePlacement]:
    """Select placements to destroy for LNS."""

    if strategy == DestroyStrategy.WORST_FIDELITY:
        # Score each placement by how much shape error it contributes
        scores = [(cp, compute_local_fidelity_error(cp, grid)) for cp in solution]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [cp for cp, _ in scores[:destroy_size]]

    elif strategy == DestroyStrategy.HIGHEST_COST:
        scores = [(cp, cp.cost) for cp in solution]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [cp for cp, _ in scores[:destroy_size]]

    elif strategy == DestroyStrategy.RANDOM_REGION:
        # Random bounding box
        center = random.choice(solution).translation
        margin = 5
        return [cp for cp in solution
                if all(abs(cp.translation[i] - center[i]) <= margin for i in range(3))]

    # ... other strategies
```

### 15.4 Adaptive Strategy Selection

Track which destroy strategies yield improvements and bias selection toward successful ones:

```python
class AdaptiveLNS:
    def __init__(self, strategies: list[DestroyStrategy]):
        self.strategies = strategies
        self.weights = {s: 1.0 for s in strategies}
        self.successes = {s: 0 for s in strategies}
        self.attempts = {s: 0 for s in strategies}

    def select_strategy(self) -> DestroyStrategy:
        total = sum(self.weights.values())
        probs = {s: w / total for s, w in self.weights.items()}
        return random.choices(list(probs.keys()), weights=list(probs.values()))[0]

    def update(self, strategy: DestroyStrategy, improved: bool):
        self.attempts[strategy] += 1
        if improved:
            self.successes[strategy] += 1
            self.weights[strategy] *= 1.1  # reward
        else:
            self.weights[strategy] *= 0.95  # decay
```

---

## 16. SCALE SEARCH: FIXED, RANGE, MACRO-AWARE

### 16.1 Three Scale Modes

**Mode A: Fixed Scale**

```
User specifies: "Build at exactly 32 studs tall."
Solver: optimize part usage at that scale only.
```

**Mode B: Range Sweep**

```
User specifies: "Try 24–40 studs tall."
Solver: evaluate candidate scales, return Pareto-optimal outputs.
```

**Mode C: Macro-Aware Adaptive Scale**

```
Solver: detect "resonant" scales where macro parts fit especially well.
Search more densely around those scales.
```

### 16.2 Scale Search Mathematics

The outer problem chooses scale s from candidate set S:

```
min_{s ∈ S}  min_{x ∈ X(s)}  E(x; s)
```

This is a **bilevel optimization**: outer loop chooses scale, inner loop solves placement.

### 16.3 Candidate Scale Generation

```python
def generate_candidate_scales(
    mesh_bounds: tuple[float, float, float],
    stud_pitch_mm: float,
    plate_height_mm: float,
    mode: str,  # "fixed" | "range" | "macro_aware"
    fixed_studs: int | None = None,
    range_min: int | None = None,
    range_max: int | None = None,
    macro_candidates: list[PrimitiveFit] | None = None,
) -> list[int]:
    """Generate candidate scales to evaluate."""

    if mode == "fixed":
        return [fixed_studs]

    elif mode == "range":
        # Uniform sampling + extra points
        step = max(1, (range_max - range_min) // 8)
        candidates = list(range(range_min, range_max + 1, step))
        if range_max not in candidates:
            candidates.append(range_max)
        return sorted(set(candidates))

    elif mode == "macro_aware":
        # Start with range candidates
        base = list(range(range_min, range_max + 1, 2))

        # Add resonant scales from macro part fitting
        resonant = set()
        for prim in macro_candidates:
            # For each macro part, compute scales where it aligns well
            # Scale s means: target_dim_studs = mesh_dim_mm / stud_pitch_mm * s / mesh_max_dim_studs
            for part in prim.matching_parts:
                part_size = max(part.geometry.bounding_box)
                # What scale makes the primitive region ≈ part_size?
                # prim_region_size_studs(s) = prim_region_mm / stud_pitch_mm * s / base_scale
                # Solve for s where prim_region_size_studs(s) ≈ part_size
                ideal_scale = compute_resonant_scale(prim, part, mesh_bounds, stud_pitch_mm)
                if range_min <= ideal_scale <= range_max:
                    resonant.add(ideal_scale)
                    # Also add nearby scales
                    for delta in [-1, 1]:
                        s = ideal_scale + delta
                        if range_min <= s <= range_max:
                            resonant.add(s)

        return sorted(set(base) | resonant)
```

### 16.4 Resonant Scale Computation

For a macro part of size P studs and a primitive region of real-world size R mm, the resonant scale is:

```
s* = P · stud_pitch_mm / R_mm · base_scale
```

where base_scale is the reference scale that maps the mesh bounding box to the grid.

More precisely, if the mesh has bounding dimension D_mm along the axis of interest, and the primitive region spans fraction f of that dimension:

```
At scale s studs, the primitive region spans f · s studs.
We want f · s ≈ P (the macro part size).
So s* = P / f.
```

### 16.5 Pareto Frontier

For each candidate scale, compute the multi-objective score:

```
Score(s) = (E_fidelity(s), E_cost(s), E_parts(s), E_stability(s),
            E_rarity(s), E_instructions(s), E_style(s))
```

Maintain a Pareto frontier: scale s₁ dominates s₂ if s₁ is better on all objectives. Return only non-dominated scales.

```python
def pareto_filter(results: list[ScaleResult]) -> list[ScaleResult]:
    """Return Pareto-optimal scale results."""
    pareto = []
    for r in results:
        dominated = False
        for other in results:
            if other is r:
                continue
            if all(getattr(other, f) <= getattr(r, f) for f in objective_fields) and \
               any(getattr(other, f) < getattr(r, f) for f in objective_fields):
                dominated = True
                break
        if not dominated:
            pareto.append(r)
    return pareto
```

---

## 17. NEW PASS PIPELINE (PASSES 0–8)

### 17.1 Pass 0: Part Universe Compilation

**Input**: User mode (SolverMode), compiled catalog
**Output**: LegalUniverse

**Implementation**: See §5.5. This filters the full compiled catalog by user exclusions, mode gates, cost/rarity limits.

**Key invariant**: The legal universe is immutable for the entire solve. Repair stages CANNOT introduce parts not in the legal universe.

### 17.2 Pass 1: Voxel Analysis & Region Labeling

**Input**: Mesh, target scale
**Output**: FeatureVoxelGrid, VoxelHierarchy, RegionLabels

**Steps**:
1. Load mesh → `MeshData`
2. Center and scale → `GridTransform`
3. Voxelize at finest resolution → binary occupancy
4. Compute feature grid (§6.4): SDF, boundary, normals, curvature, thickness, symmetry, accessibility, weights
5. Build multiresolution hierarchy (§6.5)
6. Compute region labels (§7): MRF or rule-based

### 17.3 Pass 2: Primitive Fitting & Cuboid Decomposition

**Input**: FeatureVoxelGrid, RegionLabels
**Output**: List of fitted primitives, residual voxels, macro-part candidates

**Steps**:
1. Extract maximal cuboids (§8.2)
2. Fit wedges, cylinders, cones, shell envelopes (§8.3)
3. Select covering set of primitives (§8.4)
4. Identify macro-part candidate regions (primitives with bounding box ≥ 4 studs)
5. Compute lower bounds on part count and cost

### 17.4 Pass 3: Scale Search (if range/macro-aware mode)

**Input**: Mesh, LegalUniverse, PrimitiveFits
**Output**: Optimal scale, or Pareto frontier of scales

**Steps**:
1. Generate candidate scales (§16.3)
2. For each candidate scale:
   a. Voxelize at that scale
   b. Quick primitive fit
   c. Coarse placement solve (greedy or LP relaxation)
   d. Estimate multi-objective score
3. Select scale(s) to pursue fully
4. Return to Pass 1 at selected scale if different from initial

### 17.5 Pass 4: Macro Candidate Generation & Placement

**Input**: FeatureVoxelGrid, LegalUniverse (macro-shell parts), PrimitiveFits
**Output**: Selected macro placements (frozen), remaining voxels

**Steps**:
1. From primitive fits, identify regions suitable for macro parts
2. For each macro-capable part in legal universe:
   a. Generate candidate placements using FFT screening (§12)
   b. Score: geometric fit, surface agreement, cost savings, style penalty
3. Solve macro selection (small set cover / beam search):
   - Choose 0 or more macro parts
   - Ensure no overlap
   - Maximize score
   - Preserve enough interface for later passes
4. Freeze selected macro placements
5. Update occupancy: mark macro-covered voxels as filled

**Macro part scoring**:
```
score(p) = a₁·FitScore + a₂·SurfaceGain + a₃·CostSaving
         + a₄·PartCountSaving + a₅·InterfaceUtility
         - a₆·StylePenalty - a₇·RarityPenalty - a₈·FlexibilityLoss
```

### 17.6 Pass 5: Structural Skeleton Planning

**Input**: FeatureVoxelGrid, RegionLabels, Macro placements, LegalUniverse
**Output**: Skeleton placements (frozen), reserved structural volumes

**Steps**:
1. Identify required structural features:
   - Layer-locking plates across seams
   - Vertical columns in unsupported regions
   - Buttressing for overhangs
   - Anchor points for macro parts
2. Generate skeleton candidates from legal universe (structural_beam tagged parts)
3. Place skeleton using greedy or local MILP:
   - Ensure connectivity to base
   - Ensure macro parts are anchored
   - Ensure layer locking at critical z-boundaries
4. Freeze skeleton placements

**Structural mode enforcement**:
- `brick_only`: Only standard bricks/plates for skeleton. Rely on seam staggering, overlap, thickness, buttressing.
- `standard_enhanced`: Allow brackets, hinges, modified parts if not excluded.
- `full`: Allow Technic beams, connectors, pins, axles if not excluded.

### 17.7 Pass 6: Standard Volumetric Packing (Master Solve)

**Input**: FeatureVoxelGrid, LegalUniverse, Macro+Skeleton placements (frozen), RegionLabels
**Output**: Complete placement arrangement

**Steps**:
1. Generate candidate placements for remaining unfilled voxels (§9)
   - Respect frozen macro/skeleton volumes
   - Respect region labels (shell parts for SHELL, fill parts for CORE, etc.)
2. Build conflict graph (§9.5)
3. Solve master MILP / set cover (§10)
   - Or use column generation if candidate pool too large (§11)
4. Apply structural feedback loop (§13)
5. Apply LNS improvement (§15)

**Fallback**: If MILP is too slow, fall back to enhanced greedy:
1. Sort candidates by score/volume ratio
2. Greedy largest-first with backtracking
3. Local CP-SAT repair on bad regions

### 17.8 Pass 7: Surface Refinement & SNOT Pass

**Input**: Current placement arrangement, FeatureVoxelGrid, LegalUniverse
**Output**: Improved arrangement with better surface quality

**Steps**:
1. Identify visible surface voxels with poor normal agreement
2. For each problem surface region:
   a. Generate slope/wedge/curve candidates
   b. If SNOT allowed: generate bracket + side-facing candidates
   c. Local CP-SAT: replace current placements with better surface parts
3. Apply tile placement on top surfaces where appropriate
4. Re-check structural validity after surface changes

### 17.9 Pass 8: Buildability Validation & Repair

**Input**: Final placement arrangement, LegalUniverse
**Output**: Validated arrangement with valid build sequence

**Steps**:
1. Run instruction decomposition (existing `decompose.py` with frontier-based algorithm)
2. Check per-step:
   - Single connected added island
   - Each part physically insertable
   - Temporary stability
   - No trapped placements
3. If issues found, apply tiered repair:
   - **Tier 1**: Reorder steps
   - **Tier 2**: Local part swap / add hidden anchor (within legal universe)
   - **Tier 3**: Neighborhood re-solve with CP-SAT (§14) including build-order constraints
   - **Tier 4**: Global regeneration with returned hard constraints (kick back to Pass 6)

---

## 18. INSTRUCTION & BUILDABILITY INTEGRATION

### 18.1 Build Order as a Constraint

The instruction/buildability system (existing `decompose.py`) should be integrated into the optimization loop, not just run post-hoc.

**Key constraint**: For each step k, the set of newly added parts T_k must satisfy:

1. **Single island**: The induced attachment graph on T_k is connected
2. **Insertion feasibility**: For each part p ∈ T_k, there exists a collision-free insertion path
3. **Temporary stability**: The partial build after step k is connected and supported
4. **No trapped placements**: A part cannot be in step k if all insertion directions are blocked

### 18.2 Integration with Existing decompose.py

The existing frontier-based decomposition (`decompose.py`, 1187 lines) already implements:
- `_build_stud_graph()`: Stud connectivity graph
- `_build_face_adjacency_graph()`: Face adjacency
- `_build_steps_from_frontier()`: BFS frontier construction
- `_validate_and_repair()`: Tiered repair (split → connector → force-place)
- `UnbuildableInstructionsError`: Structured diagnostics

**Required changes**:
1. Accept `legal_universe` parameter so repair cannot use excluded parts
2. Return structured feedback when repair fails (for Tier 4 kick-back)
3. Accept pre-computed attachment graph from the optimization pipeline

### 18.3 Instruction-Aware Placement Scoring

Add an instruction complexity proxy to each candidate placement:

```python
def compute_instruction_penalty(cp: CandidatePlacement,
                                 attachment_graph: nx.Graph,
                                 placed_so_far: set[int]) -> float:
    """Estimate how much this placement complicates instructions.

    High penalty for:
    - Placements deep inside the model (hard to insert later)
    - Placements with no stud connection to anything placed
    - Placements that create isolated islands
    - Placements that block future insertions
    """
    # Accessibility penalty
    acc_penalty = 1.0 - cp.part_accessibility  # from feature grid

    # Connection penalty: 0 if connected to placed, 1 if isolated
    neighbors = set(attachment_graph.neighbors(cp.index))
    connected_to_placed = bool(neighbors & placed_so_far)
    conn_penalty = 0.0 if connected_to_placed else 1.0

    return 0.3 * acc_penalty + 0.7 * conn_penalty
```

---

## 19. DATA SCHEMAS

### 19.1 Compiled Catalog Format

```python
@dataclass
class CompiledCatalog:
    """Pre-compiled catalog with all parts and spatial indices."""
    parts: dict[str, PartDef]           # id → PartDef
    by_category: dict[int, list[str]]   # category_id → list of part ids
    by_capability: dict[str, list[str]] # capability_tag → list of part ids
    by_size: dict[tuple, list[str]]     # (w, d, h) → list of part ids
    colors: dict[int, str]              # color_id → color_name
    color_rgb: dict[int, tuple[int,int,int]]  # color_id → (R, G, B)
    version: str
    build_date: str
    source_categories: list[int]        # which categories were ingested
```

### 19.2 Solver State

```python
@dataclass
class SolverState:
    """Complete state of the optimization solver."""
    # Input
    feature_grid: FeatureVoxelGrid
    hierarchy: VoxelHierarchy
    region_labels: np.ndarray
    legal_universe: LegalUniverse
    mode: SolverMode

    # Primitive analysis
    primitives: list[PrimitiveFit]

    # Candidate pool
    candidates: list[CandidatePlacement]
    conflict_graph: ConflictGraph
    attachment_graph: nx.Graph
    spatial_index: SpatialIndex

    # Solution
    selected: list[CandidatePlacement]
    frozen_macro: list[CandidatePlacement]
    frozen_skeleton: list[CandidatePlacement]

    # Feedback
    structural_cuts: list[Constraint]
    buildability_cuts: list[Constraint]

    # Metrics
    objective_value: float
    objective_breakdown: dict[str, float]
    pareto_frontier: list[SolverState] | None
```

### 19.3 Backward Compatibility

The new system must still produce `list[Placement]` for the existing export and instruction pipelines. Conversion:

```python
def to_legacy_placements(selected: list[CandidatePlacement]) -> list[Placement]:
    """Convert new-style placements to legacy Placement dataclass."""
    return [
        Placement(
            part_id=cp.part.id,
            x=cp.translation[0],
            y=cp.translation[1],
            z=cp.translation[2],
            rotation=cp.orientation,
            color_id=cp.color_id,
        )
        for cp in selected
    ]
```

---

## 20. MODULE MAP & FILE LAYOUT

### 20.1 New Module Structure

```
rubric/
├── catalog/
│   ├── catalog.py              # EXISTING — PartDef (extended), Catalog, load_catalog()
│   ├── ingest.py               # NEW — BrickLink CSV → CompiledCatalog pipeline
│   ├── universe.py             # NEW — LegalUniverse compiler, SolverMode
│   ├── capabilities.py         # NEW — Capability computation from category + geometry
│   ├── scoring.py              # NEW — Part scoring (structural, surface, rarity, etc.)
│   └── __init__.py
├── grid/
│   ├── voxelizer.py            # EXISTING — voxelize()
│   ├── sdf_voxelizer.py        # EXISTING
│   ├── floodfill_voxelizer.py  # EXISTING
│   ├── feature_grid.py         # NEW — FeatureVoxelGrid, compute_sdf/boundary/normals/etc.
│   ├── hierarchy.py            # NEW — VoxelHierarchy, multiresolution construction
│   ├── grid.py                 # EXISTING
│   └── __init__.py
├── analysis/
│   ├── features.py             # EXISTING
│   ├── metrics.py              # EXISTING
│   ├── resolution.py           # EXISTING — extend with macro-aware scale search
│   ├── relief.py               # EXISTING
│   ├── region_labeling.py      # NEW — MRF segmentation, RegionLabel
│   ├── primitives.py           # NEW — Cuboid decomposition, primitive fitting
│   ├── symmetry.py             # NEW — Symmetry detection
│   └── __init__.py
├── solver/                     # NEW — Core optimization engine
│   ├── candidates.py           # NEW — Candidate generation, pruning
│   ├── conflict_graph.py       # NEW — Conflict/attachment graphs, spatial index
│   ├── master.py               # NEW — Master MILP/set-cover solver
│   ├── column_gen.py           # NEW — Column generation / pricing
│   ├── fft_scoring.py          # NEW — FFT-based translation scoring
│   ├── local_repair.py         # NEW — CP-SAT local exact repair
│   ├── lns.py                  # NEW — Large Neighborhood Search
│   ├── scale_search.py         # NEW — Scale search (fixed/range/macro-aware)
│   ├── objective.py            # NEW — Objective function computation
│   ├── state.py                # NEW — SolverState dataclass
│   └── __init__.py
├── build/
│   ├── buildability.py         # EXISTING — extend with legal_universe parameter
│   ├── structural.py           # NEW — Structural checks + feedback cuts
│   └── __init__.py
├── pack/
│   ├── pack_1x1.py             # EXISTING — legacy fallback
│   ├── pack_general.py         # EXISTING — legacy fallback
│   ├── pack_multipass_v2.py    # EXISTING — legacy fallback
│   ├── placement_grid.py       # EXISTING
│   ├── pipeline.py             # NEW — New pass pipeline orchestrator
│   ├── pass_macro.py           # NEW — Pass 4: Macro candidate + placement
│   ├── pass_skeleton.py        # NEW — Pass 5: Structural skeleton
│   ├── pass_surface.py         # NEW — Pass 7: Surface refinement + SNOT
│   ├── phase*.py               # EXISTING — legacy phases
│   └── __init__.py
├── instructions/               # EXISTING — extend decompose.py
│   └── ...
├── io/                         # EXISTING
│   └── ...
├── color/                      # EXISTING
│   └── ...
├── export/                     # EXISTING
│   └── ...
├── render/                     # EXISTING
│   └── ...
├── cli.py                      # EXISTING — extend with new flags
└── __init__.py
```

### 20.2 New CLI Flags

```
--mode {sculpture,vehicle,architecture,mechanical,display}
--allow-technic / --no-technic
--allow-snot / --no-snot
--allow-side-studs / --no-side-studs
--allow-modified / --no-modified
--allow-macro-shells / --no-macro-shells
--structural-mode {brick_only,standard_enhanced,full}
--scale-mode {fixed,range,macro_aware}
--scale-min N
--scale-max N
--max-cost DOLLARS
--max-rarity FLOAT
--solver-time-limit SECONDS
--exclude-categories ID,ID,...
--exclude-tags TAG,TAG,...
--catalog-path PATH  (path to compiled catalog)
--legacy-packer      (use old multipass_v2 pipeline)
```

---

## 21. TEST PLAN

### 21.1 Unit Tests by Module

| Module | Test File | Key Tests |
|--------|----------|-----------|
| catalog/ingest.py | test_ingest.py | CSV parsing, LDraw lookup, capability computation, compiled catalog I/O |
| catalog/universe.py | test_universe.py | Mode filtering, tag exclusion, Technic/SNOT gating |
| catalog/capabilities.py | test_capabilities.py | Capability derivation from category + geometry |
| grid/feature_grid.py | test_feature_grid.py | SDF computation, boundary detection, normal estimation, curvature, thickness |
| grid/hierarchy.py | test_hierarchy.py | Multiresolution construction, level consistency |
| analysis/region_labeling.py | test_region_labeling.py | MRF labeling, rule-based fallback, label consistency |
| analysis/primitives.py | test_primitives.py | Cuboid extraction, wedge fitting, primitive coverage |
| analysis/symmetry.py | test_symmetry.py | Bilateral symmetry detection, confidence scoring |
| solver/candidates.py | test_candidates.py | Candidate generation, pruning, coverage scoring |
| solver/conflict_graph.py | test_conflict_graph.py | Conflict detection, attachment graph, spatial index |
| solver/master.py | test_master.py | MILP formulation, overlap constraints, coverage, solution quality |
| solver/column_gen.py | test_column_gen.py | Pricing subproblem, reduced cost, convergence |
| solver/fft_scoring.py | test_fft_scoring.py | FFT correlation correctness, speed vs naive |
| solver/local_repair.py | test_local_repair.py | CP-SAT repair, constraint satisfaction, legal universe respect |
| solver/lns.py | test_lns.py | Destroy/repair cycle, objective improvement |
| solver/scale_search.py | test_scale_search.py | Resonant scale computation, Pareto frontier |
| solver/objective.py | test_objective.py | Each objective term computation, weighting |
| build/structural.py | test_structural.py | Connectivity check, anchor paths, cantilever risk, feedback cuts |
| pack/pipeline.py | test_pipeline.py | End-to-end new pipeline, pass ordering |
| pack/pass_macro.py | test_pass_macro.py | Macro placement, FFT screening, style penalty |
| pack/pass_skeleton.py | test_pass_skeleton.py | Skeleton planning, mode enforcement |
| pack/pass_surface.py | test_pass_surface.py | Surface refinement, SNOT respect |

### 21.2 Integration Tests

| Test | Description |
|------|-------------|
| test_cube_new_pipeline | 3×3×3 cube through full new pipeline |
| test_sphere_new_pipeline | Sphere with slopes/curves through new pipeline |
| test_elephant_new_pipeline | Baby elephant model end-to-end |
| test_macro_hull | Model where boat hull part is beneficial |
| test_technic_excluded | Verify Technic parts never appear when excluded |
| test_snot_excluded | Verify SNOT parts never appear when excluded |
| test_scale_range | Range solve returns multiple Pareto-optimal scales |
| test_structural_feedback | Verify feedback cuts fix structural issues |
| test_lns_improvement | Verify LNS improves objective over initial solution |
| test_backward_compat | Verify legacy pipeline still works unchanged |
| test_legal_universe_respected | Repair never introduces excluded parts |

### 21.3 Performance Tests

| Test | Target |
|------|--------|
| Candidate generation (40-stud model, 200 parts) | < 60s |
| FFT scoring (one large part, 50³ grid) | < 1s |
| Master MILP (50K candidates, 20K voxels) | < 300s |
| Local CP-SAT repair (500 candidates, 2K voxels) | < 30s |
| Full pipeline (40-stud model) | < 600s |
| Column generation (10 iterations) | < 120s |

---

## 22. IMPLEMENTATION PHASES

### Phase 1: Foundation (Weeks 1–3)

**Goal**: Part capability schema + ingestion + feature-rich voxels

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 1.1 Extend PartDef with full schema | catalog/catalog.py | 2d | None |
| 1.2 Build BrickLink CSV ingestion pipeline | catalog/ingest.py | 3d | 1.1 |
| 1.3 LDraw geometry extraction + voxelization | catalog/ingest.py | 3d | 1.1 |
| 1.4 Capability computation | catalog/capabilities.py | 2d | 1.2, 1.3 |
| 1.5 Part scoring | catalog/scoring.py | 1d | 1.4 |
| 1.6 Legal universe compiler | catalog/universe.py | 2d | 1.4 |
| 1.7 Feature-rich voxel grid | grid/feature_grid.py | 2d | None |
| 1.8 SDF, boundary, normals, curvature, thickness | grid/feature_grid.py | 2d | 1.7 |
| 1.9 Multiresolution hierarchy | grid/hierarchy.py | 1d | 1.7 |
| 1.10 Unit tests for all above | tests/ | 2d | All above |

**Deliverable**: Can ingest BrickLink categories, compute capabilities, build feature grids. Existing pipeline still works.

### Phase 2: Analysis & Region Labeling (Weeks 4–5)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 2.1 Symmetry detection | analysis/symmetry.py | 2d | Phase 1 |
| 2.2 Region labeling (rule-based first) | analysis/region_labeling.py | 2d | Phase 1 |
| 2.3 MRF labeling (alpha-expansion) | analysis/region_labeling.py | 3d | 2.2 |
| 2.4 Cuboid decomposition | analysis/primitives.py | 3d | Phase 1 |
| 2.5 Primitive fitting (wedge, cylinder) | analysis/primitives.py | 2d | 2.4 |
| 2.6 Unit tests | tests/ | 2d | All above |

**Deliverable**: Can analyze voxel grid into regions, detect symmetry, fit primitives.

### Phase 3: Candidate Engine & Conflict Graph (Weeks 6–7)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 3.1 Candidate placement generation | solver/candidates.py | 3d | Phase 1, 2 |
| 3.2 3D prefix sum for fast overlap | solver/candidates.py | 1d | 3.1 |
| 3.3 Conflict graph | solver/conflict_graph.py | 2d | 3.1 |
| 3.4 Attachment graph | solver/conflict_graph.py | 2d | 3.1 |
| 3.5 Spatial index | solver/conflict_graph.py | 1d | 3.1 |
| 3.6 FFT-based translation scoring | solver/fft_scoring.py | 2d | 3.1 |
| 3.7 Unit tests | tests/ | 2d | All above |

**Deliverable**: Can generate, score, and index candidate placements with FFT acceleration.

### Phase 4: Master Solver (Weeks 8–10)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 4.1 Objective function implementation | solver/objective.py | 2d | Phase 3 |
| 4.2 MILP formulation (overlap, coverage, inventory) | solver/master.py | 3d | 4.1 |
| 4.3 Symmetry tie constraints | solver/master.py | 1d | 4.2, Phase 2 |
| 4.4 Warm start from greedy solution | solver/master.py | 1d | 4.2 |
| 4.5 Column generation framework | solver/column_gen.py | 4d | 4.2, Phase 3.6 |
| 4.6 Pricing subproblem with FFT | solver/column_gen.py | 2d | 4.5 |
| 4.7 LP relaxation + rounding heuristic | solver/master.py | 2d | 4.2 |
| 4.8 Integration tests (cube, sphere) | tests/ | 2d | All above |

**Deliverable**: Working master solver that can optimize placement over candidate pool. Column generation handles large part universes without memory explosion.

### Phase 5: Structural Feedback (Weeks 11–12)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 5.1 Global connectivity check | build/structural.py | 2d | Phase 3.4 |
| 5.2 Anchor path check | build/structural.py | 2d | 5.1 |
| 5.3 Cantilever / unsupported span detection | build/structural.py | 2d | Phase 1 |
| 5.4 Seam staggering check | build/structural.py | 2d | Phase 4 |
| 5.5 Feedback cut generation (bridge, support, seam lock, forbidden combo) | build/structural.py | 3d | 5.1–5.4 |
| 5.6 Alternating geometry↔structure loop | solver/master.py | 2d | 5.5, Phase 4 |
| 5.7 Integration tests | tests/ | 2d | All above |

**Deliverable**: Structural checks return machine-readable cuts. Master solver iterates with structural subproblem until valid or iteration limit reached.

### Phase 6: Local Repair + LNS (Weeks 13–15)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 6.1 Neighborhood selection strategies | solver/lns.py | 2d | Phase 4 |
| 6.2 CP-SAT local repair engine | solver/local_repair.py | 4d | Phase 3, 5 |
| 6.3 Structural constraint encoding in CP-SAT | solver/local_repair.py | 2d | 6.2, Phase 5 |
| 6.4 Single-island buildability constraint in CP-SAT | solver/local_repair.py | 2d | 6.2 |
| 6.5 LNS destroy strategies (worst fidelity, cost, structure, random, ugly) | solver/lns.py | 2d | 6.1 |
| 6.6 Adaptive strategy selection | solver/lns.py | 1d | 6.5 |
| 6.7 LNS main loop with acceptance criterion | solver/lns.py | 2d | 6.5, 6.2 |
| 6.8 Integration tests (verify improvement, legal universe respect) | tests/ | 2d | All above |

**Deliverable**: Local exact repair fixes bad neighborhoods. LNS iteratively improves global solution. All repairs respect legal universe.

### Phase 7: Scale Search & Macro Passes (Weeks 16–18)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 7.1 Candidate scale generation (fixed, range, macro-aware) | solver/scale_search.py | 2d | Phase 2.4 |
| 7.2 Resonant scale computation from primitive fits | solver/scale_search.py | 2d | 7.1 |
| 7.3 Coarse evaluation at each scale | solver/scale_search.py | 2d | 7.1, Phase 4 |
| 7.4 Pareto frontier maintenance | solver/scale_search.py | 1d | 7.3 |
| 7.5 Macro candidate generation with FFT screening | pack/pass_macro.py | 3d | Phase 3.6 |
| 7.6 Macro selection solver (beam search / small ILP) | pack/pass_macro.py | 3d | 7.5 |
| 7.7 Skeleton planning pass | pack/pass_skeleton.py | 3d | Phase 5 |
| 7.8 Surface refinement pass | pack/pass_surface.py | 3d | Phase 6 |
| 7.9 Integration tests | tests/ | 2d | All above |

**Deliverable**: Scale search finds optimal scales. Macro parts placed before fill. Skeleton ensures structural integrity. Surface pass improves silhouette.

### Phase 8: Pipeline Integration (Weeks 19–21)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 8.1 New pipeline orchestrator | pack/pipeline.py | 3d | All phases |
| 8.2 CLI extension with new flags | cli.py | 2d | 8.1 |
| 8.3 Backward compatibility (legacy packer still works) | pack/pipeline.py | 1d | 8.1 |
| 8.4 Instruction integration (legal universe in decompose.py) | instructions/decompose.py | 2d | Phase 6 |
| 8.5 Export compatibility (new placements → legacy Placement → LDraw) | export/ldraw.py | 1d | 8.1 |
| 8.6 End-to-end integration tests (cube, sphere, elephant, cargo ship) | tests/ | 3d | All above |
| 8.7 Performance benchmarking | tests/ | 2d | All above |
| 8.8 Documentation | README.md, docstrings | 2d | All above |

**Deliverable**: Complete working system. New pipeline accessible via CLI. Legacy pipeline preserved as fallback.

### Phase 9: Polish & Optimization (Weeks 22–24)

| Task | Module | Effort | Dependencies |
|------|--------|--------|-------------|
| 9.1 Performance profiling and bottleneck elimination | All | 3d | Phase 8 |
| 9.2 Candidate pruning tuning | solver/candidates.py | 2d | Phase 8 |
| 9.3 Objective weight tuning | solver/objective.py | 2d | Phase 8 |
| 9.4 Style penalty calibration | catalog/scoring.py | 2d | Phase 8 |
| 9.5 Additional model testing (10+ models) | tests/ | 3d | Phase 8 |
| 9.6 Error handling and graceful degradation | All | 2d | Phase 8 |
| 9.7 Compiled catalog caching and versioning | catalog/ingest.py | 1d | Phase 1 |

**Deliverable**: Production-quality system with tuned parameters and broad model coverage.

### Implementation Summary

| Phase | Weeks | Core Deliverable |
|-------|-------|-----------------|
| 1. Foundation | 1–3 | Part schema + ingestion + feature voxels |
| 2. Analysis | 4–5 | Region labeling + primitives + symmetry |
| 3. Candidates | 6–7 | Candidate engine + conflict graph + FFT |
| 4. Master Solver | 8–10 | MILP/set-cover + column generation |
| 5. Structural | 11–12 | Feedback cuts + alternating loop |
| 6. Local Repair | 13–15 | CP-SAT repair + LNS |
| 7. Scale & Macro | 16–18 | Scale search + macro/skeleton/surface passes |
| 8. Integration | 19–21 | Pipeline orchestrator + CLI + tests |
| 9. Polish | 22–24 | Performance + tuning + broad testing |

**Total estimated effort**: ~24 weeks (1 engineer), ~12 weeks (2 engineers parallel on independent phases).

---

## 23. APPENDIX A: MATHEMATICAL REFERENCE

### A.1 Set Cover / Set Partitioning

**Set Cover**: Given a universe U and a collection S of subsets of U, find the minimum-cost subcollection that covers every element of U.

```
minimize  Σ_j c_j · x_j
subject to:
    Σ_{j: i ∈ S_j} x_j ≥ 1    ∀ i ∈ U
    x_j ∈ {0, 1}               ∀ j
```

**Set Partitioning**: Same but with equality (each element covered exactly once):

```
    Σ_{j: i ∈ S_j} x_j = 1    ∀ i ∈ U
```

**Set Packing**: Each element covered at most once:

```
    Σ_{j: i ∈ S_j} x_j ≤ 1    ∀ i ∈ U
```

**Rubric uses a hybrid**: required voxels get ≥ 1 (covering), all voxels get ≤ 1 (packing for no-overlap), and the objective penalizes both uncovered and overcovered voxels.

**Complexity**: NP-hard. Greedy approximation gives O(ln n) ratio for set cover. LP relaxation + rounding gives better practical results. Branch-and-bound / branch-and-price give exact solutions for moderate sizes.

### A.2 Column Generation

**Restricted Master Problem (RMP)**: LP relaxation of the master over a subset of columns P' ⊂ P.

**Dual prices**: From the LP optimal solution, obtain shadow prices π for each constraint.

**Reduced cost** of a column (candidate placement) p:

```
c̄_p = c_p - Σ_{i: i ∈ S_p} π_i
```

where c_p is the direct cost of placement p and π_i is the dual price of the coverage/overlap constraint for voxel i.

**Pricing subproblem**: Find the column with most negative reduced cost:

```
min_{p ∈ P \ P'} c̄_p
```

If min c̄_p ≥ 0, the current LP solution is optimal over the full implicit column set.

**Convergence guarantee**: Column generation converges to the LP optimum in a finite number of iterations (since P is finite). In practice, convergence is fast because most columns have positive reduced cost.

**Branch-and-price**: Combine column generation with branch-and-bound for integer solutions. At each B&B node, solve the LP via column generation. Branch on fractional variables.

### A.3 Benders Decomposition

**Classical Benders**: For problems of the form:

```
min  c^T x + f(y)
s.t. Ax + By ≥ b
     x ∈ X, y ∈ Y
```

Decompose into:
- **Master**: chooses x, receives cuts from subproblem
- **Subproblem**: given fixed x*, optimizes over y

If the subproblem is infeasible for x*, it returns a **feasibility cut**:
```
α^T x ≥ β
```
that eliminates x* and similar infeasible masters.

If feasible but suboptimal, it returns an **optimality cut**:
```
f(y*) ≤ θ  (new upper bound)
```

**For Rubric**: The master chooses placements (x), the structural subproblem checks feasibility (y = structural variables). Infeasibility returns cuts like "region R needs at least one bridge placement."

**Generalized Benders (Geoffrion 1972)**: Extends to nonlinear subproblems. The subproblem can be any optimization problem; it returns supporting hyperplanes or feasibility cuts.

**Logic-Based Benders (Hooker & Ottosson 2003)**: The subproblem can be a constraint program, returning inference-based cuts. This is most relevant for Rubric because the structural/buildability subproblem involves graph connectivity and ordering constraints that are naturally expressed in constraint programming.

### A.4 Cross-Correlation via FFT

**Discrete cross-correlation** of A and B:

```
C(t) = Σ_u A(u) · B(u + t)
```

**Cross-correlation theorem**:

```
C = F⁻¹(F(A)* · F(B))
```

where F is the DFT, F⁻¹ is the inverse DFT, and * is complex conjugate.

**3D DFT** of a grid A[X, Y, Z]:

```
Â(k_x, k_y, k_z) = Σ_{x,y,z} A(x,y,z) · exp(-2πi(k_x·x/X + k_y·y/Y + k_z·z/Z))
```

**Complexity**: O(N³ log N³) = O(N³ · 3 log N) for 3D FFT on an N³ grid, compared to O(N⁶) for naive correlation. For N=50, this is ~10⁶ vs ~10¹⁰.

**Implementation**: Use `numpy.fft.fftn` and `numpy.fft.ifftn`. For real-valued inputs, use `numpy.fft.rfftn` for ~2× speedup.

### A.5 MRF Energy Minimization

**Markov Random Field** on a graph G = (V, E):

```
E(y) = Σ_{v ∈ V} ψ_v(y_v) + Σ_{(u,v) ∈ E} ψ_uv(y_u, y_v)
```

**Potts model**: ψ_uv(y_u, y_v) = λ · 𝟙[y_u ≠ y_v]

**Contrast-sensitive Potts**: ψ_uv(y_u, y_v) = λ · exp(-β|d_u - d_v|) · 𝟙[y_u ≠ y_v]

**Alpha-expansion algorithm** (Boykov, Veksler, Zabih 2001):
- For each label α, construct a binary subproblem: for each variable, keep current label or switch to α
- Solve binary subproblem via graph cut (max-flow/min-cut)
- Iterate over all labels until no improvement
- **Guarantee**: within factor 2 of optimal for metric pairwise costs

**Graph cut for binary subproblem**:
- Construct s-t graph where:
  - Source s represents "switch to α"
  - Sink t represents "keep current label"
  - s→v edge: cost of keeping current label
  - v→t edge: cost of switching to α
  - u→v edge: cost of label disagreement
- Min-cut gives optimal binary assignment
- **Complexity**: O(|V| · |E|) per max-flow (Boykov-Kolmogorov algorithm)

### A.6 Signed Distance Field (SDF)

For a voxel set V ⊂ Z³ with boundary ∂V:

```
d(v) = -min_{u ∈ ∂V} ||v - u||₂   if v ∈ V  (negative inside)
     = +min_{u ∈ ∂V} ||v - u||₂   if v ∉ V  (positive outside)
```

**Properties**:
- |∇d| = 1 everywhere (eikonal equation, approximately)
- ∇d at the boundary = outward surface normal
- ∇²d ≈ 2H (mean curvature, at the zero level set when |∇d| ≈ 1)

**Computation**: `scipy.ndimage.distance_transform_edt` computes the Euclidean distance transform in O(N³) using the Saito-Toriwaki algorithm.

### A.7 Curvature from SDF

**Mean curvature** H at a point on the surface d(x) = 0:

```
H = ∇ · (∇d / |∇d|)
  = (1/|∇d|) · (∇²d - (∇d)ᵀ · Hess(d) · ∇d / |∇d|²)
```

**Discrete approximation**: For voxels near the zero level set where |∇d| ≈ 1:

```
H ≈ ∇²d / 2
```

where ∇²d is the discrete Laplacian:

```
∇²d(x,y,z) = d(x+1,y,z) + d(x-1,y,z) + d(x,y+1,z) + d(x,y-1,z)
            + d(x,y,z+1) + d(x,y,z-1) - 6·d(x,y,z)
```

**Gaussian curvature** K can be computed from the Hessian of d:

```
K = (d_xx·d_yy - d_xy²)(d_z)² + (d_xx·d_zz - d_xz²)(d_y)² + (d_yy·d_zz - d_yz²)(d_x)²
  + 2[d_x·d_y·(d_xz·d_yz - d_xy·d_zz) + d_x·d_z·(d_xy·d_yz - d_xz·d_yy)
     + d_y·d_z·(d_xy·d_xz - d_yz·d_xx)]
  all divided by |∇d|⁴
```

For practical Rubric use, mean curvature magnitude |H| is sufficient as a cornerness/saliency proxy.

### A.8 Euclidean Distance Transform

**Problem**: For each voxel in a binary grid, compute the distance to the nearest foreground (or background) voxel.

**Algorithm** (Saito-Toriwaki, as used by scipy):
1. Process each axis independently
2. For each axis, compute 1D distance transform along that axis
3. Combine using the Pythagorean theorem

**Complexity**: O(N³) for an N³ grid — linear in the number of voxels.

**Mathematical definition**:

```
EDT(v) = min_{u: O(u)=1} ||v - u||₂
```

where O is the binary occupancy grid.

### A.9 3D Prefix Sum (Integral Image)

**Definition**: For a 3D array A[X, Y, Z]:

```
P(x, y, z) = Σ_{i≤x, j≤y, k≤z} A(i, j, k)
```

**Box sum query** for box [x₁, x₂] × [y₁, y₂] × [z₁, z₂]:

```
BoxSum = P(x₂,y₂,z₂) - P(x₁-1,y₂,z₂) - P(x₂,y₁-1,z₂) - P(x₂,y₂,z₁-1)
       + P(x₁-1,y₁-1,z₂) + P(x₁-1,y₂,z₁-1) + P(x₂,y₁-1,z₁-1)
       - P(x₁-1,y₁-1,z₁-1)
```

This is the 3D inclusion-exclusion formula. Each query is O(1) after O(N³) precomputation.

**Use in Rubric**: Fast overlap counting for candidate placement screening. Instead of iterating over all voxels in a part mask, compute the overlap with the target occupancy in O(1) per translation using the prefix sum of the occupancy grid.

### A.10 Max-Flow / Min-Cut

**Problem**: Given a directed graph G = (V, E) with source s, sink t, and capacity c(u,v) on each edge, find the maximum flow from s to t.

**Max-flow min-cut theorem** (Ford-Fulkerson): The maximum flow equals the minimum cut capacity.

**Boykov-Kolmogorov algorithm** (used for graph cuts in vision):
- Augmenting path algorithm optimized for grid-like graphs
- Maintains two search trees rooted at s and t
- Finds augmenting paths by growing trees until they meet
- **Complexity**: O(|V| · |E| · C) where C is related to the number of augmenting paths

**Use in Rubric**: Solving the binary subproblems in alpha-expansion MRF minimization.

### A.11 Principal Component Analysis (PCA) for Symmetry

**Given**: N occupied voxel coordinates {v₁, ..., v_N} ∈ R³

**Centroid**: μ = (1/N) Σᵢ vᵢ

**Covariance matrix**: C = (1/N) Σᵢ (vᵢ - μ)(vᵢ - μ)ᵀ ∈ R³ˣ³

**Eigendecomposition**: C = QΛQᵀ where Q = [q₁, q₂, q₃] are orthonormal eigenvectors and Λ = diag(λ₁, λ₂, λ₃) with λ₁ ≤ λ₂ ≤ λ₃.

**Symmetry test**: For each eigenvector qᵢ as a candidate symmetry plane normal, reflect all points:

```
v' = v - 2(v · qᵢ)qᵢ
```

Symmetry confidence = fraction of reflected points that land on occupied voxels (within rounding tolerance).

### A.12 Perceptual Color Distance

**CIEDE2000** (simplified): Given two colors in CIELAB space (L₁,a₁,b₁) and (L₂,a₂,b₂):

```
ΔE₀₀ = √((ΔL'/(k_L·S_L))² + (ΔC'/(k_C·S_C))² + (ΔH'/(k_H·S_H))² + R_T·(ΔC'/(k_C·S_C))·(ΔH'/(k_H·S_H)))
```

where ΔL', ΔC', ΔH' are lightness, chroma, and hue differences with various corrections, S_L, S_C, S_H are weighting functions, and R_T is a rotation term for the blue region.

**Rubric's current approach** (in `quantize.py`): Uses LCH (Lightness, Chroma, Hue) with custom perceptual scoring. The existing `_perceptual_color_score` function handles gray detection and hue wrapping. This should be preserved and extended to the new pipeline.

### A.13 Submodular Coverage Approximation

A set function f: 2^S → R is **submodular** if for all A ⊆ B ⊆ S and e ∉ B:

```
f(A ∪ {e}) - f(A) ≥ f(B ∪ {e}) - f(B)
```

(diminishing returns property)

**Weighted coverage** is submodular: the marginal value of adding a new placement decreases as more voxels are already covered.

**Greedy algorithm** for submodular maximization under cardinality constraint: repeatedly add the element with highest marginal gain. Achieves (1 - 1/e) ≈ 0.632 approximation ratio.

**Use in Rubric**: Macro-part selection (Pass 4) can be viewed as submodular coverage — each macro part covers a set of voxels with diminishing returns. The greedy approximation gives a near-optimal selection before exact local repair.

---

## 24. APPENDIX B: FULL CATEGORY CLASSIFICATION TABLE

Below is the complete classification of all ~200 BrickLink categories found in `utils/brick_data/categories.csv`, organized by solver decision.

### B.1 HARD EXCLUDE (Never Ingest)

| ID | Name | Reason |
|----|------|--------|
| 1 | Antenna | Decorative, fragile (move to Phase 1 P1 if bar-like useful) |
| 45 | Arm | Legacy, non-standard |
| 48 | Belville | Different scale |
| 85 | Homemaker | Legacy incompatible |
| 86 | Animal, Accessory | Decorative only |
| 102 | Scala | Different scale |
| 130 | Baseplate, Road | Specialized terrain |
| 143 | (Other) | Uncategorized noise |
| 152 | Znap | Non-system |
| 153 | Fabuland | Different scale |
| 160 | Sticker Sheet | Not a brick |
| 161 | Plastic | Packaging |
| 167 | DUPLO | Different scale |
| 175 | Food & Drink | Decorative only |
| 184 | Animal, Dinosaur | Specialized organic |
| 225 | Riding Cycle | Specialized |
| 229 | Rubber Band & Belt | Non-rigid |
| 231 | String & Net | Non-rigid |
| 234 | Foam | Not a brick |
| 235 | BIONICLE, Kanohi Mask | Non-system |
| 237 | Monorail | Specialized |
| 242 | Technic, Figure Accessory | Figure only |
| 243 | Baseplate, Raised | Specialized terrain |
| 246 | Paper | Not a brick |
| 273 | BIONICLE | Non-system |
| 294 | Primo | Different scale |
| 379 | Roof | Specialized (consider Phase 2 for architecture) |
| 394 | Minitalia | Different scale |
| 411 | Electric, Battery Box | Electronics |
| 412 | Belville, Figure Accessory | Different scale |
| 413 | Scala, Figure Accessory | Different scale |
| 417 | DUPLO, Brick | Different scale |
| 420 | DUPLO, Animal | Different scale |
| 423 | Classic | Packaging/sets |
| 424 | HO 1:87 Vehicles | Legacy |
| 429 | Jumbo Bricks | Different scale |
| 437 | Explore | Non-standard |
| 439 | Soft Bricks | Non-rigid |
| 440 | DUPLO, Brick, Decorated | Different scale |
| 441 | DUPLO, Train | Different scale |
| 444 | Galidor | Non-system |
| 450 | Track System | Specialized |
| 463 | Electric, Programmable | Electronics |
| 473 | Sports | Non-standard |
| 487 | DUPLO, Plate | Different scale |
| 488 | DUPLO, Vehicle | Different scale |
| 490 | Clikits | Non-system |
| 504 | Motor, Non-Electric | Mechanics |
| 506 | DUPLO, Brick, Promotional | Different scale |
| 514 | Throwing Disk | Non-standard |
| 524 | DUPLO, Toolo | Different scale |
| 537 | Quatro | Different scale |
| 538 | DUPLO, Tile, Decorated | Different scale |
| 575 | Clikits, Icon | Non-system |
| 582 | Stickered Assembly | Not a brick |
| 585 | DUPLO, Figure Wear & Utensil | Different scale |
| 600 | Town Plan | Legacy |
| 639 | DUPLO, Boat | Different scale |
| 640 | DUPLO, Aircraft | Different scale |
| 641 | DUPLO, Furniture | Different scale |
| 646 | Electronics | Electronics |
| 707 | DUPLO, Doll | Different scale |
| 727 | Modulex | Different scale |
| 728 | Modulex, Tile, Decorated | Different scale |
| 729 | Modulex, Brick | Different scale |
| 730 | Modulex, Window | Different scale |
| 735 | Electric, Wire & Connector | Electronics |
| 749 | Hero Factory | Non-system |
| 771 | Friends | Mostly figure accessories |
| 845 | DUPLO, Cloth | Different scale |
| 846 | DUPLO, Baseplate | Different scale |
| 961 | Special Assembly | Set-specific |
| 978 | Ball | Niche |
| 989 | Ring | Niche |
| 993 | Spring | Mechanics |
| 994 | Energy Effect | Decorative |
| 999 | Slide | Non-standard |
| 1037 | DUPLO, Plant | Different scale |
| 1038 | DUPLO, Food | Different scale |
| 1059 | Clikits, Icon Accent | Non-system |
| 1060 | Cardboard Sleeve | Not a brick |
| 1078 | Felt | Not a brick |
| 1082 | Micro Doll, Body Part | Figure only |
| 1121 | DUPLO, Building | Different scale |
| 1215 | Human Jewelry | Not a brick |
| 1253 | Brick, Braille | Specialized |

**All Decorated variants** (see §4.1 table): ~35 additional categories.

**All Minifigure/Mini Doll categories** (~20 categories): Figure only.

### B.2 PHASE 1: CORE INCLUDE

| ID | Name | Primary Capability Tags |
|----|------|------------------------|
| 5 | Brick | fills_volume, structural_beam |
| 7 | Brick, Modified | fills_volume, snot_anchor, modified_geometry |
| 8 | Brick, Round | fills_volume, surface_smoother |
| 26 | Plate | fills_volume, plate_lock |
| 27 | Plate, Modified | fills_volume, snot_anchor, modified_geometry |
| 28 | Plate, Round | fills_volume, surface_smoother |
| 37 | Tile | surface_smoother |
| 38 | Tile, Modified | surface_smoother, modified_geometry |
| 117 | Tile, Round | surface_smoother |
| 31 | Slope | surface_smoother |
| 438 | Slope, Curved | surface_smoother |
| 32 | Slope, Inverted | surface_smoother, structural_beam |
| 42 | Wedge | surface_smoother |
| 583 | Wedge, Plate | surface_smoother |
| 6 | Arch | surface_smoother, structural_beam |
| 91 | Panel | large_shell, surface_smoother |
| 4 | Bracket | snot_anchor |
| 22 | Hinge | rotational_joint |
| 105 | Support | structural_beam |
| 40 | Turntable | rotational_joint |
| 21 | Cone | surface_smoother |
| 11 | Cylinder | surface_smoother, fills_volume |
| 116 | Dish | surface_smoother |
| 46 | Bar | snot_anchor, structural_beam |
| 135 | Technic, Brick | structural_beam, fills_volume |
| 133 | Technic, Connector | structural_beam |
| 139 | Technic, Pin | structural_beam |
| 134 | Technic, Axle | structural_beam |
| 137 | Technic, Liftarm | structural_beam |

### B.3 PHASE 2: SHELL & SPECIALIZED (Behind Dedicated Passes)

| ID | Name | Gate |
|----|------|------|
| 479 | Cockpit | macro_pass + style_check |
| 115 | Windscreen | macro_pass + style_check |
| 114 | Wing | macro_pass + style_check |
| 131 | Vehicle, Base | macro_pass |
| 3 | Boat | macro_pass + style_check |
| 93 | Aircraft | macro_pass + style_check |
| 77 | Vehicle, Mudguard | vehicle_mode |
| 113 | Window | architecture_mode |
| 81 | Window, Glass & Shutter | architecture_mode |
| 540 | Door, Frame | architecture_mode |
| 12 | Door | architecture_mode |
| 99 | Rock | organic_mode |
| 106 | Tail | macro_pass + style_check |
| 43 | Wheel | vehicle_mode |
| 111 | Wheel, Tire & Tread | vehicle_mode |
| 532 | Wheel & Tire Assembly | vehicle_mode |
| 1027 | Wheel, Accessory | vehicle_mode |
| 72 | Vehicle | vehicle_mode |
| 2 | Baseplate | display_mode |

### B.4 PHASE 3: MECHANICS (Behind `allow_mechanics=True`)

| ID | Name |
|----|------|
| 36 | Technic |
| 136 | Technic, Gear |
| 138 | Technic, Link |
| 140 | Technic, Plate |
| 141 | Technic, Steering |
| 154 | Technic, Panel |
| 542 | Technic, Shock Absorber |
| 638 | Technic, Disk |
| 483 | Technic, Flex Cable |
| 159 | Pneumatic |
| 530 | Hose, Pneumatic 4mm D. |
| 991 | Chain |
| 992 | Projectile Launcher |
| 30 | Propeller |
| 74 | Crane |
| 73 | Conveyor |
| 88 | String Reel / Winch |

### B.5 PHASE 4: ELECTRONICS (Behind `allow_electronics=True`)

| ID | Name |
|----|------|
| 119 | Electric |
| 121 | Electric, Motor |
| 122 | Electric, Train |
| 123 | Electric, Light & Sound |

### B.6 PHASE 5: ORGANIC SALVAGE (Behind `allow_organic_salvage=True`)

| ID | Name |
|----|------|
| 569 | Large Figure Part |
| 147 | Animal, Land |
| 146 | Animal, Air |
| 145 | Animal, Water |
| 148 | Animal, Body Part |
| 10 | Container |
| 25 | Plant |
| 95 | Plant, Tree |
| 162 | Cloth |

### B.7 NICHE / CONDITIONAL

| ID | Name | Condition |
|----|------|-----------|
| 13 | Fence | architecture_mode |
| 76 | Flag | decorative pass only |
| 79 | Garage | exclude |
| 87 | Hose | mechanics_mode |
| 90 | Ladder | architecture_mode |
| 98 | Road Sign | exclude |
| 103 | Stairs | architecture_mode |
| 107 | Tap | exclude |
| 112 | Hook | include with Bar |
| 124 | Train | train_mode |
| 128 | Train, Track | train_mode |
| 522 | Hose, Ribbed 7mm D. | mechanics_mode |
| 527 | Hose, Soft Axle | mechanics_mode |
| 528 | Hose, Rigid 3mm D. | mechanics_mode |
| 529 | Hose, Soft 3mm D. | mechanics_mode |
| 534 | Brick, Promotional | exclude |
| 990 | Human Tool | exclude |
| 1039 | Tile, Promotional | exclude |

---

## 25. APPENDIX C: ALGORITHM PSEUDOCODE REFERENCE

### C.1 Full Pipeline Orchestrator

```
FUNCTION run_pipeline(mesh_path, catalog_path, mode, scale_config):

    # Pass 0: Compile legal universe
    compiled_catalog ← load_compiled_catalog(catalog_path)
    legal_universe ← compile_legal_universe(compiled_catalog, mode)

    # Load mesh
    mesh ← load_mesh(mesh_path)

    # Pass 3: Scale search (if range/macro-aware)
    IF scale_config.mode == "range" OR scale_config.mode == "macro_aware":
        # Quick voxelize at reference scale for primitive analysis
        ref_grid ← voxelize_and_feature(mesh, scale_config.reference_scale)
        primitives ← fit_primitives(ref_grid)
        candidate_scales ← generate_candidate_scales(mesh, primitives, scale_config)

        best_scale ← None
        best_score ← +∞
        FOR s IN candidate_scales:
            grid_s ← voxelize_and_feature(mesh, s)
            score_s ← coarse_evaluate(grid_s, legal_universe, primitives)
            IF score_s < best_score:
                best_score ← score_s
                best_scale ← s

        target_scale ← best_scale
    ELSE:
        target_scale ← scale_config.fixed_studs

    # Pass 1: Full voxelization + feature grid
    mesh_scaled ← center_and_scale(mesh, target_scale)
    feature_grid ← compute_feature_grid(voxelize(mesh_scaled))
    hierarchy ← build_voxel_hierarchy(feature_grid)

    # Pass 2: Region labeling + primitive fitting
    region_labels ← compute_region_labels(feature_grid)  # MRF or rule-based
    primitives ← fit_primitives(feature_grid)

    # Pass 4: Macro candidate generation + placement
    IF mode.allow_macro_shells:
        macro_candidates ← generate_macro_candidates(
            feature_grid, legal_universe, primitives)
        macro_selected ← solve_macro_selection(macro_candidates)
        freeze_macro(feature_grid, macro_selected)
    ELSE:
        macro_selected ← []

    # Pass 5: Structural skeleton
    skeleton ← plan_skeleton(feature_grid, region_labels, macro_selected,
                              legal_universe, mode.structural_mode)
    freeze_skeleton(feature_grid, skeleton)

    # Pass 6: Master volumetric packing
    candidates ← generate_candidates(feature_grid, legal_universe, region_labels)
    conflict_graph ← build_conflict_graph(candidates)
    attachment_graph ← build_attachment_graph(candidates, legal_universe)

    # Master solve with structural feedback loop
    solution ← solve_master(candidates, feature_grid, legal_universe)
    FOR iter IN range(MAX_STRUCTURAL_ITERATIONS):
        structural_result ← check_structural(solution, attachment_graph)
        IF structural_result.all_valid:
            BREAK
        cuts ← structural_result.feedback_cuts
        add_constraints(master, cuts)
        new_cands ← generate_repair_candidates(structural_result.problem_regions)
        candidates ← candidates ∪ new_cands
        solution ← re_solve_master(candidates, cuts)

    # LNS improvement
    solution ← run_lns(solution, feature_grid, legal_universe,
                        max_iterations=50, time_limit=120)

    # Pass 7: Surface refinement
    solution ← refine_surface(solution, feature_grid, legal_universe, mode)

    # Combine all placements
    all_placements ← macro_selected + skeleton + solution

    # Pass 8: Buildability validation + repair
    placements_legacy ← to_legacy_placements(all_placements)
    steps ← decompose(placements_legacy, compiled_catalog, strict=False)

    IF has_buildability_issues(steps):
        placements_legacy ← repair_buildability(placements_legacy, legal_universe)
        steps ← decompose(placements_legacy, compiled_catalog, strict=False)

    # Export
    export_ldr(placements_legacy, compiled_catalog, output_path)
    export_bom_csv(placements_legacy, compiled_catalog, bom_path)
    generate_instructions(steps, placements_legacy, compiled_catalog, pdf_path)

    RETURN placements_legacy, steps
```

### C.2 Greedy Warm Start (for Master Solver Initial Incumbent)

```
FUNCTION greedy_warm_start(candidates, feature_grid):
    """Generate initial feasible solution using greedy largest-first."""

    # Sort candidates by score/volume ratio (best value per voxel)
    scored ← [(cp, cp.coverage_score / max(len(cp.occupied_voxels), 1))
               FOR cp IN candidates]
    scored.sort(key=lambda x: x[1], reverse=True)

    selected ← []
    filled_voxels ← set()

    FOR cp, score IN scored:
        # Check no overlap with already placed
        IF cp.occupied_voxels ∩ filled_voxels == ∅:
            selected.append(cp)
            filled_voxels ← filled_voxels ∪ cp.occupied_voxels

    RETURN selected
```

### C.3 Column Generation Main Loop

```
FUNCTION column_generation(initial_columns, feature_grid, legal_universe,
                           max_iterations=50):

    P_prime ← initial_columns

    FOR iter IN range(max_iterations):
        # Solve restricted master LP
        lp_solution, dual_prices ← solve_rmp_lp(P_prime, feature_grid)

        # Build dual value field
        dual_field ← np.zeros(feature_grid.shape)
        FOR v, (pi_v, mu_v, lambda_v) IN dual_prices.items():
            dual_field[v] = pi_v + mu_v + lambda_v

        # Pricing: find columns with negative reduced cost
        new_columns ← []
        FOR part IN legal_universe.parts:
            FOR orientation IN part.rotations:
                mask ← part.geometry.occupancy_masks[orientation]
                base_cost ← compute_placement_cost(part, orientation)

                # FFT-based reduced cost for all translations
                rc_field ← fft_reduced_cost(mask, dual_field, base_cost)

                # Find translations with rc < -epsilon
                neg_positions ← argwhere(rc_field < -1e-6)

                FOR pos IN top_k(neg_positions, K=5):
                    cp ← build_candidate(part, orientation, pos, feature_grid)
                    new_columns.append(cp)

        IF len(new_columns) == 0:
            BREAK  # LP optimal

        P_prime ← P_prime ∪ new_columns
        LOG(f"Iteration {iter}: added {len(new_columns)} columns, "
            f"total {len(P_prime)}")

    # Final integer solve
    solution ← solve_milp(P_prime, feature_grid, warm_start=lp_solution)
    RETURN solution
```

### C.4 LNS Main Loop

```
FUNCTION run_lns(incumbent, feature_grid, legal_universe,
                 max_iterations=50, time_limit=120):

    adaptive ← AdaptiveLNS([WORST_FIDELITY, HIGHEST_COST, WORST_STRUCTURE,
                             RANDOM_REGION, UGLY_PARTS])

    best ← incumbent
    best_obj ← compute_objective(incumbent, feature_grid)
    start_time ← time.time()

    FOR iter IN range(max_iterations):
        IF time.time() - start_time > time_limit:
            BREAK

        # Select destroy strategy
        strategy ← adaptive.select_strategy()

        # Select neighborhood to destroy
        destroy_set ← select_destroy_set(best, feature_grid, strategy,
                                          destroy_size=50)

        IF len(destroy_set) == 0:
            CONTINUE

        # Build repair neighborhood
        neighborhood ← RepairNeighborhood(
            bounds=compute_bounds(destroy_set, margin=3),
            frozen=[cp FOR cp IN best IF cp NOT IN destroy_set],
            free=destroy_set
        )

        # Exact local repair
        repaired ← local_repair(neighborhood, legal_universe, feature_grid,
                                 time_limit=30)

        # Evaluate
        candidate ← neighborhood.frozen + repaired
        candidate_obj ← compute_objective(candidate, feature_grid)

        improved ← candidate_obj < best_obj
        IF improved:
            best ← candidate
            best_obj ← candidate_obj
            LOG(f"LNS iter {iter}: improved to {best_obj:.4f} "
                f"via {strategy.name}")

        adaptive.update(strategy, improved)

    RETURN best
```

### C.5 Structural Feedback Loop

```
FUNCTION structural_feedback_loop(solution, candidates, feature_grid,
                                   attachment_graph, max_iterations=20):

    master_constraints ← []

    FOR iter IN range(max_iterations):
        # Run all structural checks
        conn_result ← check_global_connectivity(solution, attachment_graph)
        anchor_result ← check_anchor_paths(solution, attachment_graph)
        cantilever_result ← check_cantilever_risk(solution, feature_grid.shape)
        seam_result ← check_seam_staggering(solution, feature_grid.shape)

        all_valid ← (conn_result.connected AND anchor_result.all_anchored
                      AND len(cantilever_result.risks) == 0
                      AND len(seam_result.weak_seams) == 0)

        IF all_valid:
            LOG(f"Structural validation passed at iteration {iter}")
            RETURN solution

        # Collect feedback cuts
        new_cuts ← []

        IF NOT conn_result.connected:
            FOR (c1, c2) IN adjacent_component_pairs(conn_result.components):
                bridge_candidates ← find_bridge_candidates(c1, c2,
                                                            attachment_graph, candidates)
                new_cuts.append(BridgeCut(bridge_candidates))

        IF NOT anchor_result.all_anchored:
            FOR idx IN anchor_result.unanchored_indices:
                support_candidates ← find_support_path(idx, solution,
                                                        attachment_graph, candidates)
                new_cuts.append(SupportCut(idx, support_candidates))

        FOR risk IN cantilever_result.risks:
            column_candidates ← find_column_candidates(risk, candidates)
            new_cuts.append(SpanSupportCut(risk, column_candidates))

        FOR seam IN seam_result.weak_seams:
            crossing_candidates ← find_crossing_candidates(seam, candidates)
            new_cuts.append(SeamLockCut(seam, crossing_candidates))

        master_constraints.extend(new_cuts)

        # Generate additional candidates in problem regions
        problem_regions ← extract_problem_regions(conn_result, anchor_result,
                                                    cantilever_result, seam_result)
        new_cands ← generate_repair_candidates(problem_regions, legal_universe,
                                                 feature_grid)
        candidates ← candidates ∪ new_cands

        # Re-solve master with new cuts
        solution ← solve_master(candidates, feature_grid,
                                 extra_constraints=master_constraints,
                                 warm_start=solution)

        LOG(f"Structural iter {iter}: {len(new_cuts)} cuts added, "
            f"{len(new_cands)} new candidates")

    LOG("WARNING: structural loop did not converge; applying local repair")
    solution ← local_repair_structural(solution, candidates, feature_grid,
                                        attachment_graph)
    RETURN solution
```

### C.6 Macro Part Selection (Beam Search)

```
FUNCTION solve_macro_selection(macro_candidates, feature_grid,
                                beam_width=10, max_macros=5):
    """Select 0 or more macro parts using beam search.

    Each state in the beam is a set of selected macro placements.
    Score = total coverage gain - total cost - total style penalty.
    """

    # Initial beam: empty selection + each single macro
    beam ← [MacroState(selected=[], score=0.0, covered=set())]

    FOR cp IN sorted(macro_candidates, key=lambda c: c.coverage_score, reverse=True):
        new_beam ← []
        FOR state IN beam:
            # Option 1: don't add this macro
            new_beam.append(state)

            # Option 2: add this macro (if no overlap with already selected)
            IF cp.occupied_voxels ∩ state.covered == ∅:
                new_covered ← state.covered ∪ cp.occupied_voxels
                new_score ← state.score + macro_score(cp, state, feature_grid)
                new_selected ← state.selected + [cp]

                IF len(new_selected) <= max_macros:
                    new_beam.append(MacroState(
                        selected=new_selected,
                        score=new_score,
                        covered=new_covered
                    ))

        # Prune beam to top beam_width states
        new_beam.sort(key=lambda s: s.score, reverse=True)
        beam ← new_beam[:beam_width]

    # Return best state
    RETURN beam[0].selected

FUNCTION macro_score(cp, state, feature_grid):
    """Score a macro placement in context of current state."""
    # Weighted coverage of new voxels
    new_voxels ← cp.occupied_voxels - state.covered
    target_new ← {v FOR v IN new_voxels IF feature_grid.occupancy[v]}
    coverage_gain ← sum(feature_grid.weight[v] FOR v IN target_new)

    # Surface quality gain
    surface_gain ← cp.surface_score

    # Cost savings (vs filling same region with small bricks)
    small_brick_cost ← len(target_new) * 0.05  # estimated cost of 1x1 bricks
    cost_saving ← max(0, small_brick_cost - cp.cost)

    # Part count saving
    part_count_saving ← max(0, len(target_new) - 1)  # saves N-1 parts

    # Style penalty
    style_penalty ← cp.style_penalty

    # Interface utility (how many stud connections does it offer?)
    interface_utility ← cp.interface_utility

    RETURN (2.0 * coverage_gain + 1.5 * surface_gain + 1.0 * cost_saving
            + 0.5 * part_count_saving + 1.0 * interface_utility
            - 3.0 * style_penalty)
```

### C.7 Region-Aware Candidate Pruning

```
FUNCTION prune_candidates(candidates, region_labels,
                           max_per_region_family=500):
    """Prune candidate pool to manageable size while preserving diversity.

    Keep top-K candidates per (region_label, part_family) pair.
    """

    # Group by (region, family)
    groups ← defaultdict(list)
    FOR cp IN candidates:
        region ← cp.primary_region
        family ← cp.part.type  # "brick", "plate", "slope", "panel", etc.
        groups[(region, family)].append(cp)

    pruned ← []
    FOR (region, family), group IN groups.items():
        # Sort by composite score
        group.sort(key=lambda cp: cp.coverage_score + cp.surface_score
                                   - cp.style_penalty, reverse=True)
        pruned.extend(group[:max_per_region_family])

    RETURN pruned
```

### C.8 Feature Grid Construction

```
FUNCTION compute_feature_grid(occupancy, stud_pitch_mm, plate_height_mm,
                               level=0):
    """Compute all feature fields from binary occupancy."""

    # SDF
    sdf ← compute_sdf(occupancy)

    # Boundary
    boundary_mask ← compute_boundary_mask(occupancy)

    # Surface normals from SDF gradient
    surface_normals ← compute_surface_normals(sdf, boundary_mask)

    # Curvature from SDF Laplacian
    curvature ← compute_curvature(sdf, boundary_mask)

    # Thickness (distance to exterior)
    thickness ← compute_thickness(occupancy)

    # Connected components
    component_labels, n_components ← scipy.ndimage.label(occupancy)

    # Symmetry
    symmetry_plane, symmetry_confidence ← detect_symmetry(occupancy)
    symmetry_score ← compute_per_voxel_symmetry(occupancy, symmetry_plane,
                                                   symmetry_confidence)

    # Accessibility
    accessibility ← compute_accessibility(occupancy)

    # Importance weight
    weight ← compute_voxel_weights(...)

    RETURN FeatureVoxelGrid(
        occupancy=occupancy,
        sdf=sdf,
        boundary_mask=boundary_mask,
        surface_normals=surface_normals,
        curvature=curvature,
        thickness=thickness,
        component_labels=component_labels,
        n_components=n_components,
        symmetry_score=symmetry_score,
        accessibility=accessibility,
        weight=weight,
        shape=occupancy.shape,
        stud_pitch_mm=stud_pitch_mm,
        plate_height_mm=plate_height_mm,
        level=level,
    )
```

### C.9 Skeleton Planning

```
FUNCTION plan_skeleton(feature_grid, region_labels, macro_placements,
                        legal_universe, structural_mode):
    """Plan internal structural skeleton.

    In brick_only mode: use standard bricks/plates for layer locking,
    seam staggering, and vertical columns.

    In standard_enhanced mode: also allow brackets, hinges, modified parts.

    In full mode: also allow Technic beams, connectors, pins.
    """

    skeleton_parts ← filter_by_structural_mode(legal_universe, structural_mode)

    # Identify critical structural needs
    needs ← []

    # 1. Layer locking: at each z-boundary, need plates spanning the seam
    FOR z IN range(3, feature_grid.shape[2], 3):  # every brick height
        seam_region ← get_seam_region(feature_grid, z)
        IF seam_region.area > 4:
            needs.append(LayerLockNeed(z, seam_region))

    # 2. Macro attachment: each macro part needs anchor to core
    FOR macro IN macro_placements:
        anchor_points ← macro.part.interfaces.stud_positions
        needs.append(MacroAnchorNeed(macro, anchor_points))

    # 3. Vertical support: columns under overhangs
    overhangs ← find_overhangs(feature_grid)
    FOR overhang IN overhangs:
        IF overhang.span > 3:
            needs.append(ColumnSupportNeed(overhang))

    # 4. Anti-shear: diagonal or cross-layer reinforcement in thin walls
    thin_walls ← find_thin_walls(feature_grid, region_labels)
    FOR wall IN thin_walls:
        needs.append(AntiShearNeed(wall))

    # Generate skeleton candidates
    skeleton_candidates ← []
    FOR need IN needs:
        candidates ← generate_skeleton_candidates(need, skeleton_parts,
                                                    feature_grid)
        skeleton_candidates.extend(candidates)

    # Solve skeleton placement (greedy or small MILP)
    IF len(skeleton_candidates) < 1000:
        skeleton ← solve_skeleton_milp(skeleton_candidates, needs, feature_grid)
    ELSE:
        skeleton ← greedy_skeleton(skeleton_candidates, needs, feature_grid)

    RETURN skeleton
```

### C.10 Surface Refinement Pass

```
FUNCTION refine_surface(solution, feature_grid, legal_universe, mode):
    """Replace standard bricks on visible surfaces with better-fitting
    slopes, curves, wedges, tiles, and optionally SNOT geometry."""

    # Identify visible surface placements with poor normal agreement
    surface_placements ← []
    FOR cp IN solution:
        IF any(v IN feature_grid.boundary_mask FOR v IN cp.occupied_voxels):
            normal_error ← compute_normal_error(cp, feature_grid)
            IF normal_error > 0.3:  # threshold
                surface_placements.append((cp, normal_error))

    # Sort by worst normal error first
    surface_placements.sort(key=lambda x: x[1], reverse=True)

    # For each bad surface region, try local replacement
    improved_solution ← list(solution)
    FOR cp, error IN surface_placements[:100]:  # limit replacements
        # Define local neighborhood
        neighborhood ← get_neighborhood(cp, improved_solution, margin=2)

        # Generate surface-friendly candidates
        surface_parts ← filter_surface_parts(legal_universe, mode)
        local_candidates ← generate_candidates_in_region(
            neighborhood.bounds, surface_parts, feature_grid)

        # Add SNOT candidates if allowed
        IF mode.allow_snot:
            snot_candidates ← generate_snot_candidates(
                neighborhood, legal_universe, feature_grid)
            local_candidates.extend(snot_candidates)

        # Local CP-SAT repair with surface quality objective
        repaired ← local_surface_repair(neighborhood, local_candidates,
                                          feature_grid, time_limit=10)

        IF surface_quality(repaired) > surface_quality(neighborhood.free):
            # Accept improvement
            improved_solution ← replace_in_solution(improved_solution,
                                                      neighborhood.free, repaired)

    RETURN improved_solution
```

---

## 26. APPENDIX D: DEPENDENCY REQUIREMENTS

### D.1 New Python Dependencies

| Package | Purpose | Version |
|---------|---------|---------|
| ortools | CP-SAT solver for local repair + MILP | ≥ 9.8 |
| scipy | Distance transform, FFT, sparse matrices | ≥ 1.10 |
| numpy | Core array operations, FFT | ≥ 1.24 |
| networkx | Graph algorithms (connectivity, BFS, components) | ≥ 3.0 |
| pygco | Graph cuts for MRF (optional, can use custom) | ≥ 0.0.17 |

### D.2 Existing Dependencies (Preserved)

| Package | Purpose |
|---------|---------|
| trimesh | Mesh loading |
| fpdf2 | PDF instruction generation |
| Pillow | Image processing |
| numpy | Already used throughout |
| scipy | Already used for voxelization |

### D.3 Optional Dependencies

| Package | Purpose | When Needed |
|---------|---------|-------------|
| gurobipy | Commercial MILP solver (faster than OR-Tools for large instances) | Large models (100+ studs) |
| cupy | GPU-accelerated FFT | Performance-critical FFT scoring |
| ldraw-py | LDraw file parsing for geometry extraction | Catalog ingestion |

---

## 27. APPENDIX E: CONFIGURATION SCHEMA

### E.1 Full Solver Configuration

```python
@dataclass
class SolverConfig:
    """Complete configuration for the new pipeline."""

    # Mode
    mode: SolverMode                    # See §5.5

    # Scale
    scale_mode: str = "fixed"           # "fixed" | "range" | "macro_aware"
    scale_fixed: int | None = None      # studs (for fixed mode)
    scale_min: int | None = None        # studs (for range/macro_aware)
    scale_max: int | None = None        # studs (for range/macro_aware)

    # Objective weights
    weight_volume: float = 1.0          # α
    weight_surface: float = 2.0         # β
    weight_normal: float = 1.0          # γ
    weight_topology: float = 0.5        # δ
    weight_color: float = 1.5           # ε
    weight_cost: float = 0.3            # ζ
    weight_parts: float = 0.1           # η
    weight_style: float = 2.0           # θ
    weight_instruction: float = 0.2     # ι
    weight_structural_proxy: float = 0.5 # κ

    # Voxel weights
    lambda_boundary: float = 3.0
    lambda_curvature: float = 2.0
    lambda_saliency: float = 1.5

    # Overfill penalty
    lambda_overfill: float = 0.5

    # Solver limits
    master_time_limit_s: float = 300.0
    local_repair_time_limit_s: float = 30.0
    lns_time_limit_s: float = 120.0
    lns_max_iterations: int = 50
    structural_max_iterations: int = 20
    column_gen_max_iterations: int = 50

    # Candidate pruning
    max_candidates_per_region_family: int = 500
    max_total_candidates: int = 200000

    # LNS
    lns_destroy_size: int = 50

    # Multiresolution
    n_hierarchy_levels: int = 3

    # Region labeling
    region_method: str = "rule_based"   # "rule_based" | "mrf"
    mrf_lambda_smooth: float = 2.0
    mrf_beta: float = 0.5

    # Macro pass
    macro_beam_width: int = 10
    macro_max_parts: int = 5
    macro_style_penalty_weight: float = 3.0

    # Legacy fallback
    use_legacy_packer: bool = False
```

---

## 28. APPENDIX F: MIGRATION GUIDE

### F.1 Backward Compatibility Strategy

The new pipeline must coexist with the legacy pipeline during development:

1. **Legacy pipeline preserved**: `pack_multipass_v2()` and all phase modules remain functional
2. **CLI flag**: `--legacy-packer` forces old pipeline
3. **Default**: New pipeline is default once Phase 8 is complete; legacy is fallback
4. **Data format**: New pipeline outputs `list[Placement]` (same as legacy) for export compatibility
5. **Catalog format**: New compiled catalogs are separate from JSON catalogs; both supported
6. **Tests**: All existing tests continue to pass against legacy pipeline

### F.2 Incremental Adoption Path

1. **Week 1–3**: New catalog system works alongside old JSON catalogs
2. **Week 4–7**: New analysis/candidate modules can be called independently for testing
3. **Week 8–10**: Master solver can be tested on small models while legacy handles production
4. **Week 11–15**: Structural feedback and repair available as optional enhancement
5. **Week 16–18**: Macro/skeleton/surface passes available behind feature flags
6. **Week 19–21**: Full pipeline integration; legacy preserved as `--legacy-packer`
7. **Week 22–24**: New pipeline becomes default after validation on 10+ models

### F.3 Key Files Modified (Existing)

| File | Changes |
|------|---------|
| `rubric/catalog/catalog.py` | Extend PartDef, add backward-compat fields |
| `rubric/cli.py` | Add new CLI flags (§20.2) |
| `rubric/instructions/decompose.py` | Accept `legal_universe` parameter |
| `rubric/build/buildability.py` | Accept `legal_universe` parameter |
| `rubric/analysis/resolution.py` | Extend with macro-aware scale candidates |
| `rubric/export/ldraw.py` | Handle new PartDef fields |
| `rubric/__init__.py` | Export new modules |

### F.4 Key Files Created (New)

| File | Purpose |
|------|---------|
| `rubric/catalog/ingest.py` | BrickLink CSV → CompiledCatalog |
| `rubric/catalog/universe.py` | LegalUniverse compiler |
| `rubric/catalog/capabilities.py` | Capability computation |
| `rubric/catalog/scoring.py` | Part scoring |
| `rubric/grid/feature_grid.py` | FeatureVoxelGrid |
| `rubric/grid/hierarchy.py` | VoxelHierarchy |
| `rubric/analysis/region_labeling.py` | MRF segmentation |
| `rubric/analysis/primitives.py` | Cuboid decomposition |
| `rubric/analysis/symmetry.py` | Symmetry detection |
| `rubric/solver/candidates.py` | Candidate generation |
| `rubric/solver/conflict_graph.py` | Conflict/attachment graphs |
| `rubric/solver/master.py` | Master MILP solver |
| `rubric/solver/column_gen.py` | Column generation |
| `rubric/solver/fft_scoring.py` | FFT translation scoring |
| `rubric/solver/local_repair.py` | CP-SAT local repair |
| `rubric/solver/lns.py` | Large Neighborhood Search |
| `rubric/solver/scale_search.py` | Scale search |
| `rubric/solver/objective.py` | Objective function |
| `rubric/solver/state.py` | SolverState |
| `rubric/build/structural.py` | Structural checks + feedback |
| `rubric/pack/pipeline.py` | New pipeline orchestrator |
| `rubric/pack/pass_macro.py` | Macro placement pass |
| `rubric/pack/pass_skeleton.py` | Skeleton planning pass |
| `rubric/pack/pass_surface.py` | Surface refinement pass |

---

*End of Technical Design Document*
