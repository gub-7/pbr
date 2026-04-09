# CLI Audit Report

## Executive Summary

The current CLI has **40+ flags** with several obsolete options that conflict with the TDD architecture's capability-driven design. This audit identifies issues and proposes fixes.

## Issues Found

### 1. Obsolete Flags (Conflict with TDD Architecture)

#### `--enable-slopes` / `--no-slopes`
- **Problem**: Manually toggles slope placement, but TDD architecture uses catalog-defined capabilities
- **Current behavior**: CLI flag overrides catalog capabilities
- **Expected behavior**: If catalog contains slope parts, phase 4 should auto-enable; if not, it should be disabled
- **Code path**: `cli.py:172` → `cli.py:683` → `pack_multipass_v2.py:550`
- **Fix**: Remove flags, auto-detect from catalog

#### `--enable-hollowing`
- **Problem**: Manual toggle for optimization feature that should be automatic
- **Current behavior**: Defaults to False, user must opt-in
- **Expected behavior**: Should be enabled by default or controlled by build policy
- **Code path**: `cli.py:181` → `cli.py:667`
- **Fix**: Enable by default, or make part of build policy

### 2. Redundant/Overlapping Options

#### Build Policy vs Repairs
- **Problem**: `--build-policy` (relaxed/balanced/strict) overlaps with `--repairs`/`--no-repairs`
- **Current behavior**: Two separate controls for related concepts
- **Expected behavior**: Build policy should determine repair behavior
- **Fix**: Remove separate `--repairs` flags, make it part of build policy

#### Packer Selection Logic
- **Problem**: Convoluted auto-detection logic with manual overrides
- **Current code** (lines 631-660):
  ```python
  catalog_part_ids = set(catalog.part_ids)
  only_1x1 = catalog_part_ids <= {"brick_1x1x1", "plate_1x1x1"}
  packer_mode = getattr(args, "packer", "auto")
  
  if packer_mode == "1x1" or (packer_mode == "auto" and only_1x1):
      # ... use pack_1x1
  elif packer_mode == "multipass" or (packer_mode == "auto" and len(catalog_part_ids) > 2):
      # ... use pack_multipass_v2
  else:
      # ... use pack_general
  ```
- **Problem**: Hardcoded heuristics, unclear when each packer is used
- **Fix**: Simplify to just "auto" and let catalog metadata specify preferred packer

### 3. Missing Functionality

#### No Capability Introspection
- **Missing**: No way to query what catalog supports
- **Need**: `--list-capabilities` to show what catalog can do
- **Need**: `--validate-catalog` to check catalog integrity

#### No Solver Mode Selection
- **Missing**: No way to specify build intent (sculpture vs vehicle vs architecture)
- **Current**: All builds use same algorithm regardless of intent
- **Need**: `--mode sculpture|vehicle|architecture|mechanical` to guide solver priorities

#### No Mesh Analysis
- **Missing**: No pre-flight checks on mesh quality
- **Need**: `--analyze-mesh` to report watertightness, scale, texture availability

### 4. Broken Code Paths

#### Phase 2-4 Always Disabled in CLI
- **Location**: `cli.py:672-675`
  ```python
  enable_phase2_color=False,  # Skip color/split (needs mesh texture)
  enable_phase3_overhang=False,  # Skip overhang support (needs mesh)
  enable_phase4_slopes=args.enable_slopes if hasattr(args, 'enable_slopes') else False,
  ```
- **Problem**: Phase 2 and 3 are always disabled even when mesh is available!
- **Fix**: Auto-enable based on mesh availability and catalog capabilities

#### Mesh Not Passed to Multipass V2
- **Location**: `cli.py:679` - `pack_multipass_v2()` call doesn't pass `mesh` or `grid_transform`
- **Impact**: Phase 4 (slopes) can never run even if enabled!
- **Fix**: Pass mesh and grid_transform to multipass_v2

#### Color Sampling Happens After Packing
- **Location**: `cli.py:788-825` - color sampling is separate from packing
- **Problem**: Phase 2 (color-aware splitting) can't work because colors aren't available during packing
- **Fix**: Move color sampling before packing and pass to multipass_v2

### 5. Inconsistent Defaults

| Flag | Default | Rationale | Issue |
|------|---------|-----------|-------|
| `--enable-slopes` | True | Slopes improve quality | Good |
| `--enable-hollowing` | False | Hollowing saves parts | Should be True |
| `--studs` | None (→32) | Small for fast testing | Good |
| `--step-every-z` | 3 | Build instructions | Good |
| `--build-policy` | balanced | Middle ground | Good |
| `--allow-repairs` | None | Depends on policy | Confusing |

## Proposed Fixes

### Phase 1: Remove Obsolete Flags

**Remove:**
- `--enable-slopes` / `--no-slopes` (auto-detect from catalog)
- `--enable-hollowing` (enable by default)
- `--repairs` / `--no-repairs` (part of build policy)

**Add:**
- `--no-hollowing` (opt-out only)
- Build policy now controls repairs automatically

### Phase 2: Fix Broken Code Paths

**Fix multipass_v2 integration:**
```python
# Sample colors BEFORE packing (not after)
if mesh.has_texture:
    sampled_rgbs, color_stats = sample_colors_from_texture(...)
    palette = Palette.load(...)
else:
    palette = Palette.load(...)
    sampled_rgbs = None

# Pass mesh and colors to packer
result = pack_multipass_v2(
    occupancy=grid.occ,
    catalog=catalog,
    mesh=mesh,  # ← ADD THIS
    grid_transform=grid_transform,  # ← ADD THIS
    palette=palette,  # ← ADD THIS
    build_policy=policy,
    config=v2_config,
)
```

**Auto-enable phases based on availability:**
```python
# Auto-detect which phases can run
has_slopes = any('slope' in p.id for p in catalog.parts)
has_texture = mesh.has_texture

v2_config = MultipassV2Config(
    enable_phase1_5_hollowing=not args.no_hollowing,
    enable_phase2_color=has_texture,  # ← Auto-enable if texture available
    enable_phase3_overhang=has_texture,  # ← Auto-enable if mesh available
    enable_phase4_slopes=has_slopes,  # ← Auto-enable if catalog has slopes
    enable_phase5_consolidation=True,
    # ... rest of config
)
```

### Phase 3: Add Missing Functionality

**Add catalog introspection:**
```python
# New subcommand: rubric catalog info <catalog.json>
def cmd_catalog_info(catalog_path: str) -> None:
    catalog = load_catalog(catalog_path)
    print(f"Catalog: {catalog.name}")
    print(f"Parts: {len(catalog.parts)}")
    print(f"Quantum: {catalog.quantum.dx_stud}×{catalog.quantum.dy_stud}×{catalog.quantum.dz_plate}")
    print(f"Capabilities:")
    print(f"  - Has slopes: {any('slope' in p.id for p in catalog.parts)}")
    print(f"  - Has technic: {any(p.capabilities.rotational_joint for p in catalog.parts)}")
    print(f"  - Largest part: {max(p.dx_stud * p.dy_stud for p in catalog.parts)} studs²")
```

**Add mesh analysis:**
```python
# New flag: --analyze-mesh (exit after analysis)
def analyze_mesh(mesh_path: str) -> None:
    mesh = load_mesh(mesh_path)
    print(f"Mesh: {mesh_path}")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Watertight: {mesh.is_watertight}")
    print(f"Extents: {mesh.extents}")
    print(f"Has texture: {mesh.has_texture}")
    print(f"Has vertex colors: {mesh.has_vertex_colors}")
```

### Phase 4: Simplify Options

**Before (40+ options):**
```
--mesh, --catalog, --output, --studs, --target-studs-x, --target-studs-y,
--max-studs, --max-plates, --max-voxels, --rotate-x, --rotate-y, --rotate-z,
--texture-dir, --voxelizer, --seal-iters, --packer, --enable-slopes,
--no-slopes, --enable-hollowing, --hollow-shell-thickness, --hollow-no-supports,
--hollow-support-spacing, --hollow-support-min-height, --support-mode,
--build-policy, --repairs, --no-repairs, --step-every-z, --include-instructions,
--cover-image, --instructions-min-parts, --instructions-max-parts,
--color-gray-threshold, --color-gray-threshold-range, --color-hue-weight,
--color-lightness-weight, --color-chroma-weight, --color-method, --dump-stats, -v
```

**After (25 options, 15 removed):**
```
# Core (required)
--mesh, --catalog

# Output
--output, --include-instructions, --cover-image

# Size control
--studs, --target-studs-x, --target-studs-y, --max-studs, --max-plates, --max-voxels

# Mesh transforms
--rotate-x, --rotate-y, --rotate-z, --texture-dir

# Algorithm control
--voxelizer (auto|sdf|floodfill)
--build-policy (relaxed|balanced|strict)
--no-hollowing (opt-out)
--support-mode (none|columns)

# Color tuning
--color-gray-threshold, --color-method

# Instructions
--instructions-min-parts, --instructions-max-parts, --step-every-z

# Debug
--dump-stats, --verbose, --analyze-mesh, --validate-catalog
```

**Removed (15 flags):**
- `--enable-slopes` / `--no-slopes` → auto-detect from catalog
- `--enable-hollowing` → enabled by default, use `--no-hollowing` to disable
- `--repairs` / `--no-repairs` → part of build policy
- `--packer` → always use multipass_v2 (auto-detects optimal strategy)
- `--seal-iters` → internal heuristic
- `--hollow-*` → use sensible defaults
- `--color-gray-threshold-range` → use external scripts for parameter sweeps
- `--color-hue-weight`, `--color-lightness-weight`, `--color-chroma-weight` → advanced, move to config file

## Implementation Plan

1. ✅ Audit current CLI (this document)
2. ⏳ Fix broken code paths (mesh passing, phase auto-enable)
3. ⏳ Remove obsolete flags
4. ⏳ Add catalog introspection commands
5. ⏳ Update tests
6. ⏳ Update documentation

## Testing Checklist

- [ ] All TDD tests still pass
- [ ] CLI with minimal args works: `rubric --mesh cube.glb --catalog basic_1x1.json`
- [ ] Slopes auto-enable with multipass_with_slopes.json
- [ ] Slopes auto-disable with basic_1x1.json
- [ ] Phase 2 (color) auto-enables with textured mesh
- [ ] Phase 3 (overhang) auto-enables with mesh
- [ ] Hollowing works by default
- [ ] Build policy controls repairs correctly
- [ ] Instructions generation works
- [ ] Parameter sweep removed (users should use shell scripts)

