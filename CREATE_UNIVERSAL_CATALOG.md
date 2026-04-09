# Creating a Universal "All Parts" Catalog

## TL;DR

Yes! You can create a catalog with ALL supported parts and colors. The codebase has a `universe.py` system that filters parts based on modes (sculpture, vehicle, architecture, etc.) with include/exclude categories.

## The Universe System (TDD Task 1.6)

The codebase has a sophisticated filtering system:

```python
# From rubric/catalog/universe.py
P = {p : tags(p) ⊆ T_allow AND category(p) ∉ C_excluded
       AND mode_compatible(p, mode) AND cost_ok(p) AND rarity_ok(p)}
```

This means you can:
- **Include categories**: Only parts from specific BrickLink categories
- **Exclude categories**: Block unwanted part types
- **Filter by mode**: sculpture, vehicle, architecture, mechanical, display
- **Gate features**: Allow/block Technic, SNOT, electronics, etc.

## Option 1: Generate Universal Catalog Script

Create a script to generate a catalog with ALL parts:

```python
#!/usr/bin/env python3
"""Generate a universal catalog with all supported parts and colors."""

import json
from pathlib import Path

# Define ALL common LDraw colors (verified from color_mapping.py)
ALL_COLORS = [
    0,   # Black
    1,   # Blue
    2,   # Green
    3,   # Dark Cyan
    4,   # Red
    5,   # Dark Pink
    6,   # Brown
    7,   # Light Gray
    8,   # Dark Gray
    9,   # Light Blue
    10,  # Bright Green
    11,  # Light Cyan
    12,  # Light Red
    13,  # Pink
    14,  # Yellow
    15,  # White
    17,  # Light Green
    18,  # Light Yellow
    19,  # Tan
    20,  # Light Violet
    22,  # Purple
    25,  # Orange
    28,  # Dark Tan
    29,  # Bright Pink
    36,  # Trans Clear
    40,  # Trans Black
    41,  # Trans Red
    42,  # Trans Light Blue
    46,  # Trans Yellow
    47,  # Trans Clear
    71,  # Light Bluish Gray
    72,  # Dark Bluish Gray
    73,  # Medium Blue
    85,  # Dark Purple
    92,  # Reddish Brown
    100, # Light Salmon
    110, # Bright Light Blue
    191, # Bright Light Orange
    212, # Bright Light Blue
    216, # Rust
    226, # Bright Light Yellow
    232, # Sky Blue
    272, # Dark Blue
    288, # Dark Green
    308, # Dark Brown
    320, # Dark Red
    321, # Dark Azure
    322, # Medium Azure
    323, # Light Aqua
    326, # Yellowish Green
    330, # Olive Green
    335, # Sand Red
    366, # Earth Orange
    373, # Sand Purple
    378, # Sand Green
    379, # Sand Blue
    484, # Dark Orange
]

def generate_universal_catalog():
    """Generate catalog with common parts in all colors."""
    
    # Common parts that exist in most colors
    common_parts = [
        # 1×N Bricks
        {"id": "brick_1x1x1", "dx": 1, "dy": 1, "h": 3, "ldraw": "3005"},
        {"id": "brick_1x2x1", "dx": 1, "dy": 2, "h": 3, "ldraw": "3004"},
        {"id": "brick_1x3x1", "dx": 1, "dy": 3, "h": 3, "ldraw": "3622"},
        {"id": "brick_1x4x1", "dx": 1, "dy": 4, "h": 3, "ldraw": "3010"},
        {"id": "brick_1x6x1", "dx": 1, "dy": 6, "h": 3, "ldraw": "3009"},
        {"id": "brick_1x8x1", "dx": 1, "dy": 8, "h": 3, "ldraw": "3008"},
        
        # 2×N Bricks
        {"id": "brick_2x2x1", "dx": 2, "dy": 2, "h": 3, "ldraw": "3003"},
        {"id": "brick_2x3x1", "dx": 2, "dy": 3, "h": 3, "ldraw": "3002"},
        {"id": "brick_2x4x1", "dx": 2, "dy": 4, "h": 3, "ldraw": "3001"},
        {"id": "brick_2x6x1", "dx": 2, "dy": 6, "h": 3, "ldraw": "2456"},
        {"id": "brick_2x8x1", "dx": 2, "dy": 8, "h": 3, "ldraw": "3007"},
        
        # 1×N Plates
        {"id": "plate_1x1x1", "dx": 1, "dy": 1, "h": 1, "ldraw": "3024"},
        {"id": "plate_1x2x1", "dx": 1, "dy": 2, "h": 1, "ldraw": "3023"},
        {"id": "plate_1x3x1", "dx": 1, "dy": 3, "h": 1, "ldraw": "3623"},
        {"id": "plate_1x4x1", "dx": 1, "dy": 4, "h": 1, "ldraw": "3710"},
        {"id": "plate_1x6x1", "dx": 1, "dy": 6, "h": 1, "ldraw": "3666"},
        {"id": "plate_1x8x1", "dx": 1, "dy": 8, "h": 1, "ldraw": "3460"},
        
        # 2×N Plates
        {"id": "plate_2x2x1", "dx": 2, "dy": 2, "h": 1, "ldraw": "3022"},
        {"id": "plate_2x3x1", "dx": 2, "dy": 3, "h": 1, "ldraw": "3021"},
        {"id": "plate_2x4x1", "dx": 2, "dy": 4, "h": 1, "ldraw": "3020"},
        {"id": "plate_2x6x1", "dx": 2, "dy": 6, "h": 1, "ldraw": "3795"},
        {"id": "plate_2x8x1", "dx": 2, "dy": 8, "h": 1, "ldraw": "3034"},
    ]
    
    catalog = {
        "name": "Universal Catalog (All Common Parts & Colors)",
        "version": "1.0",
        "description": "Comprehensive catalog with all common parts in all available colors",
        "palette_name": "ldraw_solid_30",
        "stud_pitch_mm": 8.0,
        "plate_height_mm": 3.2,
        "default_color": 15,
        "quantum": {
            "dx_stud": 1,
            "dy_stud": 1,
            "dz_plate": 1
        },
        "parts": []
    }
    
    # Generate part definitions
    for part_spec in common_parts:
        part = {
            "id": part_spec["id"],
            "dx_stud": part_spec["dx"],
            "dy_stud": part_spec["dy"],
            "height_plates": part_spec["h"],
            "ldraw_part_id": part_spec["ldraw"],
            "ldraw_rot0_rotation_deg": 0,
            "bricklink_id": part_spec["ldraw"],
            "available_colors": ALL_COLORS,  # ALL COLORS!
            "geometry": {
                "volume_studs3": part_spec["dx"] * part_spec["dy"] * part_spec["h"],
                "top_area_studs2": part_spec["dx"] * part_spec["dy"],
                "has_studs_top": True,
                "has_tubes_bottom": True
            },
            "interfaces": {
                "top_studs": part_spec["dx"] * part_spec["dy"],
                "bottom_tubes": part_spec["dx"] * part_spec["dy"]
            },
            "capabilities": {
                "fills_volume": 1.0 if part_spec["h"] == 3 else 0.33,
                "surface_smoother": 0.0,
                "large_shell": part_spec["dx"] * part_spec["dy"] >= 4,
                "structural_beam": 0.7 if part_spec["h"] == 3 else 0.3,
                "plate_lock": 0.0,
                "snot_anchor": False,
                "side_stud": False,
                "modified_geometry": False,
                "rotational_joint": False,
                "linear_motion": False,
                "drive_transmission": False,
                "electrical_power": False,
                "electrical_signal": False,
                "transparent_surface": False,
                "decorative_only": False,
                "passive_special": False,
                "fragile_or_low_clutch": False,
                "non_system_connection": False
            },
            "scoring": {
                "cost": 1.0,
                "complexity": 1.0,
                "rarity": 1.0
            }
        }
        catalog["parts"].append(part)
    
    return catalog

if __name__ == "__main__":
    catalog = generate_universal_catalog()
    
    output_path = Path("catalogs/universal_all_colors.json")
    with open(output_path, "w") as f:
        json.dump(catalog, f, indent=2)
    
    print(f"✅ Generated universal catalog: {output_path}")
    print(f"   Parts: {len(catalog['parts'])}")
    print(f"   Colors per part: {len(ALL_COLORS)}")
    print(f"   Total combinations: {len(catalog['parts']) * len(ALL_COLORS)}")
```

Save as `scripts/generate_universal_catalog.py` and run:

```bash
python3 scripts/generate_universal_catalog.py
rubric --mesh model.glb --catalog catalogs/universal_all_colors.json
```

## Option 2: Make Catalog Optional (Default Catalog)

Modify the CLI to use a default catalog if none is provided:

```python
# In rubric/cli.py, change --catalog from required=True to:

p.add_argument(
    "--catalog",
    required=False,  # ← Changed!
    type=str,
    default=None,
    help="Path to part catalog JSON file (default: auto-generated universal catalog)",
)

# Then in main(), add:

if args.catalog is None:
    logger.info("No catalog specified, generating universal catalog...")
    from rubric.catalog.generate_default import generate_universal_catalog
    catalog = generate_universal_catalog()
else:
    logger.info("Loading catalog: %s", args.catalog)
    catalog = load_catalog(args.catalog)
```

## Option 3: Use Universe Filtering

If you have BrickLink data ingested, use the universe system:

```python
from rubric.catalog.ingest import ingest_bricklink_data
from rubric.catalog.universe import SolverMode, compile_legal_universe

# Ingest ALL BrickLink data
compiled = ingest_bricklink_data(
    data_dir="data/bricklink",
    include_categories=None,  # None = ALL categories
    exclude_categories=frozenset(),  # Empty = exclude nothing
)

# Create a permissive mode (allow everything)
mode = SolverMode(
    style="sculpture",
    allow_technic=True,
    allow_snot=True,
    allow_side_studs=True,
    allow_modified_parts=True,
    allow_mechanics=True,
    allow_electronics=True,
    allow_organic_salvage=True,
    allow_macro_shells=True,
    excluded_categories=frozenset(),  # Exclude nothing
    excluded_tags=frozenset(),
    required_tags=frozenset(),
)

# Compile legal universe (all parts that pass filters)
universe = compile_legal_universe(compiled, mode)

print(f"Legal universe: {len(universe.parts)} parts")
```

## BrickLink Categories Reference

When using `include_categories` or `exclude_categories`:

| Category ID | Name | Include? |
|-------------|------|----------|
| 3 | Brick | ✅ Yes |
| 26 | Plate | ✅ Yes |
| 31 | Slope | ✅ Yes |
| 32 | Tile | ✅ Yes |
| 38 | Panel | ✅ Yes |
| 91 | Wedge | ✅ Yes |
| 119 | Electric | ⚠️ Maybe |
| 136 | Gear | ⚠️ Maybe |
| 25 | Animal | ❌ Usually no |
| 95 | Minifig | ❌ Usually no |

See `rubric/catalog/capabilities.py` for complete category lists.

## Recommended Approach

**For most users**: Use Option 1 (generate script)
- Gives you full control
- Easy to customize
- Transparent about what's included

**For advanced users**: Use Option 3 (universe filtering)
- Most flexible
- Can filter by mode/category
- Requires BrickLink data

**For convenience**: Use Option 2 (default catalog)
- Zero configuration
- Just run `rubric --mesh model.glb`
- May include too many parts (slow)

## Example: Sculpture Mode with All Colors

```python
#!/usr/bin/env python3
"""Generate sculpture-optimized catalog with all colors."""

import json
from pathlib import Path

# All colors
ALL_COLORS = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
              17, 18, 19, 20, 22, 25, 28, 29, 71, 72, 73, 85, 92]

# Sculpture-optimized parts (small, detail-oriented)
SCULPTURE_PARTS = [
    {"id": "brick_1x1x1", "dx": 1, "dy": 1, "h": 3, "ldraw": "3005"},
    {"id": "brick_1x2x1", "dx": 1, "dy": 2, "h": 3, "ldraw": "3004"},
    {"id": "plate_1x1x1", "dx": 1, "dy": 1, "h": 1, "ldraw": "3024"},
    {"id": "plate_1x2x1", "dx": 1, "dy": 2, "h": 1, "ldraw": "3023"},
    {"id": "tile_1x1", "dx": 1, "dy": 1, "h": 1, "ldraw": "3070"},
    {"id": "tile_1x2", "dx": 1, "dy": 2, "h": 1, "ldraw": "3069"},
]

catalog = {
    "name": "Sculpture Mode (All Colors)",
    "palette_name": "ldraw_solid_30",
    "stud_pitch_mm": 8.0,
    "plate_height_mm": 3.2,
    "default_color": 15,
    "quantum": {"dx_stud": 1, "dy_stud": 1, "dz_plate": 1},
    "parts": []
}

for spec in SCULPTURE_PARTS:
    catalog["parts"].append({
        "id": spec["id"],
        "dx_stud": spec["dx"],
        "dy_stud": spec["dy"],
        "height_plates": spec["h"],
        "ldraw_part_id": spec["ldraw"],
        "available_colors": ALL_COLORS,  # All colors for each part!
        # ... rest of definition
    })

with open("catalogs/sculpture_all_colors.json", "w") as f:
    json.dump(catalog, f, indent=2)

print(f"✅ {len(catalog['parts'])} parts × {len(ALL_COLORS)} colors")
```

## Summary

**Q: Can I create a catalog with all parts and colors?**
A: Yes! Use the generator script above.

**Q: Can this be the default if I don't supply a catalog?**
A: Not currently, but you can modify the CLI to make `--catalog` optional and auto-generate a default.

**Q: Can it run on every supported part/color?**
A: Yes, but you need to either:
1. Generate a JSON catalog with all parts (Option 1)
2. Modify CLI to auto-generate (Option 2)
3. Use the universe system with BrickLink data (Option 3)

**Recommendation**: Start with Option 1 (generator script) - it's the most straightforward and gives you a reusable catalog file.

