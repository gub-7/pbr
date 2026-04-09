# Catalog Creation & Editing Guide

## What is a Catalog?

A catalog is a JSON file that defines which LEGO parts Rubric can use to build your model. It specifies:
- **Parts**: Which bricks, plates, slopes, etc. are available
- **Colors**: Which colors each part comes in
- **Geometry**: Physical dimensions and connection points
- **Capabilities**: What each part can do (fill volume, smooth surfaces, etc.)

## Quick Start: Copy an Existing Catalog

The easiest way to create a new catalog is to start with an existing one:

```bash
# For simple models (only 1×1 bricks/plates)
cp catalogs/basic_1x1.json catalogs/my_catalog.json

# For models with larger parts
cp catalogs/basic_standard.json catalogs/my_catalog.json

# For models with slopes
cp catalogs/multipass_with_slopes.json catalogs/my_catalog.json
```

Then edit `my_catalog.json` to customize it.

## Catalog Structure

```json
{
  "name": "My Custom Catalog",
  "version": "1.0",
  "palette_name": "ldraw_30color",
  "supported_color_names": ["White", "Black", "Red", "Blue", ...],
  "default_color": 15,
  "stud_pitch_mm": 8.0,
  "plate_height_mm": 3.2,
  "quantum": {
    "dx_stud": 1,
    "dy_stud": 1,
    "dz_plate": 1
  },
  "parts": [
    {
      "id": "brick_2x2x1",
      "dx_stud": 2,
      "dy_stud": 2,
      "height_plates": 3,
      "ldraw_part_id": "3003",
      "available_colors": [0, 1, 2, 4, 14, 15, ...],
      "geometry": {...},
      "interfaces": {...},
      "capabilities": {...},
      "scoring": {...}
    }
  ]
}
```

## Key Fields Explained

### Top-Level Fields

| Field | Required | Description | Example |
|-------|----------|-------------|---------|
| `name` | Yes | Human-readable catalog name | `"My Custom Catalog"` |
| `version` | Yes | Catalog version | `"1.0"` |
| `palette_name` | Yes | Color palette to use | `"ldraw_30color"` |
| `supported_color_names` | No | Limit to specific colors | `["White", "Black", "Red"]` |
| `default_color` | Yes | Default LDraw color code | `15` (white) |
| `stud_pitch_mm` | Yes | Distance between studs | `8.0` |
| `plate_height_mm` | Yes | Height of one plate | `3.2` |
| `quantum` | Yes | Minimum grid resolution | See below |
| `parts` | Yes | Array of part definitions | See below |

### Quantum (Grid Resolution)

The quantum defines the smallest unit of measurement:

```json
"quantum": {
  "dx_stud": 1,    // Minimum X size (1 = 1 stud)
  "dy_stud": 1,    // Minimum Y size (1 = 1 stud)
  "dz_plate": 1    // Minimum Z size (1 = 1 plate)
}
```

**Examples**:
- `{1, 1, 1}`: Can use 1×1 parts (most flexible)
- `{2, 2, 1}`: Only 2×2 or larger parts (faster, chunkier look)

### Part Definition

Each part has these fields:

```json
{
  "id": "brick_2x4x1",              // Unique identifier
  "dx_stud": 2,                      // Width in studs
  "dy_stud": 4,                      // Depth in studs
  "height_plates": 3,                // Height (3 plates = 1 brick)
  "ldraw_part_id": "3001",           // LDraw part number
  "ldraw_rot0_rotation_deg": [0, 0, 0],  // Default rotation
  "available_colors": [0, 1, 2, 4, 14, 15],  // LDraw color codes
  "geometry": {...},                 // Physical properties
  "interfaces": {...},               // Connection points
  "capabilities": {...},             // What it can do
  "scoring": {...}                   // Selection priorities
}
```

## Adding a New Part

### Step 1: Find the LDraw Part Number

Go to https://www.ldraw.org/cgi-bin/ptlist.cgi and search for your part:
- **2×4 brick**: `3001`
- **1×2 plate**: `3023`
- **2×2 slope 45°**: `3039`

### Step 2: Determine Available Colors

Check BrickLink (https://www.bricklink.com) to see which colors the part comes in.

Convert BrickLink color IDs to LDraw codes using `rubric/catalog/color_mapping.py`:

| BrickLink Color | LDraw Code | Name |
|----------------|------------|------|
| 1 (White) | 15 | White |
| 11 (Black) | 0 | Black |
| 5 (Red) | 4 | Red |
| 7 (Blue) | 1 | Blue |
| 3 (Yellow) | 14 | Yellow |

**Example**: If BrickLink shows the part comes in White, Black, and Red:
```json
"available_colors": [15, 0, 4]
```

### Step 3: Add to Catalog

```json
{
  "id": "brick_2x4x1",
  "dx_stud": 2,
  "dy_stud": 4,
  "height_plates": 3,
  "ldraw_part_id": "3001",
  "ldraw_rot0_rotation_deg": [0, 0, 0],
  "available_colors": [0, 1, 2, 4, 14, 15, 25, 71, 72],
  "geometry": {
    "fills_volume": 1.0,
    "surface_area_studs2": 16.0,
    "has_studs_top": true,
    "has_studs_bottom": false,
    "has_tubes_bottom": true
  },
  "interfaces": {
    "studs_top": [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 3], [1, 3]],
    "tubes_bottom": [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 3], [1, 3]]
  },
  "capabilities": {
    "fills_volume": 0.8,
    "surface_smoother": 0.0,
    "large_shell": true,
    "structural_beam": 0.7
  },
  "scoring": {
    "base_score": 1.0,
    "efficiency_bonus": 0.1
  }
}
```

## Geometry Fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `fills_volume` | float | How well it fills space (0-1) | `1.0` (solid brick) |
| `surface_area_studs2` | float | Top surface area | `8.0` (2×4 = 8) |
| `has_studs_top` | bool | Has connection studs on top | `true` |
| `has_studs_bottom` | bool | Has exposed studs below | `false` |
| `has_tubes_bottom` | bool | Has connection tubes below | `true` |

## Interfaces (Connection Points)

Specify where parts can connect:

```json
"interfaces": {
  "studs_top": [[0, 0], [1, 0], [0, 1], [1, 1]],     // Top studs (X, Y)
  "tubes_bottom": [[0, 0], [1, 0], [0, 1], [1, 1]]   // Bottom tubes (X, Y)
}
```

For a 2×2 part, studs are at `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)`.

## Capabilities (TDD System)

These control how the solver uses the part:

| Capability | Type | Description | Values |
|------------|------|-------------|--------|
| `fills_volume` | float | Preference for filling interior | `0.0` - `1.0` |
| `surface_smoother` | float | Preference for smooth surfaces | `0.0` - `1.0` |
| `large_shell` | bool | Good for exterior shells | `true`/`false` |
| `structural_beam` | float | Provides structural support | `0.0` - `1.0` |
| `plate_lock` | float | Locks plates together | `0.0` - `1.0` |

**Examples**:
- **1×1 brick**: `fills_volume: 0.5` (fills space but inefficient)
- **2×4 brick**: `fills_volume: 0.8, large_shell: true` (great for walls)
- **2×2 slope**: `surface_smoother: 0.9` (smooths angled surfaces)

## Scoring (Selection Priority)

Controls when the solver prefers this part:

```json
"scoring": {
  "base_score": 1.0,           // Base preference (higher = more preferred)
  "efficiency_bonus": 0.1      // Bonus for using larger parts
}
```

## Common Catalog Patterns

### Minimal Catalog (1×1 only)

Fast, simple, uses only 1×1 bricks and plates:

```json
{
  "name": "Minimal 1×1",
  "parts": [
    {"id": "brick_1x1x1", "dx_stud": 1, "dy_stud": 1, "height_plates": 3, ...},
    {"id": "plate_1x1x1", "dx_stud": 1, "dy_stud": 1, "height_plates": 1, ...}
  ]
}
```

### Standard Catalog (Common Bricks)

Balanced speed and quality, uses 1×1, 1×2, 2×2, 2×4:

```json
{
  "name": "Standard Parts",
  "parts": [
    {"id": "brick_1x1x1", ...},
    {"id": "brick_1x2x1", ...},
    {"id": "brick_2x2x1", ...},
    {"id": "brick_2x4x1", ...},
    {"id": "plate_1x1x1", ...},
    {"id": "plate_1x2x1", ...},
    {"id": "plate_2x2x1", ...},
    {"id": "plate_2x4x1", ...}
  ]
}
```

### Slopes Catalog (For Smooth Models)

Includes slopes for angled surfaces:

```json
{
  "name": "With Slopes",
  "parts": [
    // ... standard parts ...
    {"id": "slope_2x2_45", "dx_stud": 2, "dy_stud": 2, "height_plates": 3, ...},
    {"id": "slope_2x3_33", "dx_stud": 2, "dy_stud": 3, "height_plates": 3, ...}
  ]
}
```

## Color Filtering

Limit which colors are used:

```json
{
  "supported_color_names": [
    "White",
    "Black", 
    "Dark Bluish Gray",
    "Light Bluish Gray",
    "Red",
    "Blue",
    "Yellow",
    "Green",
    "Brown"
  ]
}
```

This filters the 30-color palette down to only these 9 colors.

## Testing Your Catalog

### Step 1: Validate JSON

```bash
python3 -c "import json; json.load(open('catalogs/my_catalog.json'))"
```

### Step 2: Test with Simple Model

```bash
rubric --mesh models/cube.glb --catalog catalogs/my_catalog.json --studs 16
```

### Step 3: Check Output

- Does it use the parts you expected?
- Are the colors correct?
- Does the model look reasonable?

## Troubleshooting

### "Part not found" Error

**Problem**: LDraw part ID doesn't exist
**Solution**: Check https://www.ldraw.org/cgi-bin/ptlist.cgi for correct ID

### Colors Don't Match

**Problem**: Part appears in wrong colors
**Solution**: Check `available_colors` array - make sure you're using LDraw codes, not BrickLink IDs

### Solver is Slow

**Problem**: Too many small parts
**Solution**: 
- Increase quantum to `{2, 2, 1}` or higher
- Remove 1×1 parts
- Use only larger parts (2×2, 2×4)

### Model Looks Blocky

**Problem**: Not enough variety in parts
**Solution**:
- Add more part sizes (1×2, 1×3, 1×4, 2×3)
- Add slopes for curved surfaces
- Use smaller quantum `{1, 1, 1}`

### Phases 2-4 Don't Run

**Problem**: Missing mesh or slopes
**Solution**:
- **Phase 2 (Color)**: Requires textured mesh (GLB with textures)
- **Phase 3 (Overhang)**: Always runs if mesh provided
- **Phase 4 (Slopes)**: Requires catalog with slope parts (part ID contains "slope")

## Advanced: Auto-Generating Catalogs

You can programmatically generate catalogs:

```python
import json

catalog = {
    "name": "Auto-Generated",
    "version": "1.0",
    "palette_name": "ldraw_30color",
    "default_color": 15,
    "stud_pitch_mm": 8.0,
    "plate_height_mm": 3.2,
    "quantum": {"dx_stud": 1, "dy_stud": 1, "dz_plate": 1},
    "parts": []
}

# Add all 1×N bricks
for length in [1, 2, 3, 4, 6, 8]:
    catalog["parts"].append({
        "id": f"brick_1x{length}x1",
        "dx_stud": 1,
        "dy_stud": length,
        "height_plates": 3,
        "ldraw_part_id": str(3000 + length),  # Simplified
        "available_colors": [0, 1, 2, 4, 14, 15],
        # ... add geometry, interfaces, capabilities, scoring ...
    })

with open("catalogs/auto_catalog.json", "w") as f:
    json.dump(catalog, f, indent=2)
```

## Best Practices

1. **Start Simple**: Begin with basic_1x1.json and add parts gradually
2. **Test Incrementally**: Add one part at a time and test
3. **Match Real LEGO**: Only include parts/colors that exist in real LEGO
4. **Use Correct IDs**: Always verify LDraw part numbers
5. **Document Changes**: Add comments (as separate .md file) explaining your choices
6. **Version Control**: Keep catalogs in git to track changes

## Example: Creating a Monochrome Catalog

```json
{
  "name": "Monochrome (Black & White)",
  "version": "1.0",
  "palette_name": "ldraw_30color",
  "supported_color_names": ["White", "Black", "Light Bluish Gray", "Dark Bluish Gray"],
  "default_color": 15,
  "stud_pitch_mm": 8.0,
  "plate_height_mm": 3.2,
  "quantum": {"dx_stud": 1, "dy_stud": 1, "dz_plate": 1},
  "parts": [
    {
      "id": "brick_1x1x1",
      "dx_stud": 1,
      "dy_stud": 1,
      "height_plates": 3,
      "ldraw_part_id": "3005",
      "available_colors": [0, 15, 71, 72],  // Black, White, Light Gray, Dark Gray
      "geometry": {
        "fills_volume": 1.0,
        "surface_area_studs2": 1.0,
        "has_studs_top": true,
        "has_studs_bottom": false,
        "has_tubes_bottom": true
      },
      "interfaces": {
        "studs_top": [[0, 0]],
        "tubes_bottom": [[0, 0]]
      },
      "capabilities": {
        "fills_volume": 0.5,
        "surface_smoother": 0.0,
        "large_shell": false,
        "structural_beam": 0.3
      },
      "scoring": {
        "base_score": 1.0,
        "efficiency_bonus": 0.0
      }
    }
    // ... add more parts ...
  ]
}
```

## Resources

- **LDraw Parts List**: https://www.ldraw.org/cgi-bin/ptlist.cgi
- **BrickLink Catalog**: https://www.bricklink.com/catalogList.asp
- **Color Codes**: See `rubric/catalog/color_mapping.py`
- **Example Catalogs**: `catalogs/` directory
- **TDD Documentation**: `TDD.md`

## Getting Help

If you're stuck:
1. Check existing catalogs in `catalogs/` for examples
2. Review `rubric/catalog/catalog.py` for data structures
3. Look at `rubric/catalog/ingest.py` to see how catalogs are loaded
4. Ask in the project issues/discussions

