# Rubric Part Catalog Documentation

## Overview

Part catalogs define the available LEGO® parts that the Rubric pipeline can use when converting 3D models to brick builds. Each catalog is a JSON file that specifies part dimensions, costs, allowed rotations, and LDraw export mappings.

## Catalog Structure

```json
{
  "units": {
    "stud_pitch_mm": 8.0,
    "plate_height_mm": 3.2
  },
  "colors": {
    "palette": "lego_official_basic",
    "allow_custom_rgb": false
  },
  "parts": [
    {
      "id": "brick_2x4x1",
      "type": "brick",
      "size_studs": [2, 4],
      "height_plates": 3,
      "rotations": [0, 90],
      "cost": 5.0,
      "ldraw_id": "3001",
      "ldraw_rot0_rotation_deg": 90
    }
  ]
}
```

## Field Definitions

### Units Section

- **`stud_pitch_mm`**: Physical spacing between studs in millimeters (standard: 8.0mm)
- **`plate_height_mm`**: Physical height of one plate in millimeters (standard: 3.2mm, 1 brick = 3 plates = 9.6mm)

### Colors Section

- **`palette`**: Color palette name (e.g., "lego_official_basic")
- **`allow_custom_rgb`**: Whether to allow custom RGB colors or restrict to palette

### Parts Section

Each part entry must include:

- **`id`** (string, required): Unique identifier for this part in the catalog
- **`type`** (string, required): Part category (e.g., "brick", "plate", "slope")
- **`size_studs`** (array[2], required): Part dimensions as `[width, depth]` in studs
- **`height_plates`** (int, required): Part height in plates (1 plate = 3.2mm, 1 brick = 3 plates)
- **`rotations`** (array, optional): Allowed rotation angles in degrees (default: `[0]`)
- **`cost`** (float, optional): Relative cost weight for optimization (default: 1.0)
- **`ldraw_id`** (string, required): LDraw part number (e.g., "3001" for 2×4 brick)
- **`ldraw_rot0_rotation_deg`** (int, **required for non-square parts**): Rotation correction (see below)

## Coordinate System Convention

### Grid Coordinate System (Internal)

The Rubric pipeline uses a right-handed coordinate system:

- **X-axis**: Horizontal, left-to-right (measured in studs)
- **Y-axis**: Horizontal, front-to-back (measured in studs)
- **Z-axis**: Vertical, bottom-to-top (measured in plates)

Part placement uses **corner coordinates** (bottom-left-bottom corner of the part).

### LDraw Coordinate System (Export)

LDraw uses a different coordinate system:

- **LDraw X**: Horizontal, left-to-right (1 stud = 20 LDU)
- **LDraw Y**: Vertical, **pointing DOWN** (1 plate = 8 LDU, negative is up)
- **LDraw Z**: Horizontal, front-to-back (1 stud = 20 LDU)

Part placement uses **center coordinates** (center of the part).

### Coordinate Mapping

```
Grid → LDraw:
  LDraw_X = grid_x * 20 LDU
  LDraw_Y = -(grid_z + height) * 8 LDU  (negative because Y points down)
  LDraw_Z = grid_y * 20 LDU
```

## The `ldraw_rot0_rotation_deg` Field

### Purpose

This field solves a critical orientation mismatch problem between catalog conventions and LDraw part files.

**The Problem:**
- LDraw part files (`.dat`) have a "natural" orientation that may not match our catalog convention
- For example, LDraw part 3001 (2×4 brick) has its **long axis (4 studs) along LDraw X** at its natural orientation
- But our catalog defines `size_studs: [2, 4]` to mean **2 studs along X, 4 studs along Z**
- This mismatch causes rotational artifacts and overlapping parts in the exported LDR file

**The Solution:**
- `ldraw_rot0_rotation_deg` specifies how much to rotate the LDraw DAT file to match our catalog convention
- The rotation is applied **around the vertical axis (LDraw Y-axis, which points down)**
- Valid values: `0`, `90`, `180`, `270` degrees

### Determining the Correct Value

Follow these steps to determine the correct `ldraw_rot0_rotation_deg` value for a part:

1. **Look up the LDraw part file** (e.g., at [ldraw.org](https://www.ldraw.org/))
2. **Identify the part's natural orientation at rotation=0:**
   - Which dimension is along LDraw X-axis?
   - Which dimension is along LDraw Z-axis?
3. **Compare to your catalog definition:**
   - Does `size_studs: [W, D]` match the LDraw orientation?
   - If W matches LDraw X and D matches LDraw Z → use `ldraw_rot0_rotation_deg: 0`
   - If D matches LDraw X and W matches LDraw Z → use `ldraw_rot0_rotation_deg: 90`

### Examples

#### Example 1: 2×4 Brick (LDraw 3001)

**LDraw natural orientation:**
- Long axis (4 studs) along LDraw X
- Short axis (2 studs) along LDraw Z

**Catalog definition:**
```json
{
  "id": "brick_2x4x1",
  "size_studs": [2, 4],  // 2 along X, 4 along Z
  "ldraw_id": "3001"
}
```

**Analysis:**
- Catalog wants: 2 along X, 4 along Z
- LDraw has: 4 along X, 2 along Z
- Need to rotate 90° CW (X→Z) to match

**Correct value:**
```json
"ldraw_rot0_rotation_deg": 90
```

#### Example 2: 2×2 Plate (LDraw 3022)

**LDraw natural orientation:**
- 2 studs along LDraw X
- 2 studs along LDraw Z (symmetric)

**Catalog definition:**
```json
{
  "id": "plate_2x2x1",
  "size_studs": [2, 2],  // Square, symmetric
  "ldraw_id": "3022"
}
```

**Analysis:**
- Part is square (symmetric under 90° rotation)
- No correction needed

**Correct value:**
```json
"ldraw_rot0_rotation_deg": 0
```

#### Example 3: 1×4 Brick (LDraw 3010)

**LDraw natural orientation:**
- Long axis (4 studs) along LDraw X
- Short axis (1 stud) along LDraw Z

**Catalog definition:**
```json
{
  "id": "brick_1x4x1",
  "size_studs": [1, 4],  // 1 along X, 4 along Z
  "ldraw_id": "3010"
}
```

**Analysis:**
- Catalog wants: 1 along X, 4 along Z
- LDraw has: 4 along X, 1 along Z
- Need to rotate 90° CW

**Correct value:**
```json
"ldraw_rot0_rotation_deg": 90
```

## Validation Rules

The catalog loader enforces these validation rules:

1. **Square parts** (where `size_studs[0] == size_studs[1]`):
   - `ldraw_rot0_rotation_deg` is **optional** (defaults to 0)
   - Reason: Square parts are symmetric, so orientation doesn't matter

2. **Non-square parts** (rectangular):
   - `ldraw_rot0_rotation_deg` is **REQUIRED**
   - Reason: Prevents orientation ambiguity and ensures correct LDraw export
   - Error if missing: `"Non-square parts must explicitly specify 'ldraw_rot0_rotation_deg'"`

3. **Valid rotation values:**
   - Must be one of: `0`, `90`, `180`, `270` degrees
   - Error if invalid: `"ldraw_rot0_rotation_deg must be 0, 90, 180, or 270"`

## Rotation Composition

During LDraw export, rotations are composed as follows:

```python
final_rotation = (placement_rotation + ldraw_rot0_rotation_deg) % 360
```

**Example:**
- Part placed at `rotation=90` in the grid
- Part has `ldraw_rot0_rotation_deg=90`
- Final LDraw rotation: `(90 + 90) % 360 = 180°`

This ensures that:
1. The packer uses catalog dimensions correctly for grid occupancy
2. The LDraw export applies the correction to match the DAT file orientation
3. The final exported part appears in the correct orientation

## Common LDraw Part Orientations

### Bricks

| Part | Dimensions | LDraw ID | Natural Orientation | ldraw_rot0_rotation_deg |
|------|-----------|----------|---------------------|------------------------|
| 1×1 Brick | 1×1 | 3005 | Square | 0 |
| 1×2 Brick | 1×2 | 3004 | 2 along X | 90 (if catalog uses [1,2]) |
| 1×4 Brick | 1×4 | 3010 | 4 along X | 90 (if catalog uses [1,4]) |
| 2×2 Brick | 2×2 | 3003 | Square | 0 |
| 2×4 Brick | 2×4 | 3001 | 4 along X | 90 (if catalog uses [2,4]) |

### Plates

| Part | Dimensions | LDraw ID | Natural Orientation | ldraw_rot0_rotation_deg |
|------|-----------|----------|---------------------|------------------------|
| 1×1 Plate | 1×1 | 3024 | Square | 0 |
| 1×2 Plate | 1×2 | 3023 | 2 along X | 90 (if catalog uses [1,2]) |
| 2×2 Plate | 2×2 | 3022 | Square | 0 |
| 2×4 Plate | 2×4 | 3020 | 4 along X | 90 (if catalog uses [2,4]) |
| 4×4 Plate | 4×4 | 3031 | Square | 0 |
| 4×8 Plate | 4×8 | 3035 | 8 along X | 90 (if catalog uses [4,8]) |

**Note:** The `ldraw_rot0_rotation_deg` values assume the catalog convention `size_studs: [width, depth]` where width < depth for rectangular parts. If your catalog uses a different convention (e.g., always putting the larger dimension first), adjust accordingly.

## Available Catalogs

### `basic_1x1.json`

Minimal catalog with only 1×1 parts:
- 1×1 Brick (3 plates tall)
- 1×1 Plate (1 plate tall)

**Use case:** Testing, simple voxel-to-brick conversion, maximum color accuracy

### `basic_standard.json`

Standard catalog with common brick and plate sizes:
- Bricks: 1×1, 1×4, 2×4
- Plates: 1×1, 2×2, 4×4, 4×8

**Use case:** General-purpose builds, good balance of part variety and efficiency

## Creating Custom Catalogs

To create a custom catalog:

1. **Start with a template** (copy `basic_standard.json`)
2. **Add your parts** to the `parts` array
3. **For each rectangular part:**
   - Determine the LDraw part number
   - Look up the part's natural orientation
   - Calculate the correct `ldraw_rot0_rotation_deg` value
4. **Validate** by loading the catalog in Rubric
5. **Test** with a simple model to verify no overlaps

### Validation Checklist

- [ ] All parts have unique `id` values
- [ ] All parts have valid `ldraw_id` values (check [ldraw.org](https://www.ldraw.org/))
- [ ] All non-square parts have `ldraw_rot0_rotation_deg` specified
- [ ] All `ldraw_rot0_rotation_deg` values are 0, 90, 180, or 270
- [ ] `size_studs` dimensions are positive integers
- [ ] `height_plates` is a positive integer
- [ ] `rotations` array contains valid angles (0, 90, 180, 270)
- [ ] `cost` values are positive (used for optimization)

## Troubleshooting

### Problem: "Non-square parts must explicitly specify 'ldraw_rot0_rotation_deg'"

**Cause:** You have a rectangular part without `ldraw_rot0_rotation_deg` field.

**Solution:** Add the field to all non-square parts:
```json
{
  "id": "brick_2x4x1",
  "size_studs": [2, 4],
  "ldraw_rot0_rotation_deg": 90  // Add this field
}
```

### Problem: Parts overlap in LDraw viewer

**Cause:** Incorrect `ldraw_rot0_rotation_deg` value causing orientation mismatch.

**Solution:**
1. Check the LDraw part file orientation
2. Verify your catalog `size_studs` convention
3. Recalculate the correct rotation value
4. Update the catalog and regenerate the model

### Problem: Parts appear rotated 90° from expected

**Cause:** `ldraw_rot0_rotation_deg` should be 0 but is set to 90 (or vice versa).

**Solution:** Toggle between 0 and 90 and regenerate to find the correct value.

## Technical Details

### Rotation Matrix

LDraw uses a 3×3 rotation matrix for part orientation. Rubric generates these matrices for Y-axis rotations (vertical axis):

- **0°**: `[1, 0, 0; 0, 1, 0; 0, 0, 1]` (identity)
- **90°**: `[0, 0, 1; 0, 1, 0; -1, 0, 0]` (X→Z, Z→-X)
- **180°**: `[-1, 0, 0; 0, 1, 0; 0, 0, -1]` (X→-X, Z→-Z)
- **270°**: `[0, 0, -1; 0, 1, 0; 1, 0, 0]` (X→-Z, Z→X)

### Center Offset Calculation

When exporting to LDraw, Rubric converts from corner coordinates (grid) to center coordinates (LDraw):

```python
# For a part with size_studs = [W, D] at placement rotation R:
if R in (0, 180):
    center_x = W / 2
    center_z = D / 2
elif R in (90, 270):
    center_x = D / 2  # Dimensions swapped
    center_z = W / 2

ldraw_x = (grid_x + center_x) * 20  # LDU
ldraw_y = -(grid_z + height_plates) * 8  # LDU (negative, Y points down)
ldraw_z = (grid_y + center_z) * 20  # LDU
```

## References

- [LDraw Parts Library](https://www.ldraw.org/parts/latest-parts.html)
- [LDraw File Format Specification](https://www.ldraw.org/article/218.html)
- [LEGO Dimensions Reference](https://www.robertcailliau.eu/Lego/Dimensions/zMeasurements-en.xhtml)

## License

Part catalogs reference official LEGO® part numbers and LDraw part files. LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize, or endorse this software.

LDraw™ is a trademark owned by the Estate of James Jessiman.

