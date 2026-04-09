# Rubric: 3D Mesh to LEGO Converter

**Rubric** is a sophisticated pipeline that converts 3D meshes (GLB, GLTF, OBJ) into buildable LEGO models with accurate colors, slopes, and optimized part usage.

## Features

- 🎨 **Perceptual Color Matching** - Samples mesh textures and matches to LEGO palette using Lab color space with chroma-aware weighting
- 🏗️ **Buildability Guarantees** - Ensures physical stability with support network synthesis and cantilever detection
- 📐 **Slope Placement** - Mathematical surface normal matching to place slope parts on angled surfaces
- 🧩 **Smart Consolidation** - Replaces 1×1 parts with larger pieces while respecting color boundaries (up to 71% part reduction)
- 🎯 **Multi-Pass Pipeline** - 6-phase architecture treats color as a geometric constraint from the start
- 📦 **BrickLink Integration** - Optimizes purchases to minimize sellers and cost using ILP/MIP solver

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd rubric

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Basic Usage

```bash
# Simplest usage - uses default catalog
rubric --mesh models/BabyElephant_GLB.glb

# Specify catalog and output directory
rubric --mesh models/BabyElephant_GLB.glb \
       --catalog catalogs/popup.json \
       --output output/elephant/

# Full control with size, rotation, and solver mode
rubric --mesh models/BabyElephant_GLB.glb \
       --catalog catalogs/popup.json \
       --output output/elephant/ \
       --studs 64 \
       --rotate-x 90 \
       --mode sculpture
```

### Solver Modes

The `--mode` flag optimizes part selection for different build types:

- `sculpture` (default) - Prioritizes visual fidelity and smooth surfaces
- `vehicle` - Optimizes for mechanical models with moving parts
- `architecture` - Focuses on structural stability for buildings
- `mechanical` - Emphasizes functional connections and Technic parts
- `display` - Maximizes visual appeal for display models

```bash
# Build a vehicle model
rubric --mesh models/cargoship.glb --mode vehicle --studs 96
```

### Output Files

- `model.ldr` - LDraw format (viewable in LeoCAD, Bricklink Studio)
- `bom.csv` - Bill of Materials (part counts, colors)
- `metadata.json` - Build statistics and configuration
- `buildability_report.json` - Structural analysis

## Pipeline Architecture

Rubric uses a **6-phase multipass pipeline** that creates geometrically perfect models:

### Phase 0: Voxelization
Converts continuous 3D mesh into discrete voxel grid using adaptive backend selection (SDF for watertight meshes, floodfill for complex geometry).

### Phase 1: Ground Truth Geometry
Creates perfect baseline using only 1×1 bricks and plates. This ensures geometric accuracy before optimization.

### Phase 2: Color Sampling & Splitting
Samples texture colors from visible faces and splits bricks where color varies across height. **Color becomes a geometric constraint**.

### Phase 3: Overhang Detection & Support
Identifies unsupported regions and synthesizes minimal support structure using flood-fill clustering and greedy set-cover.

### Phase 4: Slope Placement
Replaces 1×1 parts on angled surfaces with slopes using surface normal computation and angle matching.

### Phase 5: Color-Aware Consolidation
Replaces groups of same-color 1×1 parts with larger catalog parts. Achieves 60-71% part reduction while strictly respecting color boundaries.

### Phase 6: Buildability Verification
Final verification of structural integrity with automatic repair of cantilever violations and disconnected components.

**See [PIPELINE.md](docs/PIPELINE.md) for detailed architecture documentation.**

## Advanced Features

### Color Parameter Sweeps

Generate multiple outputs with different color matching parameters to find optimal settings:

```bash
rubric --mesh model.glb \
       --catalog catalog.json \
       --color-gray-threshold-range 5:20:5 \
       --color-sweep \
       -o output/sweep/
```

This creates outputs for gray thresholds of 5, 10, 15, 20 with comparison summary.

**See [docs/COLOR_PARAMETER_SWEEP.md](docs/COLOR_PARAMETER_SWEEP.md) for details.**

### BrickLink Purchase Optimization

Optimize part purchases to minimize number of sellers (then cost):

```bash
# Export BOM from Rubric
rubric --mesh model.glb --catalog catalog.json -o output/

# Optimize purchase
python purchasing/optimize_purchase.py \
       --bom output/bom.csv \
       --objective min_sellers_then_cost \
       --location usa \
       --condition new \
       --output order.json
```

The optimizer uses an ILP/MIP solver to guarantee minimum sellers, then minimizes cost among those solutions.

**See [docs/PURCHASING.md](docs/PURCHASING.md) for details.**

### Custom Catalogs

Create custom part catalogs to control available pieces:

```json
{
  "name": "My Custom Catalog",
  "parts": [
    {
      "id": "brick_2x4x1",
      "type": "brick",
      "ldraw_id": "3001",
      "size_studs": [2, 4],
      "height_plates": 3
    }
  ],
  "colors": {
    "supported_color_names": ["White", "Black", "Red", "Blue"]
  }
}
```

**See [docs/CATALOGS.md](docs/CATALOGS.md) for catalog specification.**

## CLI Reference

### Essential Options

- `--mesh PATH` - Input 3D mesh file (.glb, .gltf, .obj) **[Required]**
- `--catalog PATH` - Part catalog JSON file (default: `catalogs/default_comprehensive.json`)
- `--mode {sculpture,vehicle,architecture,mechanical,display}` - Solver mode for part selection (default: sculpture)
- `--output DIR` - Output directory for generated files (default: `output/`)
- `--studs N` - Target model size in studs (default: 32)

### Available Catalogs

The project includes several pre-built catalogs:

- `catalogs/default_comprehensive.json` - All common parts (bricks, plates, slopes) - **Default**
- `catalogs/basic_1x1.json` - Only 1×1 bricks and plates (fastest, perfect geometry)
- `catalogs/basic_standard.json` - Common brick sizes (2×2, 2×4, etc.)
- `catalogs/multipass_with_slopes.json` - Includes slope parts for angled surfaces
- `catalogs/popup.json` - Specialized for popup card-style models

If no `--catalog` is specified, the default comprehensive catalog is used automatically.

### Mesh Transformations

- `--rotate-x DEGREES` - Rotate around X axis before processing
- `--rotate-y DEGREES` - Rotate around Y axis
- `--rotate-z DEGREES` - Rotate around Z axis

### Pipeline Control

- `--voxelizer {auto,sdf,floodfill}` - Voxelization backend (default: auto)
- `--packer {auto,1x1,multipass}` - Packing strategy (default: auto)
- `--disable-consolidation` - Skip Phase 5 (keep 1×1 parts)
- `--disable-slopes` - Skip Phase 4 (no slope parts)

### Buildability

- `--support-mode {none,auto,manual}` - Support column placement
- `--build-policy {relaxed,balanced,strict}` - Structural requirements
- `--max-cantilever STUDS` - Maximum unsupported span (default: 4)

### Color Matching

- `--color-gray-threshold N` - Neutral/chromatic threshold (default: 10.0)
- `--color-hue-weight N` - Hue importance multiplier (default: 1.0)
- `--color-lightness-weight N` - Lightness importance (default: 1.0)
- `--color-chroma-weight N` - Chroma importance (default: 1.0)

### Parameter Sweeps

- `--color-gray-threshold-range START:END:STEP` - Generate multiple outputs
- `--color-sweep` - Enable sweep mode
- `--color-sweep-steps N` - Number of steps in range

### Debugging

- `-v, --verbose` - Verbose output
- `-vv` - Extra verbose (debug level)
- `--debug-voxels` - Export voxel grid visualization

**See [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) for complete options.**

## Documentation

### User Guides
- [Pipeline Architecture](docs/PIPELINE.md) - Complete 6-phase system overview
- [Phase Documentation](docs/phases/) - Detailed docs for each phase
- [Color Parameter Sweeps](docs/COLOR_PARAMETER_SWEEP.md) - Color matching optimization
- [BrickLink Purchasing](docs/PURCHASING.md) - Purchase optimization guide
- [Catalog Specification](docs/CATALOGS.md) - Creating custom part catalogs
- [CLI Reference](docs/CLI_REFERENCE.md) - Complete command-line options

### Technical Reference
- [Troubleshooting](docs/TROUBLESHOOTING.md) - Common issues and solutions
- [API Documentation](docs/API.md) - Python API for programmatic use
- [Contributing](docs/CONTRIBUTING.md) - Development guidelines

## Examples

### Baby Elephant (64 studs, with slopes)

```bash
rubric --mesh models/BabyElephant_GLB.glb \
       --catalog catalogs/popup.json \
       -o output/elephant/ \
       --studs 64 \
       --rotate-x 90 \
       -v
```

**Results:**
- Part count: 7,328 (71% reduction from baseline)
- Colors: 9 (from catalog)
- Slopes: 1,200+ placed
- Build time: ~12 seconds

### Rubik's Cube (32 studs, parameter sweep)

```bash
rubric --mesh models/rubiks_cube.glb \
       --catalog catalogs/basic_standard.json \
       -o output/rubiks_sweep/ \
       --studs 32 \
       --color-gray-threshold-range 5:20:5 \
       --color-sweep
```

**Results:**
- Generates 4 variants (thresholds: 5, 10, 15, 20)
- Comparison summary shows color distribution differences
- Allows visual selection of best match

## Performance

Typical processing times on modern hardware:

| Model Size | Voxelization | Phase 1-6 | Total |
|------------|--------------|-----------|-------|
| 32 studs   | 0.5s         | 2-4s      | ~5s   |
| 64 studs   | 2s           | 8-12s     | ~15s  |
| 128 studs  | 8s           | 30-60s    | ~70s  |

Memory usage scales with voxel count (O(n³) for n×n×n grid).

## Known Limitations

### Buildability
- Complex overhangs may require manual support adjustment
- Very thin features (<2 studs) may have stability issues
- Disconnected components need manual assembly planning

### Color Matching
- Limited by available LEGO colors (typically 9-30 in catalog)
- Perceptual matching optimizes for human perception, not exact RGB match
- Parameter sweeps recommended for critical color accuracy

### Part Availability
- Consolidation limited by catalog contents
- Some optimal parts may be rare/expensive on BrickLink
- Custom catalogs can restrict to owned parts

**See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for solutions.**

## Requirements

- Python 3.9+
- NumPy, SciPy (numerical operations)
- Trimesh (3D mesh processing)
- Pillow (texture handling)
- scikit-image (voxelization)
- OR-Tools (purchase optimization)

## License

[Specify license here]

## Credits

Developed by [Your Name/Organization]

Special thanks to:
- LDraw community for part specifications
- BrickLink for marketplace data
- Trimesh contributors for 3D processing tools

## Citation

If you use Rubric in research, please cite:

```bibtex
@software{rubric2024,
  title={Rubric: 3D Mesh to LEGO Converter},
  author={[Your Name]},
  year={2024},
  url={[Repository URL]}
}
```

## Support

- **Issues:** [GitHub Issues](link)
- **Discussions:** [GitHub Discussions](link)
- **Email:** [contact email]

---

**Status:** Active development | **Version:** 2.0 | **Last Updated:** 2024-02-25

