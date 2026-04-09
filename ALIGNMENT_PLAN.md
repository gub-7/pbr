The detailed plan provided outlines a comprehensive roadmap for developing and integrating a new 3D printing pipeline with a focus on Lego part placement and optimization. The plan is divided into six phases, each with specific tasks and milestones. Below is a summary of the key changes and additions, along with an implementation order summary:

### Key Changes

1. **Catalog Ingestion & Part Coverage (Phase A)**
   - Expand the catalog to include 30 categories.
   - Improve size inference from part names.
   - Create scripts to generate the catalog from CSVs.

2. **Color Support (Phase B)**
   - Expand the color palette.
   - Add missing BrickLink to LDraw color mappings.

3. **CLI Integration (Phase C)**
   - Add 16 new CLI flags.
   - Wire the `--mode` flag to the `SolverMode`.
   - Integrate the new pipeline into the CLI.

4. **Analysis Modules (Phase D)**
   - Implement bilateral symmetry detection.
   - Implement region labeling and MRF segmentation.
   - Implement primitive decomposition.

5. **Solver Activation (Phase E)**
   - Test the solver modules for integration and functionality.
   - Test the new pipeline with a small model.
   - Validate the solver output and optimize the build process.

6. **Polish & Full Integration (Phase F)**
   - Validate all parts and categories.
   - Integrate Phase 2 categories.
   - Update instructions to prevent the introduction of excluded parts.
   - Implement catalog caching.
   - Update tests and documentation.

### Implementation Order Summary

- **Phase A (3-5 days)**
  - Fix catalog type mapping (13 wrong entries).
  - Expand phase1 categories (5→30).
  - Expand known sizes.
  - Create generation catalog script.
  - Add name-parsing size inference.
  - Verify CSV parsing.
  - Wire catalog generation into CLI.

- **Phase B (2-3 days)**
  - Expand palette to ~80-100 colors.
  - Add missing BL→LDraw mappings.
  - Wire color weight CLI flags.

- **Phase C (3-5 days)**
  - Add 16 TDD CLI flags.
  - Wire `--mode` to `SolverMode`.
  - Add new pipeline path to `main()`.
  - Backward compatibility (`--legacy-packer`).

- **Phase D (5-7 days)**
  - Create `analysis/symmetry.py`.
  - Create `analysis/region_labeling.py`.
  - Create `analysis/primitives.py`.
  - Enable in `PipelineConfig`.

- **Phase E (5-8 days)**
  - Integration test solver modules.
  - Test `Pipeline.run()` on small model.
  - Validate solver output quality.
  - Enable surface/macro passes.
  - Add `ortools` dependency.

- **Phase F (5-7 days)**
  - Validate all 30 categories.
  - Add Phase 2 category support.
  - Instruction integration.
  - Catalog caching.
  - Update tests.
  - Update documentation.

### Critical Path

- **A → C → E (catalog → CLI wiring → solver activation)**

### Parallel Tracks

- **B (colors)** can be done alongside **A**.
- **D (analysis)** can be done alongside **C**.

### Conclusion

This roadmap provides a structured approach to implementing the new 3D printing pipeline, ensuring comprehensive functionality and compatibility with existing systems. By following these phases and implementation order, the development team can efficiently achieve the goal of a robust and high-quality pipeline.

