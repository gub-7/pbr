"""Build instructions generator for LEGO models.

Produces a PDF booklet with step-by-step assembly instructions,
including 3D isometric renders of each build step, parts keys,
a cover page, and a full bill of materials.
"""

from __future__ import annotations

from rubric.instructions.decompose import UnbuildableInstructionsError
from rubric.instructions.generate import generate_instructions

__all__ = ["generate_instructions", "UnbuildableInstructionsError"]

