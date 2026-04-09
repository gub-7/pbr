"""PlacementGrid: Authoritative placement state for the multi-pass pipeline.

Tracks three co-indexed 3D grids:
- occupied: bool — is this voxel claimed by any part?
- part_idx: int32 — index into placements list (-1 = empty)
- color_id: int16 — LDraw color at this voxel (-1 = uncolored)

This is the central mutable state shared across all pipeline phases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog, PartDef
    from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)


@dataclass
class PlacementGrid:
    """Authoritative placement state for the multi-pass pipeline.

    Tracks three co-indexed 3D grids:
    - occupied: bool — is this voxel claimed by any part?
    - part_idx: int32 — index into placements list (-1 = empty)
    - color_id: int16 — LDraw color at this voxel (-1 = uncolored)

    Parameters
    ----------
    shape : tuple[int, int, int]
        Grid dimensions (nx, ny, nz) in studs × studs × plates
    occupied : np.ndarray
        Boolean array (nx, ny, nz) — True if voxel is claimed
    part_idx : np.ndarray
        int32 array (nx, ny, nz) — index into placements list, -1 if empty
    color_id : np.ndarray
        int16 array (nx, ny, nz) — LDraw color code, -1 if uncolored
    placements : list[Placement]
        List of all placements. Index corresponds to part_idx values.
        Removed placements are set to None.
    """

    shape: tuple[int, int, int]
    occupied: np.ndarray  # bool (nx, ny, nz)
    part_idx: np.ndarray  # int32 (nx, ny, nz), -1 = empty
    color_id: np.ndarray  # int16 (nx, ny, nz), -1 = uncolored
    placements: list[Placement | None] = field(default_factory=list)
    _next_idx: int = 0

    @classmethod
    def from_shape(cls, shape: tuple[int, int, int]) -> PlacementGrid:
        """Create an empty PlacementGrid with the given shape.

        Parameters
        ----------
        shape : tuple[int, int, int]
            Grid dimensions (nx, ny, nz)

        Returns
        -------
        PlacementGrid
            Empty grid ready for placements
        """
        nx, ny, nz = shape
        return cls(
            shape=shape,
            occupied=np.zeros((nx, ny, nz), dtype=bool),
            part_idx=np.full((nx, ny, nz), -1, dtype=np.int32),
            color_id=np.full((nx, ny, nz), -1, dtype=np.int16),
            placements=[],
            _next_idx=0,
        )

    def place(self, p: Placement, catalog: Catalog) -> int:
        """Place a part in the grid.

        Parameters
        ----------
        p : Placement
            The placement to add
        catalog : Catalog
            Part catalog for looking up part definitions

        Returns
        -------
        int
            Index of the placed part in the placements list

        Raises
        ------
        ValueError
            If the placement would collide with existing parts or exceed grid bounds
        """
        from rubric.pack.pack_1x1 import Placement

        part = catalog.get_part(p.part_id)

        # Get rotated dimensions
        w, d = self._get_rotated_dims(part, p.rotation)
        h = part.height_plates

        # Bounds check
        if p.x < 0 or p.y < 0 or p.z < 0:
            raise ValueError(f"Placement at ({p.x}, {p.y}, {p.z}) has negative coordinates")

        if p.x + w > self.shape[0] or p.y + d > self.shape[1] or p.z + h > self.shape[2]:
            raise ValueError(
                f"Placement {p.part_id} at ({p.x}, {p.y}, {p.z}) with size "
                f"({w}, {d}, {h}) exceeds grid bounds {self.shape}"
            )

        # Collision check
        region = self.occupied[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h]
        if region.any():
            raise ValueError(
                f"Placement {p.part_id} at ({p.x}, {p.y}, {p.z}) collides with existing parts"
            )

        # Place the part
        idx = self._next_idx
        self.placements.append(p)
        self._next_idx += 1

        # Update grids
        self.occupied[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = True
        self.part_idx[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = idx
        self.color_id[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = p.color_id

        return idx

    def remove(self, idx: int, catalog: Catalog) -> Placement:
        """Remove a part by index.

        Parameters
        ----------
        idx : int
            Index of the part to remove
        catalog : Catalog
            Part catalog for looking up part definitions

        Returns
        -------
        Placement
            The removed placement

        Raises
        ------
        ValueError
            If the index is invalid or the part was already removed
        """
        if idx < 0 or idx >= len(self.placements):
            raise ValueError(f"Invalid placement index: {idx}")

        p = self.placements[idx]
        if p is None:
            raise ValueError(f"Placement at index {idx} was already removed")

        part = catalog.get_part(p.part_id)
        w, d = self._get_rotated_dims(part, p.rotation)
        h = part.height_plates

        # Clear grids
        self.occupied[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = False
        self.part_idx[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = -1
        self.color_id[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = -1

        # Mark as removed
        self.placements[idx] = None

        return p

    def can_place(
        self, part_id: str, x: int, y: int, z: int, rotation: int, catalog: Catalog
    ) -> bool:
        """Check if a part can be placed at the given position.

        Parameters
        ----------
        part_id : str
            Part ID from catalog
        x, y, z : int
            Position to check
        rotation : int
            Rotation angle in degrees
        catalog : Catalog
            Part catalog

        Returns
        -------
        bool
            True if the part can be placed without collision or bounds violation
        """
        part = catalog.get_part(part_id)
        w, d = self._get_rotated_dims(part, rotation)
        h = part.height_plates

        # Bounds check
        if x < 0 or y < 0 or z < 0:
            return False
        if x + w > self.shape[0] or y + d > self.shape[1] or z + h > self.shape[2]:
            return False

        # Collision check
        region = self.occupied[x : x + w, y : y + d, z : z + h]
        return not region.any()

    def has_support(self, x: int, y: int, z: int, w: int, d: int) -> bool:
        """Check if a part has support below it.

        A part is supported if:
        - It's on the ground (z == 0), OR
        - At least one voxel directly below its footprint is occupied

        Parameters
        ----------
        x, y, z : int
            Position of the part
        w, d : int
            Width and depth of the part in studs

        Returns
        -------
        bool
            True if the part has support
        """
        if z == 0:
            return True  # Ground support

        # Check if any voxel at z-1 in the footprint is occupied
        below = self.occupied[x : x + w, y : y + d, z - 1]
        return below.any()

    def voxels_of(self, idx: int, catalog: Catalog) -> list[tuple[int, int, int]]:
        """Return all (x, y, z) voxels occupied by placement idx.

        Parameters
        ----------
        idx : int
            Index of the placement
        catalog : Catalog
            Part catalog

        Returns
        -------
        list[tuple[int, int, int]]
            List of (x, y, z) coordinates occupied by the part
        """
        if idx < 0 or idx >= len(self.placements):
            return []

        p = self.placements[idx]
        if p is None:
            return []

        part = catalog.get_part(p.part_id)
        w, d = self._get_rotated_dims(part, p.rotation)
        h = part.height_plates

        voxels = []
        for dx in range(w):
            for dy in range(d):
                for dz in range(h):
                    voxels.append((p.x + dx, p.y + dy, p.z + dz))

        return voxels

    def color_at(self, x: int, y: int, z: int) -> int:
        """Return color_id at voxel, or -1 if out of bounds or uncolored.

        Parameters
        ----------
        x, y, z : int
            Voxel coordinates

        Returns
        -------
        int
            LDraw color code, or -1 if uncolored/out of bounds
        """
        if x < 0 or y < 0 or z < 0:
            return -1
        if x >= self.shape[0] or y >= self.shape[1] or z >= self.shape[2]:
            return -1

        return int(self.color_id[x, y, z])

    def set_color(self, idx: int, color_id: int, catalog: Catalog) -> None:
        """Set color for all voxels of a placement.

        Parameters
        ----------
        idx : int
            Index of the placement
        color_id : int
            LDraw color code
        catalog : Catalog
            Part catalog
        """
        if idx < 0 or idx >= len(self.placements):
            raise ValueError(f"Invalid placement index: {idx}")

        p = self.placements[idx]
        if p is None:
            raise ValueError(f"Placement at index {idx} was already removed")

        part = catalog.get_part(p.part_id)
        w, d = self._get_rotated_dims(part, p.rotation)
        h = part.height_plates

        # Update color grid
        self.color_id[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = color_id

        # Update the placement itself with new color
        from rubric.pack.pack_1x1 import Placement

        self.placements[idx] = Placement(
            part_id=p.part_id,
            x=p.x,
            y=p.y,
            z=p.z,
            rotation=p.rotation,
            color_id=color_id,
        )

    def find_exposed_surface(self) -> np.ndarray:
        """Return bool grid: True where occupied voxel has ≥1 unoccupied neighbor.

        A voxel is considered exposed if it is occupied and has at least one
        unoccupied neighbor in the 6-connected (face-adjacent) neighborhood.

        Returns
        -------
        np.ndarray
            Boolean array of shape (nx, ny, nz) with True at exposed surface voxels
        """
        nx, ny, nz = self.shape
        exposed = np.zeros((nx, ny, nz), dtype=bool)

        # Check each of the 6 directions
        # +X direction
        exposed[:-1, :, :] |= self.occupied[:-1, :, :] & ~self.occupied[1:, :, :]
        # -X direction
        exposed[1:, :, :] |= self.occupied[1:, :, :] & ~self.occupied[:-1, :, :]
        # +Y direction
        exposed[:, :-1, :] |= self.occupied[:, :-1, :] & ~self.occupied[:, 1:, :]
        # -Y direction
        exposed[:, 1:, :] |= self.occupied[:, 1:, :] & ~self.occupied[:, :-1, :]
        # +Z direction
        exposed[:, :, :-1] |= self.occupied[:, :, :-1] & ~self.occupied[:, :, 1:]
        # -Z direction
        exposed[:, :, 1:] |= self.occupied[:, :, 1:] & ~self.occupied[:, :, :-1]

        # Also consider grid boundaries as exposed
        exposed[0, :, :] |= self.occupied[0, :, :]
        exposed[-1, :, :] |= self.occupied[-1, :, :]
        exposed[:, 0, :] |= self.occupied[:, 0, :]
        exposed[:, -1, :] |= self.occupied[:, -1, :]
        exposed[:, :, 0] |= self.occupied[:, :, 0]
        exposed[:, :, -1] |= self.occupied[:, :, -1]

        return exposed

    def to_placement_list(self) -> list[Placement]:
        """Return current placements (excluding removed ones).

        Returns
        -------
        list[Placement]
            List of all non-removed placements
        """
        from rubric.pack.pack_1x1 import Placement

        return [p for p in self.placements if p is not None]

    def rebuild_from_placements(self, placements: list[Placement], catalog: Catalog) -> None:
        """Clear and rebuild all grids from a placement list.

        Parameters
        ----------
        placements : list[Placement]
            List of placements to rebuild from
        catalog : Catalog
            Part catalog
        """
        # Clear all grids
        self.occupied.fill(False)
        self.part_idx.fill(-1)
        self.color_id.fill(-1)
        self.placements.clear()
        self._next_idx = 0

        # Re-place all parts
        for p in placements:
            self.place(p, catalog)

    def _get_rotated_dims(self, part: PartDef, rotation: int) -> tuple[int, int]:
        """Get the rotated dimensions of a part.

        Parameters
        ----------
        part : PartDef
            Part definition
        rotation : int
            Rotation angle in degrees

        Returns
        -------
        tuple[int, int]
            (width, depth) after rotation
        """
        w, d = part.width, part.depth
        if rotation in (90, 270):
            w, d = d, w
        return w, d

    def get_stats(self) -> dict[str, int | float]:
        """Get statistics about the current grid state.

        Returns
        -------
        dict[str, int | float]
            Statistics including:
            - n_placements: number of active placements
            - n_occupied: number of occupied voxels
            - n_total: total number of voxels
            - occupancy_pct: percentage of occupied voxels
            - n_colors: number of unique colors used
        """
        active_placements = [p for p in self.placements if p is not None]
        n_occupied = int(self.occupied.sum())
        n_total = int(np.prod(self.shape))
        occupancy_pct = 100.0 * n_occupied / n_total if n_total > 0 else 0.0

        # Count unique colors (excluding -1)
        unique_colors = np.unique(self.color_id[self.occupied])
        n_colors = int(np.sum(unique_colors >= 0))

        return {
            "n_placements": len(active_placements),
            "n_occupied": n_occupied,
            "n_total": n_total,
            "occupancy_pct": occupancy_pct,
            "n_colors": n_colors,
        }

