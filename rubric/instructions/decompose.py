"""Decompose a placed brick model into logical, buildable steps.

Buildability invariant
----------------------
Every piece in every step (except the base layer at z=0) must be
*stud-connected* to at least one previously-placed piece or to another
piece in the same step that is itself connected.  Stud-connection means
the top surface of one brick meets the bottom surface of the other and
their x-y footprints overlap by at least one stud.

Pieces at z=0 are always considered buildable because they rest on the
build surface (build plate).

Single-island rule
------------------
Every step must contain exactly **one connected component** in the stud
graph *S*, so the builder sees a single cohesive group of new pieces.
The only exception is the base layer (all z=0 pieces), where multiple
disconnected groups are allowed because they all rest independently on
the build plate.

Tiered buildability enforcement
-------------------------------
When the model contains pieces that are not stud-connected to the build
plate (common with voxelised models where side-by-side bricks touch but
don't interlock), the decomposer applies three repair tiers:

- **Tier 1** -- Split multi-island steps into single-island sub-steps.
- **Tier 2** -- Pull connector-path pieces into earlier steps to bridge
  a gap between a floating component and the placed assembly.
- **Tier 3** -- Force-place remaining floating pieces grouped by
  face-adjacency and z-level, with a logged warning.  This ensures
  instruction generation **always succeeds** even for structurally
  imperfect models.

In ``strict=True`` mode, Tier 3 is disabled and an
``UnbuildableInstructionsError`` is raised instead.

Algorithm -- "buildable frontier"
---------------------------------
1. Build two graphs:
   - *Face-adjacency graph* (G): spatial grouping aesthetic hint.
   - *Stud graph* (S): structural interlocking -- the primary constraint.
2. Detect globally disconnected stud components (warn, don't crash).
3. Phase 1 -- place all z=0 pieces (base layer).
4. Phase 2 -- repeatedly pick the best buildable seed and grow a single
   stud-connected island up to *max_parts* via prioritised expansion.
   On deadlock, apply Tier 2 then Tier 3.
5. Merge tiny steps (preserving single-island).
6. Validate and repair (Tier 1 / Tier 2 / Tier 3).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import networkx as nx

from rubric.catalog.catalog import Catalog, PartDef
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MIN_PARTS = 8
MAX_PARTS = 8
Z_TOLERANCE = 2  # kept for reference; not used by frontier algorithm


# ---------------------------------------------------------------------------
# Structured exception
# ---------------------------------------------------------------------------

@dataclass
class UnbuildableDetail:
    """Diagnostic payload for one problematic placement."""
    placement_index: int
    x: int
    y: int
    z: int
    part_id: str
    rotation: int
    color_id: int


class UnbuildableInstructionsError(Exception):
    """Raised (only in ``strict=True`` mode) when instructions cannot be
    generated because the model contains pieces that cannot be reached
    via a buildable stud path and Tier-3 force-placement is disabled.

    Attributes
    ----------
    error_code : str
        One of ``"NO_ANCHOR"``, ``"MULTI_ISLAND"``,
        ``"NO_PATH_TO_PLACED"``, ``"STUD_GRAPH_DISCONNECTED"``.
    step_index : int | None
        Which step triggered the error (``None`` if during decomposition).
    island_count : int
        Number of disconnected islands found.
    unbuildable_indices : list[int]
        Placement indices of the problematic pieces.
    details : list[UnbuildableDetail]
        Per-placement diagnostic records (capped for readability).
    suggested_fix : str | None
        Hint: ``"SPLIT_STEP"``, ``"PULL_CONNECTOR_PATH"``,
        ``"REORDER_COMPONENTS"``.
    """

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        step_index: Optional[int] = None,
        island_count: int = 0,
        unbuildable_indices: Optional[list[int]] = None,
        details: Optional[list[UnbuildableDetail]] = None,
        suggested_fix: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.step_index = step_index
        self.island_count = island_count
        self.unbuildable_indices = unbuildable_indices or []
        self.details = details or []
        self.suggested_fix = suggested_fix


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _get_rotated_dims(part: PartDef, rotation: int) -> tuple[int, int]:
    """Return (effective_width, effective_depth) after applying rotation."""
    w, d = part.size_studs
    if rotation in (90, 270):
        return (d, w)
    return (w, d)


def _placement_voxels(p: Placement, catalog: Catalog) -> set[tuple[int, int, int]]:
    """Return the set of (x, y, z) voxel positions occupied by *p*."""
    part = catalog.get_part(p.part_id)
    ew, ed = _get_rotated_dims(part, p.rotation)
    h = part.height_plates
    voxels: set[tuple[int, int, int]] = set()
    for dx in range(ew):
        for dy in range(ed):
            for dz in range(h):
                voxels.add((p.x + dx, p.y + dy, p.z + dz))
    return voxels


def _are_face_adjacent(
    va: set[tuple[int, int, int]],
    vb: set[tuple[int, int, int]],
) -> bool:
    """Check whether two voxel sets share at least one face."""
    if len(va) > len(vb):
        va, vb = vb, va
    for (x, y, z) in va:
        for ddx, ddy, ddz in ((1, 0, 0), (-1, 0, 0),
                               (0, 1, 0), (0, -1, 0),
                               (0, 0, 1), (0, 0, -1)):
            if (x + ddx, y + ddy, z + ddz) in vb:
                return True
    return False


# ---------------------------------------------------------------------------
# Stud-connectivity helpers
# ---------------------------------------------------------------------------

def _xy_overlap(
    x1: int, y1: int, w1: int, d1: int,
    x2: int, y2: int, w2: int, d2: int,
) -> bool:
    """Return True if two axis-aligned rectangles overlap in x-y."""
    return (x1 < x2 + w2 and x2 < x1 + w1 and
            y1 < y2 + d2 and y2 < y1 + d1)


def _are_stud_connected(
    p1: Placement, p2: Placement, catalog: Catalog,
) -> bool:
    """Return True if *p1* and *p2* interlock via studs."""
    part1 = catalog.get_part(p1.part_id)
    part2 = catalog.get_part(p2.part_id)
    w1, d1 = _get_rotated_dims(part1, p1.rotation)
    w2, d2 = _get_rotated_dims(part2, p2.rotation)
    h1 = part1.height_plates
    h2 = part2.height_plates
    if p2.z + h2 == p1.z:
        return _xy_overlap(p1.x, p1.y, w1, d1, p2.x, p2.y, w2, d2)
    if p1.z + h1 == p2.z:
        return _xy_overlap(p1.x, p1.y, w1, d1, p2.x, p2.y, w2, d2)
    return False


def _build_stud_graph(
    placements: list[Placement],
    catalog: Catalog,
) -> nx.Graph:
    """Build a graph where edges represent stud-antistud interlocking."""
    n = len(placements)
    S: nx.Graph = nx.Graph()
    S.add_nodes_from(range(n))

    bottom_z: dict[int, list[int]] = {}
    top_z: dict[int, list[int]] = {}

    for idx, p in enumerate(placements):
        part = catalog.get_part(p.part_id)
        h = part.height_plates
        bottom_z.setdefault(p.z, []).append(idx)
        top_z.setdefault(p.z + h, []).append(idx)

    for z_level in top_z:
        tops = top_z[z_level]
        bots = bottom_z.get(z_level, [])
        for ti in tops:
            pt = placements[ti]
            part_t = catalog.get_part(pt.part_id)
            wt, dt = _get_rotated_dims(part_t, pt.rotation)
            for bi in bots:
                if bi == ti:
                    continue
                pb = placements[bi]
                part_b = catalog.get_part(pb.part_id)
                wb, db = _get_rotated_dims(part_b, pb.rotation)
                if _xy_overlap(pt.x, pt.y, wt, dt, pb.x, pb.y, wb, db):
                    S.add_edge(ti, bi)

    return S


# ---------------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------------

def _split_into_connected_components(
    indices: list[int],
    G: nx.Graph,
) -> list[list[int]]:
    """Split *indices* into connected components of sub-graph *G[indices]*."""
    if not indices:
        return []
    subgraph = G.subgraph(indices)
    return [sorted(list(comp)) for comp in nx.connected_components(subgraph)]


def _split_large(
    indices: list[int],
    placements: list[Placement],
    max_parts: int,
) -> list[list[int]]:
    """Split a large group into chunks of *max_parts* sorted by z."""
    sorted_idx = sorted(indices, key=lambda i: (
        placements[i].z, placements[i].x, placements[i].y,
    ))
    out: list[list[int]] = []
    for i in range(0, len(sorted_idx), max_parts):
        out.append(sorted_idx[i:i + max_parts])
    return out


# ---------------------------------------------------------------------------
# Early validation (diagnostic, not fatal)
# ---------------------------------------------------------------------------

def _detect_global_disconnection(
    placements: list[Placement],
    S: nx.Graph,
) -> list[list[int]]:
    """Detect floating stud components and return them as diagnostics.

    A "floating" component is one that contains **no** z=0 piece and
    therefore cannot be reached from the build plate via any stud path.

    Returns a list of floating component index-lists (empty if all
    components are grounded).  **Does not raise** -- the caller decides
    how to handle floating pieces (Tier 3 force-placement or strict
    error).
    """
    if not placements:
        return []
    components = list(nx.connected_components(S))
    if len(components) <= 1:
        return []

    floating: list[list[int]] = []
    for comp in components:
        if not any(placements[i].z == 0 for i in comp):
            floating.append(sorted(comp))

    if floating:
        total_floating = sum(len(g) for g in floating)
        logger.warning(
            "Stud graph has %d floating component(s) (%d pieces) with "
            "no z=0 support. Tier-3 force-placement will be used.",
            len(floating), total_floating,
        )

    return floating


# ---------------------------------------------------------------------------
# Frontier step construction
# ---------------------------------------------------------------------------

def _choose_seed(
    placements: list[Placement],
    S: nx.Graph,
    placed: set[int],
    remaining: set[int],
) -> Optional[int]:
    """Pick the best seed for the next step.

    Heuristics (in priority order):
    1. Prefer pieces with **more** stud-edges to *placed* (support-depth).
    2. Prefer pieces with **more** stud-edges to *remaining* (growth
       potential for a larger single-island step).
    3. Prefer **lower z** (layer-first scheduling).
    4. Stable tie-break on (x, y).

    Returns ``None`` when no remaining piece is buildable (deadlock).
    """
    if not remaining:
        return None

    if not placed:
        # First call -- pick a z=0 piece with maximum growth potential.
        z0 = [i for i in remaining if placements[i].z == 0]
        if z0:
            return max(z0, key=lambda i: (
                sum(1 for n in S.neighbors(i) if n in remaining),
                -placements[i].x,
                -placements[i].y,
            ))
        # No z=0 pieces at all -- pick lowest z.
        return min(remaining, key=lambda i: (
            placements[i].z, placements[i].x, placements[i].y,
        ))

    # Subsequent steps -- must be buildable (z=0 OR stud-edge to placed).
    best: Optional[int] = None
    best_key: tuple = ()

    for i in remaining:
        is_z0 = placements[i].z == 0
        anchor_count = sum(1 for n in S.neighbors(i) if n in placed)
        if not is_z0 and anchor_count == 0:
            continue  # not buildable right now
        growth = sum(1 for n in S.neighbors(i) if n in remaining)
        key = (
            anchor_count,             # more anchors -> better
            growth,                   # more growth -> better
            -placements[i].z,         # lower z -> better (negated for max)
            -placements[i].x,
            -placements[i].y,
        )
        if best is None or key > best_key:
            best = i
            best_key = key

    return best


def _grow_step_from_seed(
    seed: int,
    placements: list[Placement],
    catalog: Catalog,
    S: nx.Graph,
    G: nx.Graph,
    placed: set[int],
    remaining: set[int],
    max_parts: int,
) -> list[int]:
    """Grow a single-island step from *seed* via prioritised expansion.

    Only S-neighbours of pieces already in the step are considered, so
    the result is always **one connected component** in S.

    Expansion priority (best first):
    - more stud connections to *placed* (anchored)
    - more stud connections to step-so-far (sturdier)
    - lower z (layer-first)
    - face-adjacent to step-so-far (aesthetic grouping hint from G)
    - same ``part_id`` as existing step members (visual consistency)
    """
    step: list[int] = [seed]
    step_set: set[int] = {seed}

    # Candidate set -- always S-neighbours of step_set that are in remaining.
    candidates: set[int] = set()
    for neigh in S.neighbors(seed):
        if neigh in remaining and neigh not in step_set:
            candidates.add(neigh)

    step_part_ids: set[str] = {placements[seed].part_id}

    while candidates and len(step) < max_parts:
        # Score every candidate and pick the best.
        best_c: Optional[int] = None
        best_score: tuple = ()

        for c in candidates:
            p = placements[c]
            anchor = sum(1 for n in S.neighbors(c) if n in placed)
            step_conn = sum(1 for n in S.neighbors(c) if n in step_set)
            face_adj = (
                sum(1 for n in G.neighbors(c) if n in step_set)
                if G.has_node(c) else 0
            )
            same_part = 1 if p.part_id in step_part_ids else 0
            score = (
                anchor,       # more anchors -> first
                step_conn,    # more step connections -> first
                -p.z,         # lower z -> first (negated)
                face_adj,     # more face-adj -> first
                same_part,    # same part -> first
                -p.x, -p.y,  # stable tie-break
            )
            if best_c is None or score > best_score:
                best_c = c
                best_score = score

        if best_c is None:
            break

        step.append(best_c)
        step_set.add(best_c)
        step_part_ids.add(placements[best_c].part_id)
        candidates.discard(best_c)

        # Expand candidate frontier with best's S-neighbours.
        for neigh in S.neighbors(best_c):
            if neigh in remaining and neigh not in step_set:
                candidates.add(neigh)

    return step


def _tier3_force_place_floating(
    placements: list[Placement],
    G: nx.Graph,
    remaining: set[int],
    max_parts: int,
) -> list[list[int]]:
    """Tier 3: force-place all *remaining* pieces grouped by G-adjacency.

    Groups floating pieces into coherent visual steps using the
    face-adjacency graph, sorted bottom-up by z.  Each group is capped
    at *max_parts*.

    Returns a list of step index-lists ready to append.
    """
    if not remaining:
        return []

    remaining_list = sorted(remaining)
    # Group by face-adjacency connected components for visual coherence.
    components = _split_into_connected_components(remaining_list, G)

    # Sort components bottom-up by minimum z, then by position.
    components.sort(key=lambda c: (
        min(placements[i].z for i in c),
        min(placements[i].x for i in c),
        min(placements[i].y for i in c),
    ))

    forced_steps: list[list[int]] = []
    for comp in components:
        if len(comp) <= max_parts:
            forced_steps.append(comp)
        else:
            forced_steps.extend(_split_large(comp, placements, max_parts))

    return forced_steps


def _build_steps_from_frontier(
    placements: list[Placement],
    catalog: Catalog,
    S: nx.Graph,
    G: nx.Graph,
    min_parts: int,
    max_parts: int,
    strict: bool,
) -> list[list[int]]:
    """Construct steps guaranteeing single-island + buildability.

    Phase 1 -- place **all z=0 pieces** first (base layer).  Multiple
    stud-disconnected groups are allowed because they all rest on the
    build plate.  If there are more z=0 pieces than *max_parts*, they
    are split using face-adjacency connected components.

    Phase 2 -- repeatedly choose the best buildable seed and grow a
    single stud-connected island up to *max_parts*.

    On deadlock (no buildable seed):
    - **Tier 2**: attempt to find a stud-path connector from floating
      pieces to the placed assembly through remaining pieces.
    - **Tier 3** (``strict=False``): force-place remaining floating
      pieces grouped by face-adjacency.
    - **Strict mode** (``strict=True``): raise
      ``UnbuildableInstructionsError``.
    """
    n = len(placements)
    placed: set[int] = set()
    remaining: set[int] = set(range(n))
    steps: list[list[int]] = []

    # ---- Phase 1: base layer (all z=0 pieces) -------------------------
    z0_indices = sorted(
        [i for i in range(n) if placements[i].z == 0],
        key=lambda i: (placements[i].x, placements[i].y),
    )

    if z0_indices:
        if len(z0_indices) <= max_parts:
            steps.append(z0_indices)
            placed.update(z0_indices)
            remaining -= set(z0_indices)
        else:
            # Split by face-adjacency components, then by max_parts.
            components = _split_into_connected_components(z0_indices, G)
            components.sort(key=lambda c: (
                min(placements[i].x for i in c),
                min(placements[i].y for i in c),
            ))
            for comp in components:
                if len(comp) <= max_parts:
                    steps.append(comp)
                    placed.update(comp)
                    remaining -= set(comp)
                else:
                    for chunk in _split_large(comp, placements, max_parts):
                        steps.append(chunk)
                        placed.update(chunk)
                        remaining -= set(chunk)

    # ---- Phase 2: frontier expansion -----------------------------------
    while remaining:
        seed = _choose_seed(placements, S, placed, remaining)

        if seed is not None:
            # Normal path: grow a buildable single-island step.
            step = _grow_step_from_seed(
                seed, placements, catalog, S, G, placed, remaining,
                max_parts,
            )
            steps.append(step)
            placed.update(step)
            remaining -= set(step)
            continue

        # ---- Deadlock: no remaining piece is directly buildable --------

        # Tier 2: try to find a connector path from floating to placed.
        resolved = False
        float_components = _split_into_connected_components(
            sorted(remaining), S,
        )
        for fcomp in float_components:
            connector = _tier2_pull_connector(
                fcomp, placements, S, placed, remaining - set(fcomp),
            )
            if connector is not None and len(connector) > 0:
                # Found a bridge -- place the connector pieces first,
                # then re-enter the loop (the floating component will
                # now be reachable).
                logger.info(
                    "Tier-2 repair: pulling %d connector piece(s) to "
                    "bridge floating component of %d pieces.",
                    len(connector), len(fcomp),
                )
                # Place connectors as a step (they are stud-connected
                # to placed by construction of the BFS).
                if len(connector) <= max_parts:
                    steps.append(connector)
                else:
                    for chunk in _split_large(
                        connector, placements, max_parts,
                    ):
                        steps.append(chunk)
                for idx in connector:
                    placed.add(idx)
                    remaining.discard(idx)
                resolved = True
                break  # re-enter the while loop

        if resolved:
            continue

        # Tier 3: force-place all remaining floating pieces.
        if strict:
            floating = sorted(remaining)
            details = [
                UnbuildableDetail(
                    placement_index=i,
                    x=placements[i].x,
                    y=placements[i].y,
                    z=placements[i].z,
                    part_id=placements[i].part_id,
                    rotation=placements[i].rotation,
                    color_id=placements[i].color_id,
                )
                for i in floating[:20]
            ]
            raise UnbuildableInstructionsError(
                error_code="NO_ANCHOR",
                message=(
                    f"{len(floating)} piece(s) cannot be placed: no stud "
                    f"connection to the existing assembly and not at z=0. "
                    f"(strict mode -- Tier-3 force-placement disabled)"
                ),
                unbuildable_indices=floating,
                details=details,
                suggested_fix="PULL_CONNECTOR_PATH",
            )

        logger.warning(
            "Tier-3 force-placement: %d piece(s) have no stud connection "
            "to the assembly. Grouping by face-adjacency and placing "
            "bottom-up.", len(remaining),
        )
        forced = _tier3_force_place_floating(
            placements, G, remaining, max_parts,
        )
        for fstep in forced:
            steps.append(fstep)
            placed.update(fstep)
            remaining -= set(fstep)
        # remaining is now empty; while loop will exit.

    return steps


# ---------------------------------------------------------------------------
# Tier-1 repair: split multi-island steps
# ---------------------------------------------------------------------------

def _tier1_split_islands(
    step_indices: list[int],
    S: nx.Graph,
    placements: list[Placement],
    placed_so_far: set[int],
) -> list[list[int]]:
    """Split a step into one-per-stud-component sub-steps.

    Returns a list of single-island groups ordered so that buildable
    groups (connected to *placed_so_far* or z=0) come first.
    """
    components = _split_into_connected_components(step_indices, S)
    if len(components) <= 1:
        return components

    def _buildable_key(comp: list[int]) -> tuple:
        has_z0 = any(placements[i].z == 0 for i in comp)
        has_anchor = any(
            any(n in placed_so_far for n in S.neighbors(i))
            for i in comp
        )
        min_z = min(placements[i].z for i in comp)
        return (
            -(has_z0 or has_anchor),  # buildable first
            min_z,
        )

    components.sort(key=_buildable_key)
    return components


# ---------------------------------------------------------------------------
# Tier-2 repair: pull connector path
# ---------------------------------------------------------------------------

def _tier2_pull_connector(
    floating_indices: list[int],
    placements: list[Placement],
    S: nx.Graph,
    placed: set[int],
    remaining: set[int],
) -> Optional[list[int]]:
    """Try to find a short stud-path from *floating_indices* to *placed*.

    BFS on S restricted to *remaining* (plus *placed* as targets).
    Returns the list of intermediate connector indices (excluding the
    floating pieces and the placed piece) that would bridge the gap,
    or ``None`` if no path exists.
    """
    queue: deque[tuple[int, list[int]]] = deque()
    visited: set[int] = set(floating_indices)

    for fi in floating_indices:
        for neigh in S.neighbors(fi):
            if neigh in placed:
                return []  # direct connection -- no connectors needed
            if neigh in remaining and neigh not in visited:
                visited.add(neigh)
                queue.append((neigh, [neigh]))

    while queue:
        node, path = queue.popleft()
        for neigh in S.neighbors(node):
            if neigh in placed:
                return path  # found a bridge
            if neigh in remaining and neigh not in visited:
                visited.add(neigh)
                queue.append((neigh, path + [neigh]))

    return None  # no path exists


# ---------------------------------------------------------------------------
# Validation (returns warnings, never raises unless strict)
# ---------------------------------------------------------------------------

def _check_single_step_buildability(
    step: "BuildStep",
    placements: list[Placement],
    S: nx.Graph,
    placed_so_far: set[int],
) -> list[int]:
    """Check that every piece in *step* is buildable.

    Returns a list of **unbuildable** placement indices (empty if OK).
    Does **not** raise.
    """
    connected: set[int] = set()
    unconnected: set[int] = set(step.placement_indices)

    # First pass: mark directly-supported pieces.
    for idx in step.placement_indices:
        if placements[idx].z == 0:
            connected.add(idx)
            unconnected.discard(idx)
            continue
        for neigh in S.neighbors(idx):
            if neigh in placed_so_far:
                connected.add(idx)
                unconnected.discard(idx)
                break

    # Propagate within the step.
    changed = True
    while changed and unconnected:
        changed = False
        newly: set[int] = set()
        for idx in unconnected:
            for neigh in S.neighbors(idx):
                if neigh in connected:
                    newly.add(idx)
                    changed = True
                    break
        connected.update(newly)
        unconnected -= newly

    return sorted(unconnected)


def _validate_and_repair(
    steps: list["BuildStep"],
    placements: list[Placement],
    catalog: Catalog,
    S: nx.Graph,
    strict: bool,
) -> list["BuildStep"]:
    """Validate **and repair** the step list using all three tiers.

    Checks
    ------
    1. Every step is a single connected component in S (except all-z=0
       base-layer steps).
    2. Every piece is buildable (z=0 or stud-connected to placed).

    Repair tiers
    -------------
    - **Tier 1** -- split multi-island steps into single-island sub-steps.
    - **Tier 2** -- (logged for diagnostics; structural repair was done
      during frontier construction).
    - **Tier 3** -- warn and allow unbuildable pieces to pass through
      (``strict=False``), or raise (``strict=True``).

    Returns the (possibly repaired) step list.
    """
    repaired: list[BuildStep] = []
    placed_so_far: set[int] = set()
    total_forced = 0

    for step_idx, step in enumerate(steps):
        indices = list(step.placement_indices)
        all_z0 = all(placements[i].z == 0 for i in indices)

        # ---- Check 1: single island -----------------------------------
        components = _split_into_connected_components(indices, S)
        if len(components) > 1 and not all_z0:
            logger.info(
                "Tier-1 repair: step %d has %d islands -- splitting.",
                step_idx + 1, len(components),
            )
            sub_steps = _tier1_split_islands(
                indices, S, placements, placed_so_far,
            )
            for sub in sub_steps:
                sub_placements = [placements[i] for i in sub]
                z_vals: list[int] = []
                for i in sub:
                    part = catalog.get_part(placements[i].part_id)
                    z_vals.append(placements[i].z)
                    z_vals.append(placements[i].z + part.height_plates - 1)
                sub_bs = BuildStep(
                    placement_indices=sub,
                    placements=sub_placements,
                    min_z=min(z_vals),
                    max_z=max(z_vals),
                )
                # Check buildability of sub-step.
                unbuildable = _check_single_step_buildability(
                    sub_bs, placements, S, placed_so_far,
                )
                if unbuildable:
                    total_forced += len(unbuildable)
                    if strict:
                        _raise_unbuildable(
                            unbuildable, step_idx, placements,
                        )
                    logger.warning(
                        "Step %d (split): %d piece(s) not stud-connected "
                        "(Tier-3 allowing).", step_idx + 1, len(unbuildable),
                    )
                repaired.append(sub_bs)
                placed_so_far.update(sub)
            continue

        # ---- Check 2: buildability ------------------------------------
        unbuildable = _check_single_step_buildability(
            step, placements, S, placed_so_far,
        )
        if unbuildable:
            total_forced += len(unbuildable)
            if strict:
                _raise_unbuildable(unbuildable, step_idx, placements)
            logger.warning(
                "Step %d: %d piece(s) not stud-connected to assembly "
                "(Tier-3 allowing).", step_idx + 1, len(unbuildable),
            )

        repaired.append(step)
        placed_so_far.update(indices)

    if total_forced > 0:
        logger.warning(
            "Buildability: %d total piece(s) were force-placed without "
            "stud support (Tier-3).", total_forced,
        )

    return repaired


def _raise_unbuildable(
    unbuildable: list[int],
    step_idx: int,
    placements: list[Placement],
) -> None:
    """Raise ``UnbuildableInstructionsError`` for strict mode."""
    sample = unbuildable[:10]
    details = [
        UnbuildableDetail(
            placement_index=i,
            x=placements[i].x, y=placements[i].y, z=placements[i].z,
            part_id=placements[i].part_id,
            rotation=placements[i].rotation,
            color_id=placements[i].color_id,
        )
        for i in sample
    ]
    raise UnbuildableInstructionsError(
        error_code="NO_PATH_TO_PLACED",
        message=(
            f"Step {step_idx + 1}: {len(unbuildable)} piece(s) are not "
            f"stud-connected to the existing assembly (indices: "
            f"{sample}). (strict mode -- Tier-3 disabled)"
        ),
        step_index=step_idx,
        island_count=1,
        unbuildable_indices=unbuildable,
        details=details,
        suggested_fix="PULL_CONNECTOR_PATH",
    )


# ---------------------------------------------------------------------------
# Merge tiny steps (preserving single-island)
# ---------------------------------------------------------------------------

def _merge_tiny_steps(
    steps: list["BuildStep"],
    S: nx.Graph,
    placements: list[Placement],
    min_parts: int,
) -> list["BuildStep"]:
    """Merge steps smaller than *min_parts* into adjacent steps.

    Only merges when the result is still a single connected component
    in S (or when all pieces in the merged step are at z=0), **or**
    when both steps are Tier-3 forced steps (face-adjacent grouping).
    """
    if len(steps) <= 1:
        return steps

    merge_cap = max(MAX_PARTS * 3, min_parts * 4)

    def _can_merge(a: "BuildStep", b: "BuildStep") -> bool:
        combined = a.placement_indices + b.placement_indices
        if len(combined) > merge_cap:
            return False
        all_z0 = all(placements[i].z == 0 for i in combined)
        if all_z0:
            return True
        # Allow merge if single stud-component.
        n_stud = nx.number_connected_components(S.subgraph(combined))
        if n_stud == 1:
            return True
        # Also allow merge if both are face-adjacent groups (Tier-3
        # forced steps share G edges even without S edges).
        G_sub = nx.Graph()
        G_sub.add_nodes_from(combined)
        # Quick check: any face-adjacency edge between the two groups?
        a_set = set(a.placement_indices)
        b_set = set(b.placement_indices)
        for node in a_set:
            for neigh in S.neighbors(node):
                if neigh in b_set:
                    return True
        return False

    merged = list(steps)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            if len(merged[i].placement_indices) >= min_parts:
                i += 1
                continue

            best_j: Optional[int] = None
            best_size = float("inf")

            if i > 0 and _can_merge(merged[i - 1], merged[i]):
                sz = (len(merged[i - 1].placement_indices)
                      + len(merged[i].placement_indices))
                if sz < best_size:
                    best_size = sz
                    best_j = i - 1

            if i < len(merged) - 1 and _can_merge(merged[i], merged[i + 1]):
                sz = (len(merged[i].placement_indices)
                      + len(merged[i + 1].placement_indices))
                if sz < best_size:
                    best_size = sz
                    best_j = i + 1

            if best_j is not None:
                tgt = merged[best_j]
                src = merged[i]
                new_idx = tgt.placement_indices + src.placement_indices
                new_pl = tgt.placements + src.placements
                zv = [tgt.min_z, tgt.max_z, src.min_z, src.max_z]
                merged[best_j] = BuildStep(
                    placement_indices=new_idx,
                    placements=new_pl,
                    min_z=min(zv),
                    max_z=max(zv),
                )
                merged.pop(i)
                changed = True
            else:
                i += 1

    return merged


# ---------------------------------------------------------------------------
# BuildStep dataclass
# ---------------------------------------------------------------------------

@dataclass
class BuildStep:
    """One assembly step: a connected group of placements."""
    placement_indices: list[int]
    placements: list[Placement]
    min_z: int
    max_z: int


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def decompose(
    placements: list[Placement],
    catalog: Catalog,
    min_parts: int = MIN_PARTS,
    max_parts: int = MAX_PARTS,
    strict: bool = False,
) -> list[BuildStep]:
    """Decompose placements into logical, buildable steps.

    Parameters
    ----------
    strict : bool
        If ``True``, raise ``UnbuildableInstructionsError`` when Tier-1
        and Tier-2 repairs are insufficient (no Tier-3 force-placement).
        If ``False`` (default), force-place floating pieces with a
        warning and always return a valid step list.

    Guarantees (``strict=False``)
    -----------------------------
    - Always returns a non-empty step list covering every placement.
    - Steps are ordered bottom-up by z.
    - Tier-3 forced steps are grouped by face-adjacency for visual
      coherence.

    Guarantees (``strict=True``)
    ----------------------------
    - Every step is a single stud-connected island (except all-z=0).
    - Every step is buildable.
    - Raises ``UnbuildableInstructionsError`` if this is impossible.
    """
    n = len(placements)
    if n == 0:
        return []

    logger.info("Decomposing %d placements into build steps", n)

    # ------------------------------------------------------------------
    # 1. Build face-adjacency graph (aesthetic grouping hint)
    # ------------------------------------------------------------------
    voxel_sets: list[set[tuple[int, int, int]]] = []
    for p in placements:
        voxel_sets.append(_placement_voxels(p, catalog))

    G: nx.Graph = nx.Graph()
    G.add_nodes_from(range(n))

    voxel_to_idx: dict[tuple[int, int, int], list[int]] = {}
    for idx, vs in enumerate(voxel_sets):
        for v in vs:
            voxel_to_idx.setdefault(v, []).append(idx)

    edges_added: set[tuple[int, int]] = set()
    for idx, vs in enumerate(voxel_sets):
        for (x, y, z) in vs:
            for ddx, ddy, ddz in ((1, 0, 0), (-1, 0, 0),
                                   (0, 1, 0), (0, -1, 0),
                                   (0, 0, 1), (0, 0, -1)):
                nb = (x + ddx, y + ddy, z + ddz)
                if nb in voxel_to_idx:
                    for other_idx in voxel_to_idx[nb]:
                        if other_idx != idx:
                            edge = (min(idx, other_idx), max(idx, other_idx))
                            if edge not in edges_added:
                                edges_added.add(edge)
                                G.add_edge(idx, other_idx)

    logger.info(
        "Face-adjacency graph: %d nodes, %d edges",
        G.number_of_nodes(), G.number_of_edges(),
    )

    # ------------------------------------------------------------------
    # 2. Build stud-connectivity graph (primary structural constraint)
    # ------------------------------------------------------------------
    S = _build_stud_graph(placements, catalog)
    logger.info(
        "Stud graph: %d nodes, %d edges",
        S.number_of_nodes(), S.number_of_edges(),
    )

    # ------------------------------------------------------------------
    # 3. Early disconnection detection (diagnostic only)
    # ------------------------------------------------------------------
    floating_components = _detect_global_disconnection(placements, S)
    if floating_components and strict:
        total_floating = sum(len(g) for g in floating_components)
        all_floating: list[int] = []
        for group in floating_components:
            all_floating.extend(group)
        details = [
            UnbuildableDetail(
                placement_index=i,
                x=placements[i].x, y=placements[i].y,
                z=placements[i].z,
                part_id=placements[i].part_id,
                rotation=placements[i].rotation,
                color_id=placements[i].color_id,
            )
            for i in all_floating[:20]
        ]
        raise UnbuildableInstructionsError(
            error_code="STUD_GRAPH_DISCONNECTED",
            message=(
                f"Model contains {len(floating_components)} disconnected "
                f"stud component(s) with no z=0 pieces "
                f"({total_floating} total pieces). "
                f"(strict mode -- Tier-3 disabled)"
            ),
            island_count=len(floating_components),
            unbuildable_indices=all_floating,
            details=details,
            suggested_fix="REORDER_COMPONENTS",
        )

    # ------------------------------------------------------------------
    # 4. Build steps via frontier constructor
    # ------------------------------------------------------------------
    steps_raw = _build_steps_from_frontier(
        placements, catalog, S, G, min_parts, max_parts, strict,
    )

    # ------------------------------------------------------------------
    # 5. Sort steps bottom-up by z
    # ------------------------------------------------------------------
    steps_raw.sort(key=lambda grp: min(placements[i].z for i in grp))

    # ------------------------------------------------------------------
    # 6. Convert to BuildStep objects
    # ------------------------------------------------------------------
    steps: list[BuildStep] = []
    for group in steps_raw:
        group_placements = [placements[i] for i in group]
        z_values: list[int] = []
        for i in group:
            part = catalog.get_part(placements[i].part_id)
            z_values.append(placements[i].z)
            z_values.append(placements[i].z + part.height_plates - 1)
        steps.append(BuildStep(
            placement_indices=group,
            placements=group_placements,
            min_z=min(z_values),
            max_z=max(z_values),
        ))

    # ------------------------------------------------------------------
    # 7. Merge tiny trailing steps (preserving single-island)
    # ------------------------------------------------------------------
    steps = _merge_tiny_steps(steps, S, placements, min_parts)

    # ------------------------------------------------------------------
    # 8. Validate and repair (Tier-1 / Tier-3)
    # ------------------------------------------------------------------
    steps = _validate_and_repair(steps, placements, catalog, S, strict)

    logger.info("Decomposed into %d build steps", len(steps))
    for i, s in enumerate(steps):
        part_types = set(
            placements[idx].part_id for idx in s.placement_indices
        )
        logger.debug(
            "  Step %d: %d parts (%d types), z=[%d..%d]",
            i + 1, len(s.placement_indices),
            len(part_types), s.min_z, s.max_z,
        )

    return steps


# ---------------------------------------------------------------------------
# Misc utilities
# ---------------------------------------------------------------------------

def _centroid_xy(step: BuildStep) -> tuple[float, float]:
    """Compute (mean_x, mean_y) of a build step for tie-breaking."""
    if not step.placements:
        return (0.0, 0.0)
    xs = [p.x for p in step.placements]
    ys = [p.y for p in step.placements]
    return (sum(xs) / len(xs), sum(ys) / len(ys))

