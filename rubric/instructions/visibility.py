"""Visibility analysis for camera angle selection in instruction rendering.

This module provides functions to analyze brick visibility from different camera angles
and select optimal viewing angles for build instructions.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rubric.catalog.catalog import Catalog
    from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)


def compute_visibility_score(
    new_placements: list[Placement],
    context_placements: list[Placement],
    catalog: Catalog,
    azimuth: float,
    elevation: float = 30.0,
) -> float:
    """Compute visibility score for new placements from a given camera angle.

    The score represents how many faces of new bricks are visible from the camera.
    Higher scores indicate better visibility.

    Parameters
    ----------
    new_placements : list[Placement]
        Placements being added in this step (highlighted)
    context_placements : list[Placement]
        Previously placed bricks (context)
    catalog : Catalog
        Part catalog
    azimuth : float
        Camera azimuth angle in degrees (0-360)
    elevation : float
        Camera elevation angle in degrees (default: 30)

    Returns
    -------
    float
        Visibility score (0-1, higher is better)
    """
    if not new_placements:
        return 0.0

    # Convert angles to radians
    az_rad = math.radians(azimuth)
    el_rad = math.radians(elevation)

    # Camera direction vector
    cam_x = math.cos(el_rad) * math.cos(az_rad)
    cam_y = math.cos(el_rad) * math.sin(az_rad)
    cam_z = math.sin(el_rad)
    cam_dir = np.array([cam_x, cam_y, cam_z])

    # Build occupancy grid for occlusion checking
    # Find bounds
    all_placements = new_placements + context_placements
    if not all_placements:
        return 1.0

    max_x = max(p.x + catalog.get_part(p.part_id).width for p in all_placements)
    max_y = max(p.y + catalog.get_part(p.part_id).depth for p in all_placements)
    max_z = max(p.z + catalog.get_part(p.part_id).height_plates for p in all_placements)

    # Create occupancy grid (simplified - just mark occupied voxels)
    occupied = np.zeros((max_x + 1, max_y + 1, max_z + 1), dtype=bool)

    for p in context_placements:
        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        h = part.height_plates
        if p.rotation in (90, 270):
            w, d = d, w
        occupied[p.x : p.x + w, p.y : p.y + d, p.z : p.z + h] = True

    # Compute visibility for each new placement
    visible_faces = 0
    total_faces = 0

    for p in new_placements:
        part = catalog.get_part(p.part_id)
        w, d = part.width, part.depth
        h = part.height_plates
        if p.rotation in (90, 270):
            w, d = d, w

        # Center of this brick
        cx = p.x + w / 2.0
        cy = p.y + d / 2.0
        cz = p.z + h / 2.0

        # Check 6 faces of the brick
        faces = [
            (np.array([1, 0, 0]), (p.x + w, cy, cz)),  # +X face
            (np.array([-1, 0, 0]), (p.x, cy, cz)),     # -X face
            (np.array([0, 1, 0]), (cx, p.y + d, cz)),  # +Y face
            (np.array([0, -1, 0]), (cx, p.y, cz)),     # -Y face
            (np.array([0, 0, 1]), (cx, cy, p.z + h)),  # +Z face (top)
            (np.array([0, 0, -1]), (cx, cy, p.z)),     # -Z face (bottom)
        ]

        for face_normal, face_center in faces:
            total_faces += 1

            # Is this face facing the camera?
            # Dot product > 0 means face is pointing toward camera
            facing_camera = np.dot(face_normal, cam_dir) < 0  # Negative because normal points outward

            if not facing_camera:
                continue

            # Simple occlusion check: is the face center occluded by context bricks?
            fx, fy, fz = face_center
            fx_int, fy_int, fz_int = int(fx), int(fy), int(fz)

            # Check if this voxel is in bounds
            if 0 <= fx_int < occupied.shape[0] and 0 <= fy_int < occupied.shape[1] and 0 <= fz_int < occupied.shape[2]:
                if not occupied[fx_int, fy_int, fz_int]:
                    visible_faces += 1
            else:
                # Out of bounds = visible (edge of model)
                visible_faces += 1

    if total_faces == 0:
        return 0.0

    return visible_faces / total_faces


def select_best_angles(
    new_placements: list[Placement],
    context_placements: list[Placement],
    catalog: Catalog,
    num_angles: int = 2,
    min_separation: float = 90.0,
) -> list[float]:
    """Select the best camera angles for viewing new placements.

    Uses visibility analysis to find angles that maximize visibility of new bricks.

    Parameters
    ----------
    new_placements : list[Placement]
        Placements being added in this step
    context_placements : list[Placement]
        Previously placed bricks
    catalog : Catalog
        Part catalog
    num_angles : int
        Number of angles to select (default: 2)
    min_separation : float
        Minimum angular separation between selected angles in degrees (default: 90)

    Returns
    -------
    list[float]
        List of azimuth angles in degrees (0-360)
    """
    if not new_placements:
        return [45.0, 135.0]  # Default angles

    # Sample candidate angles
    candidate_angles = list(range(0, 360, 15))  # Every 15 degrees

    # Compute visibility score for each angle
    scores = []
    for azimuth in candidate_angles:
        score = compute_visibility_score(
            new_placements, context_placements, catalog, azimuth
        )
        scores.append((azimuth, score))

    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)

    # Select angles greedily with minimum separation constraint
    selected = []
    for azimuth, score in scores:
        # Check if this angle is far enough from all selected angles
        too_close = False
        for sel_azimuth in selected:
            # Compute angular distance (handle wraparound)
            dist = abs(azimuth - sel_azimuth)
            if dist > 180:
                dist = 360 - dist

            if dist < min_separation:
                too_close = True
                break

        if not too_close:
            selected.append(azimuth)

        if len(selected) >= num_angles:
            break

    # If we couldn't find enough angles, fill with defaults
    while len(selected) < num_angles:
        # Find an angle that's far from all selected
        for azimuth in candidate_angles:
            if azimuth not in selected:
                # Check separation
                too_close = False
                for sel_azimuth in selected:
                    dist = abs(azimuth - sel_azimuth)
                    if dist > 180:
                        dist = 360 - dist
                    if dist < min_separation:
                        too_close = True
                        break

                if not too_close:
                    selected.append(azimuth)
                    break
        else:
            # Couldn't find any more - use defaults
            if len(selected) == 0:
                selected.append(45.0)
            elif len(selected) == 1:
                selected.append((selected[0] + 180) % 360)
            break

    logger.info(
        f"Selected {len(selected)} viewing angles: {selected} "
        f"(scores: {[s for a, s in scores if a in selected][:len(selected)]})"
    )

    return selected


def compute_obstruction_level(
    new_placements: list[Placement],
    context_placements: list[Placement],
    catalog: Catalog,
) -> float:
    """Compute obstruction level for new placements.

    Returns a value 0-1 indicating how much the new bricks are obstructed by
    context bricks. Higher values indicate more obstruction.

    Parameters
    ----------
    new_placements : list[Placement]
        Placements being added in this step
    context_placements : list[Placement]
        Previously placed bricks
    catalog : Catalog
        Part catalog

    Returns
    -------
    float
        Obstruction level (0-1, higher means more obstructed)
    """
    if not new_placements or not context_placements:
        return 0.0

    # Sample several angles and compute average visibility
    sample_angles = [0, 45, 90, 135, 180, 225, 270, 315]
    total_visibility = 0.0

    for azimuth in sample_angles:
        visibility = compute_visibility_score(
            new_placements, context_placements, catalog, azimuth
        )
        total_visibility += visibility

    avg_visibility = total_visibility / len(sample_angles)

    # Obstruction is inverse of visibility
    obstruction = 1.0 - avg_visibility

    logger.debug(
        f"Obstruction level: {obstruction:.2f} "
        f"(avg visibility: {avg_visibility:.2f} across {len(sample_angles)} angles)"
    )

    return obstruction


def should_use_dual_angles(
    new_placements: list[Placement],
    context_placements: list[Placement],
    catalog: Catalog,
    threshold: float = 0.4,
) -> bool:
    """Determine if dual-angle rendering is beneficial for this step.

    Parameters
    ----------
    new_placements : list[Placement]
        Placements being added in this step
    context_placements : list[Placement]
        Previously placed bricks
    catalog : Catalog
        Part catalog
    threshold : float
        Obstruction threshold above which dual angles are used (default: 0.4)

    Returns
    -------
    bool
        True if dual angles should be used
    """
    obstruction = compute_obstruction_level(new_placements, context_placements, catalog)
    use_dual = obstruction >= threshold

    logger.info(
        f"Dual-angle decision: {'YES' if use_dual else 'NO'} "
        f"(obstruction: {obstruction:.2f}, threshold: {threshold:.2f})"
    )

    return use_dual

