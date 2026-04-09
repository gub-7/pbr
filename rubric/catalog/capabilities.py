"""Capability computation from category + geometry + interfaces.

**Phase 1 (TDD Task 1.4)**: Derives capability tags for parts based on:
- BrickLink category classification
- Voxelized geometry analysis
- Connection interface patterns

Algorithm from TDD §5.4.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rubric.catalog.catalog import PartGeometry, PartInterfaces, PartCapabilities

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Category-based capability rules (from TDD §5.4)
# ---------------------------------------------------------------------------

def compute_capabilities(
    category_id: int,
    category_name: str,
    geometry: PartGeometry | None,
    interfaces: PartInterfaces | None,
) -> PartCapabilities:
    """Derive capability tags from category + geometry + interfaces.

    Parameters
    ----------
    category_id : int
        BrickLink category ID
    category_name : str
        BrickLink category name
    geometry : PartGeometry or None
        Voxelized geometry (if available)
    interfaces : PartInterfaces or None
        Connection interfaces (if available)

    Returns
    -------
    PartCapabilities
        Computed capability tags for this part

    Algorithm
    ---------
    From TDD §5.4:
    1. fills_volume: ratio of occupied voxels to bounding box
    2. surface_smoother: high for slopes, curves, tiles, dishes, cones
    3. large_shell: panels, cockpits, windscreens, hulls, vehicle bases
    4. structural_beam: bricks, supports, technic, arches
    5. plate_lock: plates that bridge seams
    6. snot_anchor: brackets, modified bricks/plates with side studs
    7. side_stud: has studs facing non-vertical directions
    8. modified_geometry: Modified categories
    9-18. Other tags from category patterns
    """
    from rubric.catalog.catalog import PartCapabilities

    # Default values
    fills_volume = 0.5
    surface_smoother = 0.0
    large_shell = False
    structural_beam = 0.0
    plate_lock = 0.0
    snot_anchor = False
    side_stud = False
    modified_geometry = False
    rotational_joint = False
    linear_motion = False
    drive_transmission = False
    electrical_power = False
    electrical_signal = False
    transparent_surface = False
    decorative_only = False
    passive_special = False
    fragile_or_low_clutch = False
    non_system_connection = False

    # ---------------------------------------------------------------------------
    # 1. fills_volume: ratio of occupied voxels to bounding box
    # ---------------------------------------------------------------------------
    if geometry and geometry.occupancy_masks:
        # If we have voxel data, compute actual fill ratio
        # For Phase 1, use the first rotation mask
        mask = next(iter(geometry.occupancy_masks.values()))
        vol = mask.sum()
        bbox_vol = mask.shape[0] * mask.shape[1] * mask.shape[2]
        fills_volume = float(vol / bbox_vol) if bbox_vol > 0 else 0.5
    elif geometry:
        # Estimate from bounding box vs size
        bbox_vol = geometry.bounding_box[0] * geometry.bounding_box[1] * geometry.bounding_box[2]
        size_vol = geometry.size_studs[0] * geometry.size_studs[1] * geometry.height_plates
        fills_volume = float(size_vol / bbox_vol) if bbox_vol > 0 else 0.5
    else:
        # Category-based heuristic
        if category_id in {5, 7, 8}:  # Brick
            fills_volume = 0.9
        elif category_id in {26, 27, 28}:  # Plate
            fills_volume = 0.8
        elif category_id in {37, 38, 117}:  # Tile
            fills_volume = 0.5
        elif category_id in {31, 438, 32, 42, 583}:  # Slope, Wedge
            fills_volume = 0.6
        elif category_id in {91, 479, 115, 114}:  # Panel, Cockpit, Windscreen, Wing
            fills_volume = 0.3
        else:
            fills_volume = 0.5

    # ---------------------------------------------------------------------------
    # 2. surface_smoother: slopes, curves, tiles, dishes, cones
    # ---------------------------------------------------------------------------
    surface_categories = {31, 438, 32, 37, 38, 117, 42, 583, 6, 21, 116}
    if category_id in surface_categories:
        surface_smoother = 0.8
    elif category_id in {8, 28}:  # Round brick/plate
        surface_smoother = 0.3
    else:
        surface_smoother = 0.0

    # ---------------------------------------------------------------------------
    # 3. large_shell: panels, cockpits, windscreens, hulls, vehicle bases
    # ---------------------------------------------------------------------------
    shell_categories = {91, 479, 115, 114, 131, 3, 93, 99, 379, 569}
    if category_id in shell_categories:
        # Also check size: only consider "large" if bounding box >= 4 studs
        if geometry and max(geometry.bounding_box) >= 4:
            large_shell = True
        elif not geometry:
            # Assume large by default for shell categories
            large_shell = True

    # ---------------------------------------------------------------------------
    # 4. structural_beam: bricks, supports, technic, arches, brackets
    # ---------------------------------------------------------------------------
    struct_categories = {5, 7, 8, 105, 135, 133, 134, 137, 6, 32, 4}
    if category_id in struct_categories:
        if category_id == 4:  # Bracket - lower structural value
            structural_beam = 0.4
        else:
            structural_beam = 0.7
    else:
        structural_beam = 0.0

    # ---------------------------------------------------------------------------
    # 5. plate_lock: plates that bridge seams
    # ---------------------------------------------------------------------------
    if category_id in {26, 27, 28}:  # Plate categories
        plate_lock = 0.8
    else:
        plate_lock = 0.0

    # ---------------------------------------------------------------------------
    # 6. snot_anchor: brackets, modified bricks/plates with side studs
    # ---------------------------------------------------------------------------
    if category_id == 4:  # Bracket
        snot_anchor = True
    elif interfaces and interfaces.side_stud_positions:
        # Has side studs
        snot_anchor = True
    elif category_id in {7, 27}:  # Modified brick/plate (often have side studs)
        snot_anchor = True
    else:
        snot_anchor = False

    # ---------------------------------------------------------------------------
    # 7. side_stud: has studs facing non-vertical directions
    # ---------------------------------------------------------------------------
    if interfaces and interfaces.side_stud_positions:
        side_stud = len(interfaces.side_stud_positions) > 0
    else:
        side_stud = False

    # ---------------------------------------------------------------------------
    # 8. modified_geometry: Modified categories
    # ---------------------------------------------------------------------------
    if category_id in {7, 27, 38}:  # Modified brick/plate/tile
        modified_geometry = True
    else:
        modified_geometry = False

    # ---------------------------------------------------------------------------
    # 9. rotational_joint: hinge/turntable
    # ---------------------------------------------------------------------------
    if category_id in {22, 40}:  # Hinge, Turntable
        rotational_joint = True
    else:
        rotational_joint = False

    # ---------------------------------------------------------------------------
    # 10. linear_motion: mechanical linear DOF
    # ---------------------------------------------------------------------------
    linear_motion_categories = {138, 141, 542, 159, 530, 993}  # Link, Steering, Shock, Pneumatic, Spring
    if category_id in linear_motion_categories:
        linear_motion = True
    else:
        linear_motion = False

    # ---------------------------------------------------------------------------
    # 11. drive_transmission: gear/axle/chain
    # ---------------------------------------------------------------------------
    transmission_categories = {136, 134, 991, 229, 88}  # Gear, Axle, Chain, Belt, Winch
    if category_id in transmission_categories:
        drive_transmission = True
    else:
        drive_transmission = False

    # ---------------------------------------------------------------------------
    # 12. electrical_power: power source/conductor
    # ---------------------------------------------------------------------------
    power_categories = {119, 411, 121, 735}  # Electric, Battery, Motor, Wire
    if category_id in power_categories:
        electrical_power = True
    else:
        electrical_power = False

    # ---------------------------------------------------------------------------
    # 13. electrical_signal: signal/programmable
    # ---------------------------------------------------------------------------
    signal_categories = {463, 123, 646}  # Programmable, Light & Sound, Electronics
    if category_id in signal_categories:
        electrical_signal = True
    else:
        electrical_signal = False

    # ---------------------------------------------------------------------------
    # 14. transparent_surface: transparent/translucent
    # ---------------------------------------------------------------------------
    transparent_categories = {113, 81, 115}  # Window, Window Glass, Windscreen
    if category_id in transparent_categories:
        transparent_surface = True
    else:
        transparent_surface = False

    # ---------------------------------------------------------------------------
    # 15. decorative_only: no structural value
    # ---------------------------------------------------------------------------
    decorative_categories = {1, 76, 98, 25, 95, 175}  # Antenna, Flag, Road Sign, Plant, Food
    if category_id in decorative_categories:
        decorative_only = True
    else:
        decorative_only = False

    # ---------------------------------------------------------------------------
    # 16. passive_special: special geometry, no active function
    # ---------------------------------------------------------------------------
    passive_categories = {43, 111, 532, 1027, 30, 638}  # Wheel, Tire, Propeller, Disk
    if category_id in passive_categories:
        passive_special = True
    else:
        passive_special = False

    # ---------------------------------------------------------------------------
    # 17. fragile_or_low_clutch: weak connection
    # ---------------------------------------------------------------------------
    # Heuristic: antennas, flags, plants
    if category_id in {1, 76, 25, 95}:
        fragile_or_low_clutch = True
    else:
        fragile_or_low_clutch = False

    # ---------------------------------------------------------------------------
    # 18. non_system_connection: non-standard LEGO connection
    # ---------------------------------------------------------------------------
    # Already filtered out in hard_exclude, but double-check
    non_system_categories = {273, 235, 749, 444, 152}  # BIONICLE, Hero Factory, Galidor, Znap
    if category_id in non_system_categories:
        non_system_connection = True
    else:
        non_system_connection = False

    return PartCapabilities(
        fills_volume=fills_volume,
        surface_smoother=surface_smoother,
        large_shell=large_shell,
        structural_beam=structural_beam,
        plate_lock=plate_lock,
        snot_anchor=snot_anchor,
        side_stud=side_stud,
        modified_geometry=modified_geometry,
        rotational_joint=rotational_joint,
        linear_motion=linear_motion,
        drive_transmission=drive_transmission,
        electrical_power=electrical_power,
        electrical_signal=electrical_signal,
        transparent_surface=transparent_surface,
        decorative_only=decorative_only,
        passive_special=passive_special,
        fragile_or_low_clutch=fragile_or_low_clutch,
        non_system_connection=non_system_connection,
    )

