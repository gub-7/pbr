"""LDraw .dat file parser and geometry extractor.

**Phase 2 (TDD Task 2.1-2.2)**: Parses LDraw part files (.dat) and extracts:
- Vertices and faces (geometry)
- Connection primitives (studs, anti-studs, Technic holes, clips)
- Bounding box
- Part metadata

LDraw File Format:
- Line type 0: Comment/meta-command
- Line type 1: Sub-file reference
- Line type 2: Line
- Line type 3: Triangle
- Line type 4: Quadrilateral
- Line type 5: Optional line

Connection Primitives (from LDraw library):
- stud.dat, stud2.dat: Top studs
- stud3.dat, stud4.dat: Anti-studs (hollow studs underneath)
- axlehole.dat, axlehol*.dat: Technic axle holes
- connect*.dat: Various connection points
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class LDrawLine:
    """One line from an LDraw file."""
    line_type: int
    content: list[str]
    raw: str


@dataclass
class LDrawSubfile:
    """Sub-file reference (line type 1)."""
    color: int
    position: np.ndarray  # [3] - x, y, z
    rotation_matrix: np.ndarray  # [3, 3]
    filename: str


@dataclass
class LDrawTriangle:
    """Triangle (line type 3)."""
    color: int
    vertices: np.ndarray  # [3, 3] - 3 vertices, each with x, y, z


@dataclass
class LDrawQuad:
    """Quadrilateral (line type 4)."""
    color: int
    vertices: np.ndarray  # [4, 3] - 4 vertices, each with x, y, z


@dataclass
class ConnectionPrimitive:
    """A connection primitive extracted from LDraw geometry."""
    type: str  # "stud", "anti_stud", "axle_hole", "bar_socket", "clip", "hinge"
    position: np.ndarray  # [3] - x, y, z in LDraw coordinates
    direction: np.ndarray  # [3] - normal/axis direction
    diameter: float | None  # For circular connections
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LDrawPart:
    """Parsed LDraw part with geometry and connection primitives."""
    filename: str
    description: str
    author: str | None
    license: str | None
    
    # Geometry
    subfiles: list[LDrawSubfile]
    triangles: list[LDrawTriangle]
    quads: list[LDrawQuad]
    
    # Bounding box in LDraw coordinates
    bbox_min: np.ndarray  # [3]
    bbox_max: np.ndarray  # [3]
    
    # Connection primitives
    studs: list[ConnectionPrimitive]
    anti_studs: list[ConnectionPrimitive]
    axle_holes: list[ConnectionPrimitive]
    bar_sockets: list[ConnectionPrimitive]
    clips: list[ConnectionPrimitive]
    hinges: list[ConnectionPrimitive]
    
    # Metadata
    category: str | None = None
    keywords: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Connection Primitive Recognition
# ---------------------------------------------------------------------------

# Known connection primitive filenames
STUD_PRIMITIVES = {
    "stud.dat", "stud2.dat", "stud2a.dat", "studa.dat",
    "stud6.dat", "stud6a.dat", "stud7.dat", "stud10.dat",
    "stud15.dat", "stud20.dat", "studel.dat",
}

ANTI_STUD_PRIMITIVES = {
    "stud3.dat", "stud4.dat", "stud4a.dat", "stud4f.dat",
    "stud4s.dat", "stud13.dat", "stud16.dat", "stud17.dat",
}

AXLE_HOLE_PRIMITIVES = {
    "axlehole.dat", "axlehol2.dat", "axlehol3.dat", "axlehol4.dat",
    "axlehol5.dat", "axlehol6.dat", "axlehol7.dat", "axlehol8.dat",
    "axleho10.dat", "axleho11.dat",
}

TECHNIC_HOLE_PRIMITIVES = {
    "connect.dat", "connect2.dat", "connect3.dat", "connect4.dat",
    "connect5.dat", "connect6.dat",
}

BAR_CLIP_PRIMITIVES = {
    "clip1.dat", "clip2.dat", "clip3.dat", "clip4.dat",
    "clip5.dat", "clip6.dat", "clip7.dat", "clip8.dat",
}


def is_connection_primitive(filename: str) -> tuple[bool, str | None]:
    """Check if a filename is a connection primitive.

    Returns
    -------
    tuple[bool, str | None]
        (is_primitive, primitive_type)
    """
    filename_lower = filename.lower()
    
    if filename_lower in STUD_PRIMITIVES:
        return True, "stud"
    elif filename_lower in ANTI_STUD_PRIMITIVES:
        return True, "anti_stud"
    elif filename_lower in AXLE_HOLE_PRIMITIVES:
        return True, "axle_hole"
    elif filename_lower in TECHNIC_HOLE_PRIMITIVES:
        return True, "technic_hole"
    elif filename_lower in BAR_CLIP_PRIMITIVES:
        return True, "clip"
    elif "hinge" in filename_lower or "joint" in filename_lower:
        return True, "hinge"
    else:
        return False, None


# ---------------------------------------------------------------------------
# LDraw File Parser
# ---------------------------------------------------------------------------

def parse_ldraw_line(line: str) -> LDrawLine:
    """Parse a single line from an LDraw file.

    Parameters
    ----------
    line : str
        Raw line from LDraw file

    Returns
    -------
    LDrawLine
        Parsed line
    """
    line = line.strip()
    if not line:
        return LDrawLine(line_type=-1, content=[], raw=line)
    
    parts = line.split()
    if not parts:
        return LDrawLine(line_type=-1, content=[], raw=line)
    
    try:
        line_type = int(parts[0])
    except ValueError:
        return LDrawLine(line_type=-1, content=parts, raw=line)
    
    return LDrawLine(line_type=line_type, content=parts[1:], raw=line)


def parse_subfile(line: LDrawLine) -> LDrawSubfile:
    """Parse a sub-file reference (line type 1).

    Format: 1 <color> <x> <y> <z> <a> <b> <c> <d> <e> <f> <g> <h> <i> <file>
    """
    parts = line.content
    color = int(parts[0])
    
    # Position
    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
    position = np.array([x, y, z])
    
    # Rotation matrix (3x3)
    a, b, c = float(parts[4]), float(parts[5]), float(parts[6])
    d, e, f = float(parts[7]), float(parts[8]), float(parts[9])
    g, h, i = float(parts[10]), float(parts[11]), float(parts[12])
    rotation_matrix = np.array([
        [a, b, c],
        [d, e, f],
        [g, h, i]
    ])
    
    # Filename (rest of the line, may contain spaces)
    filename = " ".join(parts[13:])
    
    return LDrawSubfile(
        color=color,
        position=position,
        rotation_matrix=rotation_matrix,
        filename=filename,
    )


def parse_triangle(line: LDrawLine) -> LDrawTriangle:
    """Parse a triangle (line type 3).

    Format: 3 <color> <x1> <y1> <z1> <x2> <y2> <z2> <x3> <y3> <z3>
    """
    parts = line.content
    color = int(parts[0])
    
    v1 = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    v2 = np.array([float(parts[4]), float(parts[5]), float(parts[6])])
    v3 = np.array([float(parts[7]), float(parts[8]), float(parts[9])])
    
    vertices = np.array([v1, v2, v3])
    
    return LDrawTriangle(color=color, vertices=vertices)


def parse_quad(line: LDrawLine) -> LDrawQuad:
    """Parse a quadrilateral (line type 4).

    Format: 4 <color> <x1> <y1> <z1> <x2> <y2> <z2> <x3> <y3> <z3> <x4> <y4> <z4>
    """
    parts = line.content
    color = int(parts[0])
    
    v1 = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    v2 = np.array([float(parts[4]), float(parts[5]), float(parts[6])])
    v3 = np.array([float(parts[7]), float(parts[8]), float(parts[9])])
    v4 = np.array([float(parts[10]), float(parts[11]), float(parts[12])])
    
    vertices = np.array([v1, v2, v3, v4])
    
    return LDrawQuad(color=color, vertices=vertices)


def parse_ldraw_file(filepath: Path) -> LDrawPart:
    """Parse an LDraw .dat file and extract geometry + connection primitives.

    Parameters
    ----------
    filepath : Path
        Path to LDraw .dat file

    Returns
    -------
    LDrawPart
        Parsed part with geometry and connection primitives
    """
    logger.debug(f"Parsing LDraw file: {filepath}")
    
    if not filepath.exists():
        raise FileNotFoundError(f"LDraw file not found: {filepath}")
    
    # Metadata
    description = ""
    author = None
    license = None
    category = None
    keywords = []
    
    # Geometry
    subfiles = []
    triangles = []
    quads = []
    
    # Read file
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    
    # Parse lines
    for line_str in lines:
        line = parse_ldraw_line(line_str)
        
        if line.line_type == 0:
            # Comment/meta-command
            if not line.content:
                continue
            
            # Extract metadata
            if line.content[0].upper() == "NAME:":
                pass  # Already have filename
            elif line.content[0].upper() == "AUTHOR:":
                author = " ".join(line.content[1:])
            elif line.content[0].upper() == "!LICENSE":
                license = " ".join(line.content[1:])
            elif line.content[0].upper() == "!CATEGORY":
                category = " ".join(line.content[1:])
            elif line.content[0].upper() == "!KEYWORDS":
                keywords = [k.strip() for k in " ".join(line.content[1:]).split(",")]
            elif not description and len(line.content) > 0:
                # First non-empty comment is usually the description
                description = " ".join(line.content)
        
        elif line.line_type == 1:
            # Sub-file reference
            try:
                subfile = parse_subfile(line)
                subfiles.append(subfile)
            except (ValueError, IndexError) as e:
                logger.warning(f"Failed to parse subfile line: {line.raw} - {e}")
        
        elif line.line_type == 3:
            # Triangle
            try:
                triangle = parse_triangle(line)
                triangles.append(triangle)
            except (ValueError, IndexError) as e:
                logger.warning(f"Failed to parse triangle line: {line.raw} - {e}")
        
        elif line.line_type == 4:
            # Quadrilateral
            try:
                quad = parse_quad(line)
                quads.append(quad)
            except (ValueError, IndexError) as e:
                logger.warning(f"Failed to parse quad line: {line.raw} - {e}")
    
    # Compute bounding box from all vertices
    all_vertices = []
    for tri in triangles:
        all_vertices.extend(tri.vertices)
    for quad in quads:
        all_vertices.extend(quad.vertices)
    
    if all_vertices:
        all_vertices = np.array(all_vertices)
        bbox_min = all_vertices.min(axis=0)
        bbox_max = all_vertices.max(axis=0)
    else:
        bbox_min = np.zeros(3)
        bbox_max = np.zeros(3)
    
    # Extract connection primitives from subfiles
    studs = []
    anti_studs = []
    axle_holes = []
    bar_sockets = []
    clips = []
    hinges = []
    
    for subfile in subfiles:
        is_prim, prim_type = is_connection_primitive(subfile.filename)
        if is_prim:
            # Extract direction from rotation matrix (typically the Y-axis)
            direction = subfile.rotation_matrix[:, 1]  # Column 1 = Y-axis direction
            
            primitive = ConnectionPrimitive(
                type=prim_type,
                position=subfile.position,
                direction=direction,
                diameter=None,  # TODO: extract from primitive geometry
                metadata={"filename": subfile.filename},
            )
            
            if prim_type == "stud":
                studs.append(primitive)
            elif prim_type == "anti_stud":
                anti_studs.append(primitive)
            elif prim_type == "axle_hole" or prim_type == "technic_hole":
                axle_holes.append(primitive)
            elif prim_type == "clip":
                clips.append(primitive)
            elif prim_type == "hinge":
                hinges.append(primitive)
    
    logger.debug(f"  Parsed: {len(subfiles)} subfiles, {len(triangles)} triangles, "
                 f"{len(quads)} quads")
    logger.debug(f"  Connections: {len(studs)} studs, {len(anti_studs)} anti-studs, "
                 f"{len(axle_holes)} axle holes")
    
    return LDrawPart(
        filename=filepath.name,
        description=description,
        author=author,
        license=license,
        subfiles=subfiles,
        triangles=triangles,
        quads=quads,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        studs=studs,
        anti_studs=anti_studs,
        axle_holes=axle_holes,
        bar_sockets=bar_sockets,
        clips=clips,
        hinges=hinges,
        category=category,
        keywords=keywords,
    )


# ---------------------------------------------------------------------------
# LDraw Coordinate System Conversion
# ---------------------------------------------------------------------------

def ldraw_to_rubric_coords(ldraw_pos: np.ndarray) -> np.ndarray:
    """Convert LDraw coordinates to Rubric grid coordinates.

    LDraw coordinate system:
    - X: right
    - Y: down (negative up)
    - Z: forward
    - Units: LDU (LDraw Units), 1 LDU = 0.4 mm

    Rubric coordinate system:
    - X: right (width)
    - Y: forward (depth)
    - Z: up (height)
    - Units: studs and plates

    LDraw constants:
    - 1 stud = 20 LDU
    - 1 plate = 8 LDU

    Parameters
    ----------
    ldraw_pos : np.ndarray
        Position in LDraw coordinates [x, y, z]

    Returns
    -------
    np.ndarray
        Position in Rubric coordinates [x, y, z] in studs/plates
    """
    x_ldraw, y_ldraw, z_ldraw = ldraw_pos
    
    # Convert to Rubric coordinates
    # X stays X
    # Z becomes Y (forward)
    # -Y becomes Z (up)
    x_rubric = x_ldraw / 20.0  # LDU to studs
    y_rubric = z_ldraw / 20.0  # LDU to studs
    z_rubric = -y_ldraw / 8.0  # LDU to plates (negative because Y is down in LDraw)
    
    return np.array([x_rubric, y_rubric, z_rubric])


def rubric_to_ldraw_coords(rubric_pos: np.ndarray) -> np.ndarray:
    """Convert Rubric coordinates to LDraw coordinates.

    Inverse of ldraw_to_rubric_coords.

    Parameters
    ----------
    rubric_pos : np.ndarray
        Position in Rubric coordinates [x, y, z] in studs/plates

    Returns
    -------
    np.ndarray
        Position in LDraw coordinates [x, y, z] in LDU
    """
    x_rubric, y_rubric, z_rubric = rubric_pos
    
    x_ldraw = x_rubric * 20.0  # studs to LDU
    y_ldraw = -z_rubric * 8.0  # plates to LDU (negative because Y is down)
    z_ldraw = y_rubric * 20.0  # studs to LDU
    
    return np.array([x_ldraw, y_ldraw, z_ldraw])

