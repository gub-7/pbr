"""Mesh loading: glTF (.glb/.gltf) and OBJ (+MTL) with texture support.

Uses trimesh as the backend. Returns a standardised MeshData object that
carries geometry, UVs, and an optional texture image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

logger = logging.getLogger(__name__)


def euler_xyz_degrees_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build a 4×4 rotation matrix from Euler angles in degrees.

    Applies rotations in X → Y → Z order (intrinsic rotations).
    Uses right-handed coordinate system.

    Parameters
    ----------
    rx_deg : float
        Rotation around X axis in degrees
    ry_deg : float
        Rotation around Y axis in degrees
    rz_deg : float
        Rotation around Z axis in degrees

    Returns
    -------
    np.ndarray
        4×4 transformation matrix
    """
    T = np.eye(4)

    # Apply rotations in X → Y → Z order
    if rx_deg:
        T = rotation_matrix(np.deg2rad(rx_deg), [1, 0, 0]) @ T
    if ry_deg:
        T = rotation_matrix(np.deg2rad(ry_deg), [0, 1, 0]) @ T
    if rz_deg:
        T = rotation_matrix(np.deg2rad(rz_deg), [0, 0, 1]) @ T

    return T


@dataclass
class GridTransform:
    """Canonical grid-to-world coordinate transform.

    Provides single source of truth for mapping between grid cell indices
    (x, y, z in studs/plates) and world-space positions (mm).

    Parameters
    ----------
    origin_mm : np.ndarray
        (3,) world-space position of the min corner of cell (0,0,0)
    step_mm : np.ndarray
        (3,) grid spacing [stud_pitch, stud_pitch, plate_height]
    """
    origin_mm: np.ndarray  # (3,) world-space min corner of cell (0,0,0)
    step_mm: np.ndarray    # (3,) [stud_pitch, stud_pitch, plate_height]

    def grid_cell_center_mm(self, x: int, y: int, z: int) -> np.ndarray:
        """Convert grid cell indices to world-space center position."""
        return self.origin_mm + self.step_mm * (np.array([x, y, z], dtype=np.float64) + 0.5)

    def grid_face_center_mm(
        self,
        x: int,
        y: int,
        z: int,
        face_normal: tuple[int, int, int],
    ) -> np.ndarray:
        """Get world-space center of a cell face.

        Parameters
        ----------
        x, y, z : int
            Grid cell indices
        face_normal : tuple[int, int, int]
            Face normal direction (e.g., (0, 0, 1) for +Z top face)

        Returns
        -------
        np.ndarray
            (3,) world-space position of face center
        """
        center = self.grid_cell_center_mm(x, y, z)
        # Offset by half cell size in normal direction
        normal = np.array(face_normal, dtype=np.float64)
        offset = normal * self.step_mm * 0.5
        return center + offset


@dataclass
class MeshData:
    """Standardised mesh container returned by the loader."""

    vertices: np.ndarray  # (N, 3) float64 – world-space positions
    faces: np.ndarray  # (F, 3) int – triangle indices
    face_normals: np.ndarray  # (F, 3) float64
    uv: Optional[np.ndarray] = None  # (N, 2) float64 per-vertex UVs (legacy)
    uv_faces: Optional[np.ndarray] = None  # (F, 3, 2) float64 per-face-corner UVs
    texture_image: Optional[np.ndarray] = None  # (H, W, 3|4) uint8 texture
    material_color: Optional[tuple[int, int, int]] = None  # RGB fallback when no texture
    bounds_min: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bounds_max: np.ndarray = field(default_factory=lambda: np.zeros(3))
    source_path: str = ""

    @property
    def has_texture(self) -> bool:
        return self.uv_faces is not None and self.texture_image is not None

    @property
    def extents(self) -> np.ndarray:
        """Bounding-box size along each axis."""
        return self.bounds_max - self.bounds_min

    @property
    def center(self) -> np.ndarray:
        return (self.bounds_min + self.bounds_max) / 2.0


def _extract_texture(mesh: trimesh.Trimesh) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[tuple[int, int, int]]]:
    """Try to extract UV coordinates, texture image, and material base color from a trimesh.

    Returns (uv, uv_faces, texture_image, base_color_rgb) where:
    - uv: (N, 2) per-vertex UVs (legacy, may be incorrect for UV seams)
    - uv_faces: (F, 3, 2) per-face-corner UVs (correct for UV seams)
    - texture_image: (H, W, 3|4) uint8 texture image (or None if missing/empty)
    - base_color_rgb: (R, G, B) material base color as fallback (or None)
    """
    uv = None
    uv_faces = None
    texture_image = None
    base_color_rgb = None

    # Check for visual with texture
    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        uv = np.asarray(mesh.visual.uv, dtype=np.float64)

        # Build per-face-corner UVs (handles UV seams correctly)
        # This is the correct representation for glTF and other formats
        try:
            uv_faces = uv[mesh.faces]  # (F, 3, 2)
            logger.debug("Built uv_faces from per-vertex UVs: shape %s", uv_faces.shape)
        except Exception as e:
            logger.warning("Failed to build uv_faces: %s", e)
            uv_faces = None

    if hasattr(mesh.visual, "material"):
        mat = mesh.visual.material

        # PBR material (glTF) - robust extraction
        if hasattr(mat, "baseColorTexture") and mat.baseColorTexture is not None:
            img = mat.baseColorTexture

            # Handle different texture object types
            if hasattr(img, "image"):
                # PIL Image object
                try:
                    import PIL.Image
                    if isinstance(img.image, PIL.Image.Image):
                        texture_image = np.asarray(img.image, dtype=np.uint8)
                    else:
                        texture_image = np.asarray(img.image)
                except Exception:
                    texture_image = np.asarray(img)
            else:
                # Direct array or other type
                texture_image = np.asarray(img)

        # SimpleMaterial (OBJ + MTL)
        elif hasattr(mat, "image") and mat.image is not None:
            img = mat.image
            if hasattr(img, "convert"):
                # PIL Image
                texture_image = np.asarray(img, dtype=np.uint8)
            else:
                texture_image = np.asarray(img)

    # If we have UVs but no texture, check if there's a TextureVisuals
    if uv is not None and texture_image is None:
        if hasattr(mesh.visual, "material"):
            mat = mesh.visual.material
            # Try to get any image
            for attr in ("image", "baseColorTexture", "diffuse"):
                img = getattr(mat, attr, None)
                if img is not None:
                    try:
                        if hasattr(img, "image"):
                            texture_image = np.asarray(img.image, dtype=np.uint8)
                        else:
                            texture_image = np.asarray(img, dtype=np.uint8)
                        break
                    except Exception:
                        continue

    # Normalize texture to uint8 H×W×C
    if texture_image is not None:
        texture_image = np.asarray(texture_image, dtype=np.uint8)
        if texture_image.ndim == 2:
            # Grayscale - convert to RGB
            texture_image = np.stack([texture_image] * 3, axis=-1)
        elif texture_image.ndim == 3:
            # Ensure we have at least 3 channels (RGB)
            if texture_image.shape[2] < 3:
                logger.warning("Texture has fewer than 3 channels: %s", texture_image.shape)
        else:
            logger.warning("Unexpected texture shape: %s", texture_image.shape)
            texture_image = None

    # Check if texture is effectively empty (mostly transparent or very sparse)
    # This happens with some GLB files that have placeholder textures
    if texture_image is not None and texture_image.shape[2] >= 4:
        # Has alpha channel - check coverage
        total_pixels = texture_image.shape[0] * texture_image.shape[1]
        visible_pixels = np.sum(texture_image[:, :, 3] > 0)
        coverage_pct = 100.0 * visible_pixels / total_pixels if total_pixels > 0 else 0.0

        if coverage_pct < 10.0:
            logger.info(
                "Texture has low coverage (%.1f%%) - treating as empty and using material base color",
                coverage_pct
            )
            texture_image = None

    # Extract material base color as fallback
    if hasattr(mesh.visual, "material") and mesh.visual.material is not None:
        mat = mesh.visual.material

        # Try baseColorFactor first (glTF standard)
        if hasattr(mat, "baseColorFactor") and mat.baseColorFactor is not None:
            bcf = mat.baseColorFactor
            if isinstance(bcf, (list, tuple, np.ndarray)) and len(bcf) >= 3:
                base_color_rgb = (int(bcf[0] * 255), int(bcf[1] * 255), int(bcf[2] * 255))
                logger.debug("Extracted baseColorFactor: %s", base_color_rgb)

        # Fall back to main_color (trimesh convenience property)
        if base_color_rgb is None and hasattr(mat, "main_color"):
            mc = mat.main_color
            if isinstance(mc, (list, tuple, np.ndarray)) and len(mc) >= 3:
                base_color_rgb = (int(mc[0]), int(mc[1]), int(mc[2]))
                logger.debug("Extracted main_color: %s", base_color_rgb)

    if uv_faces is not None and texture_image is not None:
        logger.info(
            "Texture loaded: UV shape %s, uv_faces shape %s, image shape %s",
            uv.shape if uv is not None else None, uv_faces.shape, texture_image.shape,
        )
    elif uv is not None:
        logger.info("UVs found but no texture image")

    if base_color_rgb is not None:
        logger.info("Material base color: RGB%s", base_color_rgb)

    if texture_image is None and base_color_rgb is None:
        logger.info("No texture or material color found")

    return uv, uv_faces, texture_image, base_color_rgb


def _validate_mesh_bounds(
    vertices: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    path: str,
) -> None:
    """Validate mesh bounds to detect common issues.

    Checks for:
    - Wrong units (mesh in meters instead of mm)
    - Outlier vertices far from main geometry
    - Degenerate/tiny meshes

    Logs warnings for potential issues.
    """
    extents = bounds_max - bounds_min

    # Check for very large meshes (likely wrong units)
    max_extent = extents.max()
    if max_extent > 10_000:  # 10 meters
        logger.warning(
            "Mesh is very large (%.1f mm max dimension). "
            "If this is unexpected, check that mesh units are mm, not meters.",
            max_extent,
        )
        logger.warning(
            "Large meshes may produce huge grids. "
            "Consider scaling mesh in Blender/MeshLab before import."
        )

    # Check for very small meshes
    if max_extent < 1.0:  # Less than 1mm
        logger.warning(
            "Mesh is very small (%.3f mm max dimension). "
            "This may produce tiny voxel grids or scaling issues.",
            max_extent,
        )

    # Check for outlier vertices (vertices far from median)
    # Compute median vertex position
    median_pos = np.median(vertices, axis=0)

    # Compute distances from median
    distances = np.linalg.norm(vertices - median_pos, axis=1)

    # Compute 95th percentile distance
    p95_dist = np.percentile(distances, 95)
    max_dist = distances.max()

    # If max distance is much larger than 95th percentile, we have outliers
    if max_dist > p95_dist * 5 and p95_dist > 0:
        n_outliers = np.sum(distances > p95_dist * 3)
        logger.warning(
            "Mesh may have %d outlier vertices (far from main geometry)",
            n_outliers,
        )
        logger.warning(
            "Outliers can cause huge bounding boxes. "
            "Consider cleaning mesh in Blender/MeshLab."
        )
        logger.debug(
            "Vertex distance stats: median=%.1f, p95=%.1f, max=%.1f",
            np.median(distances), p95_dist, max_dist,
        )

    # Check aspect ratio
    aspect_ratio = max_extent / (extents.min() + 1e-10)
    if aspect_ratio > 100:
        logger.warning(
            "Mesh has extreme aspect ratio (%.1f:1). "
            "This may produce unexpectedly large grids.",
            aspect_ratio,
        )
        logger.warning(
            "Extents: %.1f × %.1f × %.1f mm",
            extents[0], extents[1], extents[2],
        )


def _scene_to_single_mesh(scene: trimesh.Scene) -> trimesh.Trimesh:
    """Flatten a scene into a single merged Trimesh with transforms applied.

    This ensures that node transforms in the scene graph are properly baked
    into vertex positions before concatenation, which is critical for GLB
    files with multiple meshes at different transforms.
    """
    # Try to use dump(concatenate=True) which applies transforms correctly
    try:
        # dump() returns a single Trimesh with all transforms applied
        merged = scene.dump(concatenate=True)
        if isinstance(merged, trimesh.Trimesh):
            logger.info("Scene merged with transforms applied: %d vertices, %d faces",
                       len(merged.vertices), len(merged.faces))
            return merged
    except Exception as e:
        logger.warning("Scene.dump(concatenate=True) failed: %s; falling back to manual merge", e)

    # Fallback: manually apply transforms
    meshes = []
    for node_name in scene.graph.nodes_geometry:
        # Get transform for this node
        transform, geometry_name = scene.graph[node_name]
        geom = scene.geometry[geometry_name]

        if isinstance(geom, trimesh.Trimesh):
            # Apply transform to a copy
            mesh_copy = geom.copy()
            mesh_copy.apply_transform(transform)
            meshes.append(mesh_copy)

    if not meshes:
        raise ValueError("Scene contains no triangle meshes")
    if len(meshes) == 1:
        return meshes[0]

    logger.info("Merging %d meshes with transforms applied", len(meshes))
    return trimesh.util.concatenate(meshes)


def load_mesh(
    path: str | Path,
    texture_dir: Optional[str | Path] = None,
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> MeshData:
    """Load a mesh from file.

    Supported formats:
    - glTF 2.0 (.glb, .gltf) – preferred
    - Wavefront OBJ (.obj) with optional .mtl + texture images

    Parameters
    ----------
    path : str or Path
        Path to the mesh file.
    texture_dir : str or Path, optional
        Directory to search for texture images (OBJ workflow).
        Defaults to the directory containing the mesh file.
    rotate_deg : tuple[float, float, float], optional
        Rotation angles in degrees (rx, ry, rz) to apply to the mesh
        before any other processing. Rotations are applied in X→Y→Z order.
        Default is (0.0, 0.0, 0.0) (no rotation).

    Returns
    -------
    MeshData
        Loaded mesh with geometry and optional texture.
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    suffix = path.suffix.lower()
    logger.info("Loading mesh: %s (format: %s)", path.name, suffix)

    # Set resolver for OBJ textures
    resolver = None
    if suffix == ".obj" and texture_dir is not None:
        resolver = trimesh.visual.resolvers.FilePathResolver(str(texture_dir))

    # Load with trimesh
    loaded = trimesh.load(
        str(path),
        force=None,  # let trimesh decide Scene vs Trimesh
        resolver=resolver,
        process=True,
    )

    # Convert Scene to single mesh if needed
    if isinstance(loaded, trimesh.Scene):
        mesh = _scene_to_single_mesh(loaded)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Unsupported trimesh result type: {type(loaded)}")

    # Apply rotation if requested (BEFORE any centering/scaling)
    rx, ry, rz = rotate_deg
    if rx or ry or rz:
        T = euler_xyz_degrees_to_matrix(rx, ry, rz)
        logger.info("Applying rotation: X=%.1f°, Y=%.1f°, Z=%.1f°", rx, ry, rz)
        logger.debug("Rotation matrix:\n%s", T)
        mesh.apply_transform(T)

    # Ensure triangulated
    if not mesh.is_watertight:
        logger.warning("Mesh is not watertight – SDF may be approximate")

    # Extract geometry
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    # Extract texture and material color
    uv, uv_faces, texture_image, material_color = _extract_texture(mesh)

    # Bounds
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    extents = bounds_max - bounds_min

    # Validate mesh bounds for common issues
    _validate_mesh_bounds(vertices, bounds_min, bounds_max, str(path))

    logger.info(
        "Mesh loaded: %d vertices, %d faces, bounds [%.1f..%.1f] x [%.1f..%.1f] x [%.1f..%.1f]",
        len(vertices), len(faces),
        bounds_min[0], bounds_max[0],
        bounds_min[1], bounds_max[1],
        bounds_min[2], bounds_max[2],
    )
    logger.info(
        "Mesh extents: %.1f × %.1f × %.1f mm",
        extents[0], extents[1], extents[2],
    )

    return MeshData(
        vertices=vertices,
        faces=faces,
        face_normals=face_normals,
        uv=uv,
        uv_faces=uv_faces,
        texture_image=texture_image,
        material_color=material_color,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        source_path=str(path),
    )


def center_and_scale(
    mesh: MeshData,
    target_size_studs: int,
    stud_pitch_mm: float,
    plate_height_mm: float,
) -> tuple[MeshData, dict]:
    """Center the mesh at origin and scale to fit the target stud size.

    The longest XY dimension is scaled to ``target_size_studs`` studs.
    Z is scaled proportionally (but using plate_height for the Z axis).

    Returns
    -------
    (scaled_mesh, transform_info)
        The transformed mesh and a dict with scaling metadata.
    """
    extents = mesh.extents
    center = mesh.center

    # Center vertices
    verts = mesh.vertices - center

    # Determine scale: fit longest axis into target_size_studs
    # XY are in stud space, Z in plate space
    # We want the model to fit: longest dimension maps to target_size_studs units
    max_extent = extents.max()
    if max_extent < 1e-10:
        raise ValueError("Mesh has zero extent")

    # Scale so that the longest dimension = target_size_studs * stud_pitch_mm
    # (we use stud_pitch for XY and plate_height for Z, but scale uniformly first)
    target_mm = target_size_studs * stud_pitch_mm
    scale_factor = target_mm / max_extent

    verts = verts * scale_factor

    # Recompute bounds
    bounds_min = verts.min(axis=0)
    bounds_max = verts.max(axis=0)

    # Shift so that min Z = 0 (model sits on ground)
    verts[:, 2] -= bounds_min[2]
    bounds_max[2] -= bounds_min[2]
    bounds_min[2] = 0.0

    # Shift XY so min is at 0
    verts[:, 0] -= bounds_min[0]
    verts[:, 1] -= bounds_min[1]
    bounds_max[0] -= bounds_min[0]
    bounds_max[1] -= bounds_min[1]
    bounds_min[0] = 0.0
    bounds_min[1] = 0.0

    new_mesh = MeshData(
        vertices=verts,
        faces=mesh.faces.copy(),
        face_normals=mesh.face_normals.copy(),
        uv=mesh.uv.copy() if mesh.uv is not None else None,
        uv_faces=mesh.uv_faces.copy() if mesh.uv_faces is not None else None,
        texture_image=mesh.texture_image.copy() if mesh.texture_image is not None else None,
        material_color=mesh.material_color,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        source_path=mesh.source_path,
    )

    # Compute grid dimensions
    grid_x = int(np.ceil(bounds_max[0] / stud_pitch_mm))
    grid_y = int(np.ceil(bounds_max[1] / stud_pitch_mm))
    grid_z = int(np.ceil(bounds_max[2] / plate_height_mm))

    info = {
        "original_center": center.tolist(),
        "original_extents": extents.tolist(),
        "scale_factor": scale_factor,
        "scaled_extents_mm": (bounds_max - bounds_min).tolist(),
        "grid_dims_studs": (grid_x, grid_y),
        "grid_dim_plates": grid_z,
        "stud_pitch_mm": stud_pitch_mm,
        "plate_height_mm": plate_height_mm,
    }

    logger.info(
        "Scaled mesh: %.1f mm x %.1f mm x %.1f mm -> grid %d x %d studs x %d plates",
        bounds_max[0], bounds_max[1], bounds_max[2],
        grid_x, grid_y, grid_z,
    )

    return new_mesh, info

