"""Texture loading utilities.

Provides helpers for loading texture images from various sources and
sampling them via UV coordinates.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


def load_texture_image(path: str | Path) -> np.ndarray:
    """Load a texture image file and return as (H, W, 3) uint8 RGB array."""
    if Image is None:
        raise ImportError("Pillow is required for texture loading")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Texture image not found: {path}")
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def sample_texture_uv(
    texture: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    """Sample a texture image at given UV coordinates.

    Parameters
    ----------
    texture : np.ndarray
        (H, W, 3) uint8 RGB texture image.
    uv : np.ndarray
        (N, 2) float64 UV coordinates in [0, 1] range.

    Returns
    -------
    np.ndarray
        (N, 3) uint8 RGB colors sampled from the texture.
    """
    h, w = texture.shape[:2]

    # Clamp UVs to [0, 1] (handle wrapping with modulo)
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)

    # Convert to pixel coordinates (UV origin is bottom-left in OpenGL convention)
    px = np.clip((u * (w - 1)).astype(int), 0, w - 1)
    py = np.clip(((1.0 - v) * (h - 1)).astype(int), 0, h - 1)

    return texture[py, px, :3].copy()

