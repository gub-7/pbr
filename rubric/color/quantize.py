"""Color palette quantization: map RGB colors to nearest LEGO palette color.

Uses CIE Lab ΔE (Euclidean in Lab space) for perceptually accurate matching.
Falls back to RGB L2 if Lab data is unavailable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaletteColor:
    """One color in the LEGO palette with perceptual color space data."""

    id: int           # LEGO color ID
    name: str
    rgb: tuple[int, int, int]
    lab: tuple[float, float, float]  # L*, a*, b*
    lch: tuple[float, float, float]  # L*, C* (chroma), h° (hue in degrees)
    ldraw_code: int   # LDraw color code
    is_neutral: bool = False  # True if chroma < neutral threshold


@dataclass
class Palette:
    """Loaded LEGO color palette with fast nearest-color lookup."""

    colors: list[PaletteColor]
    _lab_array: np.ndarray  # (N, 3) Lab values
    _rgb_array: np.ndarray  # (N, 3) RGB values
    _lch_array: np.ndarray  # (N, 3) LCh values (L, C, h)
    _neutral_mask: np.ndarray  # (N,) bool array - True if neutral color

    @staticmethod
    def load(path: str | Path, c_neutral_threshold: float = 10.0) -> "Palette":
        """Load a palette from a JSON file with perceptual color space data.

        Parameters
        ----------
        path : str | Path
            Path to palette JSON file
        c_neutral_threshold : float
            Chroma threshold below which colors are considered neutral (default 10)
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Palette file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        colors: list[PaletteColor] = []
        for entry in raw.get("colors", []):
            rgb = tuple(entry["rgb"])
            lab = tuple(entry.get("lab", _rgb_to_lab_approx(*rgb)))
            lch = _lab_to_lch(*lab)
            is_neutral = lch[1] < c_neutral_threshold  # C < threshold

            colors.append(PaletteColor(
                id=entry["id"],
                name=entry["name"],
                rgb=rgb,  # type: ignore[arg-type]
                lab=lab,  # type: ignore[arg-type]
                lch=lch,  # type: ignore[arg-type]
                ldraw_code=entry.get("ldraw_code", entry["id"]),
                is_neutral=is_neutral,
            ))

        lab_array = np.array([c.lab for c in colors], dtype=np.float64)
        rgb_array = np.array([c.rgb for c in colors], dtype=np.float64)
        lch_array = np.array([c.lch for c in colors], dtype=np.float64)
        neutral_mask = np.array([c.is_neutral for c in colors], dtype=bool)

        logger.info("Loaded palette with %d colors (%d neutral, %d chromatic)",
                   len(colors), neutral_mask.sum(), (~neutral_mask).sum())
        return Palette(
            colors=colors,
            _lab_array=lab_array,
            _rgb_array=rgb_array,
            _lch_array=lch_array,
            _neutral_mask=neutral_mask,
        )

    def nearest(self, rgb: tuple[int, int, int]) -> PaletteColor:
        """Find the nearest palette color to the given RGB value (Lab ΔE)."""
        lab = _rgb_to_lab_approx(*rgb)
        lab_arr = np.array(lab, dtype=np.float64)
        dists = np.sqrt(np.sum((self._lab_array - lab_arr) ** 2, axis=1))
        idx = int(np.argmin(dists))
        return self.colors[idx]

    def nearest_batch(
        self,
        rgbs: np.ndarray,
        c_gray_threshold: float = 10.0,
        hue_weight: float = 1.0,
        lightness_weight: float = 1.0,
        chroma_weight: float = 1.0,
    ) -> list[PaletteColor]:
        """Find nearest palette colors using perceptual matching.

        Uses chroma-aware perceptual matching that maximizes human satisfaction:
        - For low-chroma (grays): prioritizes lightness
        - For high-chroma (vivid): prioritizes hue
        - Smoothly transitions between the two

        Parameters
        ----------
        rgbs : np.ndarray
            (N, 3) uint8 or int RGB values.
        c_gray_threshold : float
            Chroma threshold below which hue is meaningless (default 10)
        hue_weight : float
            Multiplier for hue importance (default 1.0).
        lightness_weight : float
            Multiplier for lightness importance (default 1.0).
        chroma_weight : float
            Multiplier for chroma/saturation importance (default 1.0).

        Returns
        -------
        list[PaletteColor]
            One palette color per input.
        """
        # Handle empty input
        if len(rgbs) == 0:
            return []

        # Ensure rgbs is 2D (N, 3)
        rgbs = np.atleast_2d(rgbs)
        if rgbs.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) array, got shape {rgbs.shape}")

        # Convert all to Lab and LCh
        labs = np.array(
            [_rgb_to_lab_approx(int(r), int(g), int(b)) for r, g, b in rgbs],
            dtype=np.float64,
        )
        lchs = np.array([_lab_to_lch(*lab) for lab in labs], dtype=np.float64)

        # For each input color, find best match using perceptual scoring
        matched_indices = []
        for i in range(len(rgbs)):
            L_reg, C_reg, h_reg = lchs[i]

            # Calculate perceptual scores for all palette colors
            scores = np.array([
                _perceptual_color_score(
                    L_reg, C_reg, h_reg,
                    self._lch_array[j, 0],  # L_pal
                    self._lch_array[j, 1],  # C_pal
                    self._lch_array[j, 2],  # h_pal
                    c_gray_threshold,
                    hue_weight,
                    lightness_weight,
                    chroma_weight,
                )
                for j in range(len(self.colors))
            ])

            # Select color with lowest score
            best_idx = int(np.argmin(scores))
            matched_indices.append(best_idx)

            # DEBUG: Log first 5 color matches
            if i < 5:
                rgb_in = tuple(rgbs[i])
                lab_in = tuple(labs[i])
                lch_in = tuple(lchs[i])
                matched = self.colors[best_idx]
                best_score = scores[best_idx]

                # Show top 3 closest colors for comparison
                sorted_indices = np.argsort(scores)[:3]
                top3 = [(self.colors[int(j)].name, scores[int(j)]) for j in sorted_indices]

                is_neutral = C_reg < c_gray_threshold
                logger.debug(
                    "Color match %d: RGB%s → LCh(L=%.1f, C=%.1f, h=%.1f) [%s] → %s RGB%s (score=%.4f) | Top3: %s",
                    i, rgb_in, lch_in[0], lch_in[1], lch_in[2],
                    "neutral" if is_neutral else "chromatic",
                    matched.name, matched.rgb, best_score, top3
                )

        return [self.colors[idx] for idx in matched_indices]

    def filter_by_names(self, color_names: list[str]) -> "Palette":
        """Create a new palette containing only colors with the specified names.

        Parameters
        ----------
        color_names : list[str]
            List of color names to include (case-insensitive).
            If empty, returns the original palette unchanged.

        Returns
        -------
        Palette
            New palette with only the specified colors.

        Raises
        ------
        ValueError
            If no colors match the specified names.
        """
        # If no filter specified, return original palette
        if not color_names:
            return self

        # Normalize color names for case-insensitive matching
        normalized_names = {name.lower() for name in color_names}

        # Filter colors by name
        filtered_colors = [
            c for c in self.colors
            if c.name.lower() in normalized_names
        ]

        if not filtered_colors:
            raise ValueError(
                f"No colors found matching names: {color_names}. "
                f"Available colors: {[c.name for c in self.colors]}"
            )

        # Rebuild all arrays (including LCh and neutral mask)
        lab_array = np.array([c.lab for c in filtered_colors], dtype=np.float64)
        rgb_array = np.array([c.rgb for c in filtered_colors], dtype=np.float64)
        lch_array = np.array([c.lch for c in filtered_colors], dtype=np.float64)
        neutral_mask = np.array([c.is_neutral for c in filtered_colors], dtype=bool)

        logger.info(
            "Filtered palette from %d to %d colors based on supported_color_names",
            len(self.colors),
            len(filtered_colors),
        )

        return Palette(
            colors=filtered_colors,
            _lab_array=lab_array,
            _rgb_array=rgb_array,
            _lch_array=lch_array,
            _neutral_mask=neutral_mask,
        )


    def filter_by_available_colors(
        self, available_colors: "frozenset[int] | set[int] | None"
    ) -> "Palette":
        """Create a new palette containing only colors available for a specific part.

        Parameters
        ----------
        available_colors : frozenset[int] | set[int] | None
            Set of LDraw color codes this part is produced in.
            If None or empty, returns the original palette unchanged
            (permissive: part assumed available in all colors).

        Returns
        -------
        Palette
            New palette with only the available colors, or the original
            palette if no filtering is needed.
        """
        # If no restriction, return original palette
        if not available_colors:
            return self

        # Filter colors by LDraw code
        filtered_colors = [
            c for c in self.colors if c.ldraw_code in available_colors
        ]

        # If no colors match, return original palette (permissive fallback)
        if not filtered_colors:
            logger.debug(
                "No palette colors match available_colors %s; using full palette",
                available_colors,
            )
            return self

        # Rebuild arrays
        lab_array = np.array([c.lab for c in filtered_colors], dtype=np.float64)
        rgb_array = np.array([c.rgb for c in filtered_colors], dtype=np.float64)
        lch_array = np.array([c.lch for c in filtered_colors], dtype=np.float64)
        neutral_mask = np.array([c.is_neutral for c in filtered_colors], dtype=bool)

        return Palette(
            colors=filtered_colors,
            _lab_array=lab_array,
            _rgb_array=rgb_array,
            _lch_array=lch_array,
            _neutral_mask=neutral_mask,
        )


def _rgb_to_lab_approx(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Approximate RGB -> CIE Lab conversion.

    Uses the standard sRGB -> XYZ -> Lab pipeline with D65 illuminant.
    """
    # sRGB to linear
    def linearize(c: float) -> float:
        c /= 255.0
        if c <= 0.04045:
            return c / 12.92
        return ((c + 0.055) / 1.055) ** 2.4

    rl = linearize(float(r))
    gl = linearize(float(g))
    bl = linearize(float(b))

    # Linear RGB to XYZ (D65)
    x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl

    # XYZ to Lab (D65 white point)
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def f(t: float) -> float:
        if t > 0.008856:
            return t ** (1.0 / 3.0)
        return 7.787 * t + 16.0 / 116.0

    fx = f(x / xn)
    fy = f(y / yn)
    fz = f(z / zn)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)

    return (L, a, b_val)


def _lab_to_lch(L: float, a: float, b: float) -> tuple[float, float, float]:
    """Convert Lab to LCh (Lightness, Chroma, Hue).

    Parameters
    ----------
    L : float
        Lightness (0-100)
    a : float
        Green-red axis
    b : float
        Blue-yellow axis

    Returns
    -------
    tuple[float, float, float]
        (L, C, h) where:
        - L: Lightness (same as input)
        - C: Chroma (0+)
        - h: Hue angle in degrees (0-360)
    """
    import math

    C = math.sqrt(a * a + b * b)
    h = math.atan2(b, a) * 180.0 / math.pi
    if h < 0:
        h += 360.0

    return (L, C, h)


def _hue_distance(h1: float, h2: float) -> float:
    """Calculate circular distance between two hue angles in degrees.

    Parameters
    ----------
    h1, h2 : float
        Hue angles in degrees (0-360)

    Returns
    -------
    float
        Smallest angular distance (0-180)
    """
    diff = abs(h1 - h2)
    return min(diff, 360.0 - diff)


def _perceptual_color_score(
    L_reg: float,
    C_reg: float,
    h_reg: float,
    L_pal: float,
    C_pal: float,
    h_pal: float,
    C_gray_threshold: float = 10.0,
    hue_weight: float = 1.0,
    lightness_weight: float = 1.0,
    chroma_weight: float = 1.0,
) -> float:
    """Calculate perceptual color matching score.

    Uses chroma-aware weighting that maximizes human satisfaction:
    - For low-chroma (grays): prioritize lightness
    - For high-chroma (vivid): prioritize hue
    - Smoothly transition between the two

    Parameters
    ----------
    L_reg, C_reg, h_reg : float
        Region color in LCh (representative color)
    L_pal, C_pal, h_pal : float
        Palette color in LCh
    C_gray_threshold : float
        Chroma threshold below which hue is meaningless (default 10)
    hue_weight : float
        Multiplier for hue importance (default 1.0). Higher = hue matters more.
    lightness_weight : float
        Multiplier for lightness importance (default 1.0). Higher = lightness matters more.
    chroma_weight : float
        Multiplier for chroma/saturation importance (default 1.0). Higher = saturation matters more.

    Returns
    -------
    float
        Score (lower is better)
    """
    # For neutral regions, use lightness-first scoring
    if C_reg < C_gray_threshold:
        # Lightness dominant, small chroma penalty (apply user weights)
        score = lightness_weight * abs(L_reg - L_pal) + 0.25 * chroma_weight * abs(C_reg - C_pal)
        return score

    # For chromatic regions, use chroma-aware weighted scoring
    # Calculate component distances
    delta_h = _hue_distance(h_reg, h_pal)
    H = delta_h / 180.0  # Normalize to 0-1

    delta_c = abs(C_reg - C_pal)
    C_dist = delta_c / 100.0  # Normalize

    delta_l = abs(L_reg - L_pal)
    L_dist = delta_l / 100.0  # Normalize

    # Chroma-aware weight calculation
    # t = 0 for low chroma, t = 1 for vivid colors
    t = max(0.0, min(1.0, (C_reg - 10.0) / 30.0))

    # Base weights that vary with chroma
    wH = 1.4 * t + 0.2   # Hue dominates when vivid
    wC = 0.7 * t + 0.1   # Chroma matters more when vivid
    wL = 0.2 * (1.0 - t) + 0.05  # Lightness matters more when dull

    # Apply user weight multipliers
    wH *= hue_weight
    wC *= chroma_weight
    wL *= lightness_weight

    score = wH * H + wC * C_dist + wL * L_dist

    return score


# ---------------------------------------------------------------------------
# Convenience: resolve palette path from catalog palette name
# ---------------------------------------------------------------------------

def resolve_palette_path(palette_name: str) -> Path:
    """Resolve a palette name to its JSON file path.

    Looks in rubric/catalog/palettes/ directory.
    """
    palettes_dir = Path(__file__).parent.parent / "catalog" / "palettes"
    path = palettes_dir / f"{palette_name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Palette '{palette_name}' not found at {path}"
        )
    return path

