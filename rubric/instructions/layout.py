"""PDF layout engine for brick build instructions.

Produces a 5.5 in x 8.5 in half-letter booklet with:
- Cover page (logo on top, front/back model renders side by side)
- Safety and warnings page
- Step pages: every step uses a 3-panel layout (2 steps per page)
- Bill of materials pages at the end

Each step panel contains:
- Step number badge
- Locator graphic (top-left) and zoomed-out render (top-right)
- Zoomed-in render (full width, bottom)
- Parts key with rendered thumbnails and quantity counts
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fpdf import FPDF

from rubric.catalog.catalog import Catalog, PartDef
from rubric.instructions.render import LDRAW_COLOR_RGB, _color_for_id
from rubric.pack.pack_1x1 import Placement

logger = logging.getLogger(__name__)

# Page dimensions in mm (5.5 in x 8.5 in half-letter booklet)
PAGE_W_MM = 139.7   # 5.5 inches
PAGE_H_MM = 215.9   # 8.5 inches

# Margins
MARGIN_MM = 5.0

# Derived dimensions
USABLE_W = PAGE_W_MM - 2 * MARGIN_MM
USABLE_H = PAGE_H_MM - 2 * MARGIN_MM

# Every step uses a half-page slot (2 steps per page)
SLOT_H = USABLE_H / 2.0

# Within each slot
CELL_PAD = 1.5
STEP_BADGE_SIZE = 6.0
PARTS_KEY_H = 12.0


# ---------------------------------------------------------------------------
# Helper: colour name lookup
# ---------------------------------------------------------------------------

_COLOR_NAMES: dict[int, str] = {
    0: "Black", 1: "Blue", 2: "Green", 4: "Red", 7: "Light Gray",
    14: "Yellow", 15: "White", 19: "Tan", 25: "Orange", 70: "Reddish Brown",
    71: "Light Bluish Gray", 72: "Dark Bluish Gray",
}


def _color_name(color_id: int) -> str:
    return _COLOR_NAMES.get(color_id, f"Color {color_id}")


def _part_display_name(part: PartDef) -> str:
    """Human-readable name for a part, e.g. 'Brick 1x4' or 'Plate 2x2'."""
    w, d = part.size_studs
    ptype = part.type.capitalize()
    return f"{ptype} {w}x{d}"


# ---------------------------------------------------------------------------
# PDF builder
# ---------------------------------------------------------------------------

class InstructionsPDF(FPDF):
    """Custom FPDF subclass for brick instruction booklets."""

    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm",
                         format=(PAGE_W_MM, PAGE_H_MM))
        self.set_auto_page_break(auto=False)
        self.set_margins(MARGIN_MM, MARGIN_MM, MARGIN_MM)
        self.set_font("Helvetica", size=8)

    # -- Cover page --------------------------------------------------------

    def add_cover_page(
        self,
        model_render_path_front: Path,
        model_render_path_back: Path,
        model_name: str = "Build Set",
        total_parts: int = 0,
        total_steps: int = 0,
        cover_image_path: Optional[Path] = None,
        logo_path: Optional[Path] = None,
    ) -> None:
        """Add a cover page with logo on top and side-by-side model renders."""
        self.add_page()

        y_cursor = MARGIN_MM + 2

        # --- Logo at top (if available) ---
        if logo_path and logo_path.exists():
            logo_w = USABLE_W * 0.6
            logo_h = 30
            logo_x = MARGIN_MM + (USABLE_W - logo_w) / 2.0
            try:
                self.image(
                    str(logo_path), x=logo_x, y=y_cursor,
                    w=logo_w, h=logo_h, keep_aspect_ratio=True,
                )
            except Exception as e:
                logger.warning("Failed to embed logo: %s", e)
            y_cursor += logo_h + 4

        # --- Title ---
        self.set_font("Helvetica", "B", 16)
        self.set_xy(MARGIN_MM, y_cursor)
        self.cell(USABLE_W, 8, model_name, align="C",
                  new_x="LMARGIN", new_y="NEXT")
        y_cursor = self.get_y() + 2

        # --- Two model renders side by side ---
        render_area_h = PAGE_H_MM - y_cursor - 30
        half_w = (USABLE_W - 6) / 2.0

        if model_render_path_front.exists():
            self.image(str(model_render_path_front), x=MARGIN_MM, y=y_cursor,
                       w=half_w, h=render_area_h, keep_aspect_ratio=True)

        if model_render_path_back.exists():
            self.image(str(model_render_path_back),
                       x=MARGIN_MM + half_w + 6, y=y_cursor,
                       w=half_w, h=render_area_h, keep_aspect_ratio=True)

        # Labels
        self.set_font("Helvetica", "I", 7)
        label_y = y_cursor + render_area_h - 1
        self.set_xy(MARGIN_MM, label_y)
        self.cell(half_w, 4, "Front View", align="C")
        self.set_xy(MARGIN_MM + half_w + 6, label_y)
        self.cell(half_w, 4, "Back View", align="C")

        # --- Stats at bottom ---
        self.set_font("Helvetica", "", 9)
        self.set_xy(MARGIN_MM, PAGE_H_MM - 18)
        self.cell(USABLE_W, 5,
                  f"{total_parts} pieces  |  {total_steps} steps",
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "I", 7)
        self.cell(USABLE_W, 4, "Built with Rubric", align="C")

    # -- Safety page -------------------------------------------------------

    def add_safety_page(self) -> None:
        """Add a safety and warnings page (always page 2)."""
        self.add_page()
        y = MARGIN_MM + 10

        self.set_font("Helvetica", "B", 28)
        self.set_text_color(200, 50, 50)
        self.set_xy(MARGIN_MM, y)
        self.cell(USABLE_W, 12, "! WARNING !", align="C",
                  new_x="LMARGIN", new_y="NEXT")
        y = self.get_y() + 4
        self.set_text_color(0, 0, 0)

        self.set_draw_color(200, 50, 50)
        self.set_line_width(0.5)
        self.line(MARGIN_MM + 15, y, PAGE_W_MM - MARGIN_MM - 15, y)
        y += 6

        warnings = [
            ("CHOKING HAZARD",
             "Small parts. Not suitable for children under 3 years."),
            ("RECOMMENDED AGE",
             "This building set is designed for ages 8 and up. "
             "Younger children should be supervised by an adult "
             "during assembly."),
            ("SMALL PARTS",
             "This set contains small interlocking brick pieces. "
             "Keep away from infants and toddlers to prevent "
             "choking or ingestion."),
            ("SHARP EDGES",
             "Some pieces may have edges that could cause discomfort "
             "if stepped on. Store pieces in a safe container when "
             "not in use."),
            ("NOT A TOY FOR VERY YOUNG CHILDREN",
             "This product contains small elements that can be "
             "swallowed or inhaled. Keep out of reach of children "
             "under 3 years of age."),
        ]

        for title, body in warnings:
            if y > PAGE_H_MM - 40:
                break
            self.set_font("Helvetica", "B", 9)
            self.set_xy(MARGIN_MM + 5, y)
            self.cell(USABLE_W - 10, 5, title,
                      new_x="LMARGIN", new_y="NEXT")
            y = self.get_y()
            self.set_font("Helvetica", "", 8)
            self.set_xy(MARGIN_MM + 5, y)
            self.multi_cell(USABLE_W - 10, 4, body)
            y = self.get_y() + 4

        sep_y = PAGE_H_MM - 35
        self.set_draw_color(200, 50, 50)
        self.set_line_width(0.5)
        self.line(MARGIN_MM + 15, sep_y,
                  PAGE_W_MM - MARGIN_MM - 15, sep_y)

        self.set_font("Helvetica", "I", 7)
        self.set_xy(MARGIN_MM, sep_y + 4)
        self.multi_cell(
            USABLE_W, 3.5,
            "Please read and follow all safety instructions before "
            "beginning assembly. Adult supervision is recommended for "
            "younger builders. Keep packaging and instructions for "
            "future reference. This building set is a construction toy. "
            "Pieces should be assembled as shown in the instructions.",
            align="C",
        )
        self.set_text_color(0, 0, 0)
        self.set_draw_color(0, 0, 0)

    # -- Step pages --------------------------------------------------------

    def add_step_pages(self, step_data_list: list[dict]) -> None:
        """Add step pages -- every step uses the 3-panel layout, 2 per page.

        Parameters
        ----------
        step_data_list : list[dict]
            Each dict has keys:
            - step_number: int
            - render_path: Path            (zoomed-in)
            - render_path_zoomed_out: Path  (zoomed-out)
            - locator_path: Path or None
            - parts_key: list[dict]
            - is_dual_angle: bool           (always True)
        """
        for i in range(0, len(step_data_list), 2):
            page_steps = step_data_list[i:i + 2]
            self._emit_step_page(page_steps)

    def _emit_step_page(self, steps: list[dict]) -> None:
        """Emit one page with 1 or 2 steps (half-page each)."""
        if not steps:
            return
        self.add_page()

        # Separator line between the two slots
        if len(steps) >= 2:
            sep_y = MARGIN_MM + SLOT_H
            self.set_draw_color(210, 210, 210)
            self.set_line_width(0.3)
            self.line(MARGIN_MM, sep_y,
                      PAGE_W_MM - MARGIN_MM, sep_y)

        for i, sd in enumerate(steps):
            slot_x = MARGIN_MM
            slot_y = MARGIN_MM + i * SLOT_H
            self._draw_step_panel(
                slot_x, slot_y, USABLE_W, SLOT_H, sd,
            )

    def _draw_step_panel(
        self, x: float, y: float, w: float, h: float, sd: dict,
    ) -> None:
        """Draw a 3-panel step in a full-width half-page slot.

        Layout::

            +-------------+-------------+
            |  (badge)    |             |
            |  Locator    |  ZoomOut    |
            +-------------+-------------+
            |                           |
            |        ZoomIn             |
            |                           |
            +---------------------------+
            |        Parts Key          |
            +---------------------------+
        """
        step_num = sd["step_number"]
        locator_path = sd.get("locator_path")
        render_zoomed_out = sd.get("render_path_zoomed_out")
        render_zoomed_in = sd.get("render_path")
        parts_key = sd.get("parts_key", [])

        inner_x = x + CELL_PAD
        inner_y = y + CELL_PAD
        inner_w = w - 2 * CELL_PAD
        inner_h = h - 2 * CELL_PAD

        # Vertical budget
        fixed_v = STEP_BADGE_SIZE + 1 + 2 + 2 + PARTS_KEY_H
        image_v = inner_h - fixed_v
        top_img_h = image_v * 0.45
        bot_img_h = image_v * 0.55

        half_w = (inner_w - 2) / 2.0

        # Step number badge
        self._draw_step_badge(inner_x, inner_y, step_num)

        # --- Top row: locator (left) + zoomed-out (right) ---
        top_img_y = inner_y + STEP_BADGE_SIZE + 1

        if locator_path and Path(locator_path).exists():
            try:
                self.image(str(locator_path), x=inner_x, y=top_img_y,
                           w=half_w, h=top_img_h,
                           keep_aspect_ratio=True)
            except Exception as e:
                logger.warning("Locator step %d: %s", step_num, e)

        right_x = inner_x + half_w + 2
        if render_zoomed_out and Path(render_zoomed_out).exists():
            try:
                self.image(str(render_zoomed_out), x=right_x, y=top_img_y,
                           w=half_w, h=top_img_h,
                           keep_aspect_ratio=True)
            except Exception as e:
                logger.warning("Zoom-out step %d: %s", step_num, e)

        # --- Bottom row: zoomed-in (full width) ---
        bottom_y = top_img_y + top_img_h + 2
        if render_zoomed_in and Path(render_zoomed_in).exists():
            try:
                self.image(str(render_zoomed_in), x=inner_x, y=bottom_y,
                           w=inner_w, h=bot_img_h,
                           keep_aspect_ratio=True)
            except Exception as e:
                logger.warning("Zoom-in step %d: %s", step_num, e)

        # Parts key at bottom
        key_y = y + h - CELL_PAD - PARTS_KEY_H
        self._draw_parts_key(inner_x, key_y, inner_w, PARTS_KEY_H,
                             parts_key)

    # -- Shared drawing helpers --------------------------------------------

    def _draw_step_badge(self, x: float, y: float, step_num: int) -> None:
        """Draw a filled circle step number badge."""
        badge_cx = x + STEP_BADGE_SIZE / 2 + 1
        badge_cy = y + STEP_BADGE_SIZE / 2 + 1
        self.set_fill_color(50, 50, 50)
        self.ellipse(
            badge_cx - STEP_BADGE_SIZE / 2,
            badge_cy - STEP_BADGE_SIZE / 2,
            STEP_BADGE_SIZE, STEP_BADGE_SIZE, style="F",
        )
        num_str = str(step_num)
        font_size = 7
        if len(num_str) >= 3:
            font_size = 6
        elif len(num_str) >= 2:
            font_size = 6.5
        self.set_font("Helvetica", "B", font_size)
        self.set_text_color(255, 255, 255)
        tw = self.get_string_width(num_str)
        text_x = badge_cx - tw / 2
        text_y = badge_cy + font_size * 0.13
        self.text(text_x, text_y, num_str)
        self.set_text_color(0, 0, 0)

    def _draw_parts_key(
        self, x: float, y: float, w: float, h: float,
        parts_key: list[dict],
    ) -> None:
        """Draw the parts key strip showing part thumbnails with counts."""
        if not parts_key:
            return

        self.set_fill_color(245, 245, 245)
        self.rect(x, y, w, h, style="F")

        n = len(parts_key)
        if n == 0:
            return

        box_width = w / n
        thumb_h = h * 0.85
        thumb_w = thumb_h * (4.0 / 3.0)
        label_h = 3.0

        for i, pk in enumerate(parts_key):
            box_x = x + i * box_width
            count = pk.get("count", 1)
            thumb_path = pk.get("thumbnail_path")
            color_rgb = pk.get("color_rgb", (163, 162, 164))

            thumb_x = box_x + (box_width - thumb_w) / 2.0
            available_h = h - label_h
            thumb_y = y + (available_h - thumb_h) / 2.0

            if thumb_w > box_width - 1.0:
                sf = (box_width - 1.0) / thumb_w
                thumb_w_s = thumb_w * sf
                thumb_h_s = thumb_h * sf
                thumb_x = box_x + (box_width - thumb_w_s) / 2.0
                thumb_y = y + (available_h - thumb_h_s) / 2.0
            else:
                thumb_w_s = thumb_w
                thumb_h_s = thumb_h

            if thumb_path and Path(thumb_path).exists():
                try:
                    self.image(str(thumb_path), x=thumb_x, y=thumb_y,
                               w=thumb_w_s, h=thumb_h_s,
                               keep_aspect_ratio=False)
                except Exception:
                    self._draw_color_rect(thumb_x, thumb_y,
                                          thumb_w_s, thumb_h_s, color_rgb)
            else:
                self._draw_color_rect(thumb_x, thumb_y,
                                      thumb_w_s, thumb_h_s, color_rgb)

            self.set_font("Helvetica", "B", 6)
            self.set_text_color(30, 30, 30)
            label = f"{count}x"
            lw = self.get_string_width(label)
            label_x = box_x + (box_width - lw) / 2.0
            label_y = y + h - label_h
            self.set_xy(label_x, label_y)
            self.cell(lw, label_h, label)

        self.set_text_color(0, 0, 0)

    def _draw_color_rect(
        self, x: float, y: float, w: float, h: float,
        rgb: tuple[int, int, int],
    ) -> None:
        """Draw a coloured rectangle with a thin border."""
        r, g, b = rgb
        self.set_fill_color(r, g, b)
        self.set_draw_color(max(0, r - 40), max(0, g - 40), max(0, b - 40))
        self.set_line_width(0.3)
        self.rect(x, y, w, h, style="DF")

    # -- BOM pages ---------------------------------------------------------

    def add_bom_pages(
        self,
        placements: list[Placement],
        catalog: Catalog,
        thumbnail_dir: Optional[Path] = None,
    ) -> None:
        """Add bill-of-materials pages at the end of the booklet."""
        counter: Counter[tuple[str, int]] = Counter()
        for p in placements:
            counter[(p.part_id, p.color_id)] += 1

        items = sorted(counter.items(), key=lambda x: (x[0][0], x[0][1]))

        rows_per_page = 18
        col_widths = [16, 12, 45, 35, 20]
        header_labels = ["", "Qty", "Part", "Color", "LDraw"]

        for page_start in range(0, len(items), rows_per_page):
            self.add_page()
            page_items = items[page_start:page_start + rows_per_page]

            self.set_font("Helvetica", "B", 14)
            self.set_xy(MARGIN_MM, MARGIN_MM + 2)
            if page_start == 0:
                self.cell(USABLE_W, 8, "Bill of Materials", align="C",
                          new_x="LMARGIN", new_y="NEXT")
                total = sum(counter.values())
                self.set_font("Helvetica", "", 9)
                self.cell(USABLE_W, 5, f"Total: {total} pieces",
                          align="C", new_x="LMARGIN", new_y="NEXT")
            else:
                self.cell(USABLE_W, 8, "Bill of Materials (continued)",
                          align="C", new_x="LMARGIN", new_y="NEXT")

            table_y = self.get_y() + 4
            table_x = MARGIN_MM

            self.set_font("Helvetica", "B", 7)
            self.set_fill_color(230, 230, 230)
            hx = table_x
            for ci, label in enumerate(header_labels):
                self.set_xy(hx, table_y)
                self.cell(col_widths[ci], 6, label, border=1,
                          fill=True, align="C")
                hx += col_widths[ci]
            table_y += 6

            self.set_font("Helvetica", "", 7)
            row_h = 10
            for (part_id, color_id), qty in page_items:
                try:
                    part = catalog.get_part(part_id)
                except KeyError:
                    continue

                rgb = _color_for_id(color_id)
                hx = table_x

                self.set_xy(hx, table_y)
                self.cell(col_widths[0], row_h, "", border=1)
                if thumbnail_dir:
                    thumb_file = (thumbnail_dir
                                  / f"part_{part_id}_{color_id}.png")
                    if thumb_file.exists():
                        try:
                            self.image(
                                str(thumb_file),
                                x=hx + 1, y=table_y + 1,
                                w=col_widths[0] - 2, h=row_h - 2,
                                keep_aspect_ratio=True)
                        except Exception:
                            self._draw_color_rect(
                                hx + 2, table_y + 2,
                                col_widths[0] - 4, row_h - 4, rgb)
                    else:
                        self._draw_color_rect(
                            hx + 2, table_y + 2,
                            col_widths[0] - 4, row_h - 4, rgb)
                else:
                    self._draw_color_rect(
                        hx + 2, table_y + 2,
                        col_widths[0] - 4, row_h - 4, rgb)
                hx += col_widths[0]

                self.set_xy(hx, table_y)
                self.cell(col_widths[1], row_h, str(qty),
                          border=1, align="C")
                hx += col_widths[1]

                self.set_xy(hx, table_y)
                self.cell(col_widths[2], row_h,
                          _part_display_name(part),
                          border=1, align="L")
                hx += col_widths[2]

                self.set_xy(hx, table_y)
                self.cell(col_widths[3], row_h, _color_name(color_id),
                          border=1, align="L")
                hx += col_widths[3]

                self.set_xy(hx, table_y)
                self.cell(col_widths[4], row_h, part.ldraw_id or "-",
                          border=1, align="C")

                table_y += row_h


def build_pdf(
    step_data_list: list[dict],
    model_render_path_front: Path,
    model_render_path_back: Path,
    placements: list[Placement],
    catalog: Catalog,
    output_path: Path,
    model_name: str = "Build Set",
    cover_image_path: Optional[Path] = None,
    thumbnail_dir: Optional[Path] = None,
    logo_path: Optional[Path] = None,
) -> Path:
    """Assemble the complete instruction booklet PDF.

    Parameters
    ----------
    step_data_list : list[dict]
        Per-step data dicts with keys: step_number, render_path,
        parts_key, is_dual_angle, locator_path, render_path_zoomed_out.
    model_render_path_front / _back : Path
        Front/back view renders for cover page.
    placements : list[Placement]
        All placements (for BOM).
    catalog : Catalog
        Runtime catalog.
    output_path : Path
        Where to write the PDF.
    model_name : str
        Model name for cover page.
    cover_image_path : Path or None
        Optional user-provided cover image.
    thumbnail_dir : Path or None
        Directory containing part thumbnails.
    logo_path : Path or None
        Path to logo image for the cover page.

    Returns
    -------
    Path
        Path to the written PDF.
    """
    pdf = InstructionsPDF()

    total_steps = len(step_data_list)
    total_parts = len(placements)

    pdf.add_cover_page(
        model_render_path_front,
        model_render_path_back,
        model_name=model_name,
        total_parts=total_parts,
        total_steps=total_steps,
        cover_image_path=(Path(cover_image_path)
                          if cover_image_path else None),
        logo_path=Path(logo_path) if logo_path else None,
    )

    pdf.add_safety_page()
    pdf.add_step_pages(step_data_list)
    pdf.add_bom_pages(placements, catalog, thumbnail_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))

    logger.info("Instructions PDF written: %s (%d pages)",
                output_path, pdf.pages_count)
    return output_path
