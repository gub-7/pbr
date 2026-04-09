#!/usr/bin/env python3
"""Interactive utility to populate catalog quantities.

This script reads a catalog file and prompts the user to enter the quantity
they have for each part/color combination. It then saves the updated catalog
with the quantities section populated.

Usage:
    python -m rubric.scripts.populate_catalog_quantities --catalog catalogs/my_catalog.json

The script will:
1. Load the existing catalog
2. Display each part/color combination
3. Prompt for quantity (press Enter to skip, 0 for unavailable, number for limit)
4. Save the updated catalog with quantities
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from rubric.catalog.catalog import Catalog, load_catalog


def get_color_name(color_id: int) -> str:
    """Get a human-readable color name for an LDraw color code."""
    # Common LDraw color names
    COLOR_NAMES = {
        0: "Black",
        1: "Blue",
        2: "Green",
        3: "Dark Turquoise",
        4: "Red",
        5: "Dark Pink",
        6: "Brown",
        7: "Light Gray",
        8: "Dark Gray",
        9: "Light Blue",
        10: "Bright Green",
        11: "Light Turquoise",
        12: "Salmon",
        13: "Pink",
        14: "Yellow",
        15: "White",
        19: "Tan",
        22: "Purple",
        25: "Orange",
        26: "Magenta",
        27: "Lime",
        28: "Dark Tan",
        29: "Medium Lavender",
        33: "Trans Dark Blue",
        36: "Trans Red",
        46: "Trans Yellow",
        47: "Trans Clear",
        70: "Reddish Brown",
        71: "Light Bluish Gray",
        72: "Dark Bluish Gray",
        73: "Medium Blue",
        78: "Light Nougat",
        84: "Medium Nougat",
        85: "Dark Purple",
        226: "Bright Light Yellow",
        272: "Dark Blue",
        288: "Dark Green",
        308: "Dark Brown",
        320: "Dark Red",
        326: "Yellowish Green",
        330: "Bright Green",
        378: "Sand Green",
        379: "Sand Green (alt)",
        484: "Dark Orange",
    }
    return COLOR_NAMES.get(color_id, f"Color {color_id}")


def format_part_name(part_id: str) -> str:
    """Format a part ID into a more readable name."""
    # Convert part_id like "brick_2x4x3" to "2×4×3 Brick"
    parts = part_id.split("_")
    if len(parts) >= 2:
        part_type = parts[0].capitalize()
        dimensions = parts[1] if len(parts) > 1 else ""

        # Replace 'x' with '×' for better readability
        dimensions = dimensions.replace("x", "×")

        return f"{dimensions} {part_type}"
    return part_id


def populate_quantities_interactive(
    catalog_path: Path,
    output_path: Optional[Path] = None,
    resume: bool = False,
) -> None:
    """Interactively populate catalog quantities.

    Parameters
    ----------
    catalog_path : Path
        Path to the catalog JSON file.
    output_path : Path, optional
        Path to save the updated catalog. If None, overwrites the input file.
    resume : bool
        If True, skip part/color combinations that already have quantities defined.
    """
    print("=" * 70)
    print("CATALOG QUANTITY POPULATION UTILITY")
    print("=" * 70)
    print()

    # Load catalog
    print(f"Loading catalog: {catalog_path}")
    catalog = load_catalog(catalog_path)
    print(f"  ✓ Loaded {len(catalog.parts)} parts, {len(catalog.colors)} colors")
    print()

    # Load raw JSON to preserve structure
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog_json = json.load(f)

    # Initialize quantities section if it doesn't exist
    if "quantities" not in catalog_json:
        catalog_json["quantities"] = {}

    quantities = catalog_json["quantities"]

    # Build list of all part/color combinations
    part_color_combos: list[tuple[str, int]] = []
    for part in catalog.parts:
        for color_id in catalog.colors:
            part_color_combos.append((part.part_id, color_id))

    total_combos = len(part_color_combos)
    print(f"Total part/color combinations: {total_combos}")

    if resume:
        existing_count = len([k for k in quantities.keys() if ":" in k])
        print(f"Existing quantities defined: {existing_count}")
        print("Resuming - will skip combinations that already have quantities.")

    print()
    print("Instructions:")
    print("  • Press Enter to skip (unlimited quantity)")
    print("  • Enter '0' for unavailable (part not in your inventory)")
    print("  • Enter a number for maximum quantity")
    print("  • Enter 'q' to quit and save")
    print("  • Enter 's' to skip remaining and save")
    print()
    input("Press Enter to start...")
    print()

    # Process each combination
    processed = 0
    skipped = 0
    updated = 0

    for idx, (part_id, color_id) in enumerate(part_color_combos, 1):
        key = f"{part_id}:{color_id}"

        # Skip if resuming and quantity already defined
        if resume and key in quantities:
            skipped += 1
            continue

        # Get current quantity if exists
        current_qty = quantities.get(key)
        current_str = f" [current: {current_qty}]" if current_qty is not None else ""

        # Display part info
        part = catalog.get_part(part_id)
        part_name = format_part_name(part_id)
        color_name = get_color_name(color_id)

        print(f"[{idx}/{total_combos}] {part_name} in {color_name}{current_str}")
        print(f"  Part ID: {part_id}, Color ID: {color_id}")
        print(f"  Dimensions: {part.width}×{part.depth}×{part.height_plates} studs")

        while True:
            response = input(f"  Quantity (Enter/0/number/q/s): ").strip().lower()

            if response == "q":
                print("\nQuitting and saving...")
                break
            elif response == "s":
                print("\nSkipping remaining and saving...")
                break
            elif response == "":
                # Skip - unlimited
                if key in quantities:
                    del quantities[key]
                processed += 1
                print("  → Unlimited (skipped)")
                break
            else:
                try:
                    qty = int(response)
                    if qty < 0:
                        print("  ✗ Quantity must be 0 or positive. Try again.")
                        continue

                    quantities[key] = qty
                    processed += 1
                    updated += 1

                    if qty == 0:
                        print(f"  → Unavailable (quantity: 0)")
                    else:
                        print(f"  → Maximum quantity: {qty}")
                    break
                except ValueError:
                    print("  ✗ Invalid input. Enter a number, Enter, 'q', or 's'.")
                    continue

        print()

        # Check if user wants to quit
        if response == "q" or response == "s":
            break

    # Save updated catalog
    if output_path is None:
        output_path = catalog_path

    print("=" * 70)
    print("SAVING CATALOG")
    print("=" * 70)
    print(f"Output: {output_path}")
    print(f"  Processed: {processed} combinations")
    print(f"  Updated: {updated} with quantities")
    print(f"  Skipped: {skipped} (already defined)")
    print(f"  Total quantities defined: {len(quantities)}")
    print()

    # Write updated catalog
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(catalog_json, f, indent=2, ensure_ascii=False)

    print(f"✓ Catalog saved: {output_path}")
    print()
    print("Summary:")
    print(f"  • {len(quantities)} part/color combinations have quantity limits")
    print(f"  • {total_combos - len(quantities)} combinations are unlimited")
    print()


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Interactively populate catalog quantities",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Populate quantities for a catalog
  python -m rubric.scripts.populate_catalog_quantities --catalog catalogs/my_catalog.json

  # Save to a different file
  python -m rubric.scripts.populate_catalog_quantities \\
    --catalog catalogs/my_catalog.json \\
    --output catalogs/my_catalog_with_quantities.json

  # Resume from existing quantities (skip already-defined combinations)
  python -m rubric.scripts.populate_catalog_quantities \\
    --catalog catalogs/my_catalog.json \\
    --resume
        """,
    )

    parser.add_argument(
        "--catalog",
        type=Path,
        required=True,
        help="Path to the catalog JSON file",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Path to save the updated catalog (default: overwrite input file)",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing quantities (skip already-defined combinations)",
    )

    args = parser.parse_args()

    # Validate catalog path
    if not args.catalog.exists():
        print(f"Error: Catalog file not found: {args.catalog}", file=sys.stderr)
        sys.exit(1)

    try:
        populate_quantities_interactive(
            catalog_path=args.catalog,
            output_path=args.output,
            resume=args.resume,
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting without saving.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

