#!/usr/bin/env python3
"""
BrickLink Parts Catalog Scraper using ScraperAPI
Outputs: categories.csv, colors.csv, and per-category CSVs with parts and colors

Performance architecture:
  - Phase 1: Fetch all category pages concurrently (discover parts)
  - Phase 2: Fetch all part colors concurrently (each part = one task, all workers stay busy)
  - Phase 3: Write outputs

Resume by default: skips categories whose CSV already exists.
Use --rescrape to force a full re-scrape.
"""

import os
import sys
import csv
import json
import logging
import re
import time
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from urllib.parse import urljoin, parse_qs, urlparse

import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup

# ============================================================================
# Configuration
# ============================================================================

API_KEY = os.getenv("SCRAPER_API_KEY")
if not API_KEY:
    raise RuntimeError("SCRAPER_API_KEY environment variable not set")

SCRAPERAPI_URL = "https://api.scraperapi.com"
BASE_URL = "https://www.bricklink.com"
CONCURRENCY = 20
OUTPUT_DIR = Path("bricklink_data")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ============================================================================
# Data Models
# ============================================================================

@dataclass
class Category:
    item_type: str
    category_id: int
    category_name: str
    category_url: str
    part_count: Optional[int]
    source_page_url: str

@dataclass
class Color:
    color_id: int
    color_name: str

@dataclass
class PartListing:
    category_id: int
    category_name: str
    page_number: int
    part_no: str
    part_name: str
    part_url: str
    image_url: Optional[str]
    item_id: Optional[int]
    item_color_id: Optional[int]
    inventory_flag: bool
    source_page_url: str

@dataclass
class PartColor:
    part_no: str
    section: str
    color_name: str
    color_id: Optional[int]
    count: Optional[int]
    part_color_page_url: str

# ============================================================================
# HTTP Client (thread-safe)
# ============================================================================

class ScraperAPIClient:
    """Thread-safe ScraperAPI client with per-thread session and proper pool sizing."""

    def __init__(self, api_key: str, max_retries: int = 3, pool_size: int = 25):
        self.api_key = api_key
        self.max_retries = max_retries
        self.pool_size = pool_size
        self._local = threading.local()

    def _get_session(self) -> requests.Session:
        """Return a per-thread Session with properly sized connection pool."""
        if not hasattr(self._local, 'session'):
            session = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=self.pool_size,
                pool_maxsize=self.pool_size,
            )
            session.mount('https://', adapter)
            session.mount('http://', adapter)
            self._local.session = session
        return self._local.session

    def fetch(self, url: str, premium: bool = False, timeout: int = 60) -> str:
        """Fetch URL through ScraperAPI with retries."""
        params = {
            "api_key": self.api_key,
            "url": url,
        }
        if premium:
            params["premium"] = "true"

        session = self._get_session()

        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Fetching {url} (attempt {attempt + 1}/{self.max_retries})")
                r = session.get(SCRAPERAPI_URL, params=params, timeout=timeout)
                r.raise_for_status()
                return r.text
            except requests.RequestException as e:
                if attempt == self.max_retries - 1:
                    logger.error(f"Failed to fetch {url} after {self.max_retries} attempts: {e}")
                    raise
                wait = 2 ** attempt
                logger.warning(f"Request failed, retrying in {wait}s: {e}")
                time.sleep(wait)

        raise RuntimeError(f"Failed to fetch {url}")

# ============================================================================
# Parsers
# ============================================================================

def parse_category_tree(html: str, source_url: str) -> list[Category]:
    """Parse category tree from /catalogTree.asp?itemType=P"""
    soup = BeautifulSoup(html, 'html.parser')
    categories = []

    for link in soup.find_all('a', href=re.compile(r'catalogList\.asp\?catType=P&catString=')):
        href = link.get('href', '')

        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        cat_string = query.get('catString', [None])[0]
        if not cat_string:
            continue

        try:
            category_id = int(cat_string)
        except ValueError:
            continue

        name_elem = link.find('b')
        category_name = name_elem.get_text(strip=True) if name_elem else link.get_text(strip=True)

        part_count = None
        parent = link.parent
        if parent:
            text = parent.get_text()
            count_match = re.search(r'\((\d+)\)', text)
            if count_match:
                part_count = int(count_match.group(1))

        category_url = urljoin(BASE_URL, href)

        categories.append(Category(
            item_type="P",
            category_id=category_id,
            category_name=category_name,
            category_url=category_url,
            part_count=part_count,
            source_page_url=source_url
        ))

    logger.info(f"Parsed {len(categories)} categories from tree")
    return categories


def parse_pagination(html: str) -> int:
    """Parse total pages from text like '97 Items Found. Page 1 of 2'"""
    soup = BeautifulSoup(html, 'html.parser')
    text = soup.get_text()
    match = re.search(r'Page\s+\d+\s+of\s+(\d+)', text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 1


def parse_parts_page(html: str, category_id: int, category_name: str,
                     page_number: int, source_url: str) -> list[PartListing]:
    """Parse parts from a category listing page."""
    soup = BeautifulSoup(html, 'html.parser')
    parts = []

    part_links = soup.find_all('a', href=re.compile(r'/v2/catalog/catalogitem\.page\?P='))

    for link in part_links:
        href = link.get('href', '')
        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        part_no = query.get('P', [None])[0]
        if not part_no:
            continue

        part_name = link.get_text(strip=True)
        parent = link.parent
        if parent:
            desc_text = parent.get_text(strip=True)
            if desc_text and len(desc_text) > len(part_no):
                part_name = desc_text

        image_url = None
        item_color_id = None
        row = link.find_parent('tr')
        if row:
            img = row.find('img')
            if img:
                image_url = img.get('src')
                if image_url:
                    image_url = urljoin(BASE_URL, image_url)
                    img_match = re.search(r'/ItemImage/PT/(\d+)/', image_url)
                    if img_match:
                        try:
                            item_color_id = int(img_match.group(1))
                        except ValueError:
                            pass

        inventory_flag = '(Inv)' in link.parent.get_text() if link.parent else False
        item_id = None
        part_url = urljoin(BASE_URL, href)

        parts.append(PartListing(
            category_id=category_id,
            category_name=category_name,
            page_number=page_number,
            part_no=part_no,
            part_name=part_name,
            part_url=part_url,
            image_url=image_url,
            item_id=item_id,
            item_color_id=item_color_id,
            inventory_flag=inventory_flag,
            source_page_url=source_url
        ))

    logger.debug(f"Parsed {len(parts)} parts from page {page_number}")
    return parts


def parse_part_colors(html: str, part_no: str,
                      source_url: str) -> tuple[list[PartColor], list[Color]]:
    """Parse color availability from part detail page color tab."""
    soup = BeautifulSoup(html, 'html.parser')
    part_colors = []
    all_colors = []

    section_map = {
        'known colors': 'known_colors',
        'lots for sale': 'lots_for_sale',
        'price guide info': 'price_guide_info',
        'on wanted list': 'on_wanted_list'
    }

    # Pattern 1: Links with colorID in href
    for link in soup.find_all('a', href=re.compile(r'colorID=(\d+)')):
        href = link.get('href', '')
        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        color_id_str = query.get('colorID', [None])[0]
        if not color_id_str:
            continue

        try:
            color_id = int(color_id_str)
        except ValueError:
            continue

        color_name = link.get_text(strip=True)

        section = 'unknown'
        header = link.find_previous(['h2', 'h3', 'b', 'strong'])
        if header:
            header_text = header.get_text(strip=True).lower()
            for key, value in section_map.items():
                if key in header_text:
                    section = value
                    break

        count = None
        parent = link.parent
        if parent:
            text = parent.get_text()
            count_match = re.search(r'\((\d+)\)', text)
            if count_match:
                try:
                    count = int(count_match.group(1))
                except ValueError:
                    pass

        part_colors.append(PartColor(
            part_no=part_no,
            section=section,
            color_name=color_name,
            color_id=color_id,
            count=count,
            part_color_page_url=source_url
        ))

        if not any(c.color_id == color_id for c in all_colors):
            all_colors.append(Color(color_id=color_id, color_name=color_name))

    # Pattern 2: onclick with showInventoryWithColor(ID)
    for elem in soup.find_all(onclick=re.compile(r'showInventoryWithColor\s*\(\s*(\d+)\s*\)')):
        onclick = elem.get('onclick', '')
        match = re.search(r'showInventoryWithColor\s*\(\s*(\d+)\s*\)', onclick)
        if not match:
            continue

        try:
            color_id = int(match.group(1))
        except ValueError:
            continue

        color_name = elem.get_text(strip=True)
        section = 'lots_for_sale'

        count = None
        text = elem.get_text()
        count_match = re.search(r'\((\d+)\)', text)
        if count_match:
            try:
                count = int(count_match.group(1))
            except ValueError:
                pass

        if not any(pc.color_id == color_id and pc.section == section for pc in part_colors):
            part_colors.append(PartColor(
                part_no=part_no,
                section=section,
                color_name=color_name,
                color_id=color_id,
                count=count,
                part_color_page_url=source_url
            ))

        if not any(c.color_id == color_id for c in all_colors):
            all_colors.append(Color(color_id=color_id, color_name=color_name))

    logger.debug(f"Parsed {len(part_colors)} color entries for part {part_no}")
    return part_colors, all_colors

# ============================================================================
# Progress Tracking
# ============================================================================

PROGRESS_FILE = "progress.json"
COLOR_NAMES_FILE = "color_names.json"


def _category_csv_name(category: Category) -> str:
    """Return the expected CSV filename for a category."""
    safe_name = category.category_name.replace('/', '_').replace(' ', '_')
    return f"category_{category.category_id}_{safe_name}.csv"


def load_completed_categories(output_dir: Path) -> set[int]:
    """
    Determine which categories are already fully scraped by checking for
    existing per-category CSV files.
    """
    completed = set()
    for f in output_dir.glob("category_*.csv"):
        # Extract category_id from filename: category_<id>_<name>.csv
        match = re.match(r'category_(\d+)_', f.name)
        if match:
            completed.add(int(match.group(1)))
    return completed


def load_color_names(output_dir: Path) -> dict[int, str]:
    """Load accumulated color_id → color_name mapping from previous runs."""
    path = output_dir / COLOR_NAMES_FILE
    if path.exists():
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # JSON keys are strings, convert to int
            return {int(k): v for k, v in data.items()}
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to load {path}: {e}")
    return {}


def save_color_names(color_map: dict[int, str], output_dir: Path):
    """Save accumulated color_id → color_name mapping for resume."""
    path = output_dir / COLOR_NAMES_FILE
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({str(k): v for k, v in sorted(color_map.items())}, f, indent=2)
    logger.info(f"Saved {len(color_map)} color names to {path}")

# ============================================================================
# Phase 1: Fetch Category Pages (discover parts)
# ============================================================================

def fetch_category_pages(category: Category, client: ScraperAPIClient) -> list[PartListing]:
    """
    Fetch all pages for a single category and return the parts list.
    This is one task in the Phase 1 thread pool.
    """
    all_parts = []

    # Fetch page 1
    page_1_url = category.category_url
    html = client.fetch(page_1_url)
    total_pages = parse_pagination(html)
    parts = parse_parts_page(html, category.category_id, category.category_name, 1, page_1_url)
    all_parts.extend(parts)

    logger.info(
        f"Category {category.category_id} ({category.category_name}): "
        f"{total_pages} page(s), {len(parts)} parts on page 1"
    )

    # Fetch remaining pages sequentially (usually only 1-3 pages per category)
    for page_num in range(2, total_pages + 1):
        page_url = (
            f"{BASE_URL}/catalogList.asp?pg={page_num}"
            f"&catString={category.category_id}&catType=P&v=1"
        )
        html = client.fetch(page_url)
        parts = parse_parts_page(
            html, category.category_id, category.category_name, page_num, page_url
        )
        all_parts.extend(parts)

    logger.info(
        f"Category {category.category_id}: {len(all_parts)} total parts across {total_pages} page(s)"
    )
    return all_parts

# ============================================================================
# Phase 2: Fetch Part Colors (individual tasks, fully concurrent)
# ============================================================================

def fetch_single_part_colors(
    part_no: str, client: ScraperAPIClient
) -> tuple[str, list[PartColor], list[Color]]:
    """
    Fetch colors for a single part. This is one task in the Phase 2 thread pool.
    Returns (part_no, part_colors, colors) so results can be mapped back.
    """
    color_url = f"{BASE_URL}/v2/catalog/catalogitem.page?P={part_no}#T=C"
    html = client.fetch(color_url)
    part_colors, colors = parse_part_colors(html, part_no, color_url)
    return part_no, part_colors, colors

# ============================================================================
# Output Writers
# ============================================================================

def write_categories_csv(categories: list[Category], output_dir: Path):
    """Write categories.csv"""
    path = output_dir / "categories.csv"
    with open(path, 'w', newline='', encoding='utf-8') as f:
        if not categories:
            return
        writer = csv.DictWriter(f, fieldnames=asdict(categories[0]).keys())
        writer.writeheader()
        for cat in categories:
            writer.writerow(asdict(cat))
    logger.info(f"Wrote {len(categories)} categories to {path}")


def write_colors_csv(colors: dict[int, str], output_dir: Path):
    """Write colors.csv from color_id → color_name mapping."""
    path = output_dir / "colors.csv"
    sorted_items = sorted(colors.items())

    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['color_id', 'color_name'])
        writer.writeheader()
        for color_id, color_name in sorted_items:
            writer.writerow({'color_id': color_id, 'color_name': color_name})
    logger.info(f"Wrote {len(sorted_items)} unique colors to {path}")


def write_category_parts_csv(
    category: Category,
    parts: list[PartListing],
    part_color_map: dict[str, set[int]],
    output_dir: Path,
):
    """Write per-category CSV with parts and their available color IDs."""
    path = output_dir / _category_csv_name(category)

    rows = []
    for part in parts:
        color_ids = sorted(part_color_map.get(part.part_no, set()))
        color_ids_str = ','.join(map(str, color_ids)) if color_ids else ''

        rows.append({
            'part_no': part.part_no,
            'part_name': part.part_name,
            'part_url': part.part_url,
            'image_url': part.image_url or '',
            'available_color_ids': color_ids_str,
            'page_number': part.page_number,
        })

    with open(path, 'w', newline='', encoding='utf-8') as f:
        if not rows:
            return
        writer = csv.DictWriter(
            f,
            fieldnames=['part_no', 'part_name', 'part_url', 'image_url',
                         'available_color_ids', 'page_number'],
        )
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Wrote {len(rows)} parts to {path}")

# ============================================================================
# Main Orchestrator
# ============================================================================

def run_scraper(
    concurrency: int = CONCURRENCY,
    output_dir: Path = OUTPUT_DIR,
    rescrape: bool = False,
):
    """
    Main scraper orchestrator (two-phase architecture):
      Phase 1 — Fetch category pages concurrently (discover all parts)
      Phase 2 — Fetch part colors concurrently (each part = one task)
      Phase 3 — Write output CSVs

    Resume by default: categories with existing CSVs are skipped.
    Pass rescrape=True to ignore previous progress and re-download everything.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Starting BrickLink scraper: concurrency={concurrency}, "
        f"output_dir={output_dir}, rescrape={rescrape}"
    )

    client = ScraperAPIClient(API_KEY, pool_size=concurrency + 5)

    # ------------------------------------------------------------------
    # Load or fetch category tree
    # ------------------------------------------------------------------
    categories_csv = output_dir / "categories.csv"
    if not rescrape and categories_csv.exists():
        logger.info("Loading cached category tree from categories.csv")
        categories = _load_categories_from_csv(categories_csv)
        logger.info(f"Loaded {len(categories)} categories from cache")
    else:
        logger.info("Fetching category tree from BrickLink...")
        tree_url = f"{BASE_URL}/catalogTree.asp?itemType=P"
        html = client.fetch(tree_url)
        categories = parse_category_tree(html, tree_url)
        if not categories:
            logger.error("No categories found!")
            return
        write_categories_csv(categories, output_dir)

    logger.info(f"Total categories: {len(categories)}")

    # ------------------------------------------------------------------
    # Determine which categories to process (resume logic)
    # ------------------------------------------------------------------
    if rescrape:
        categories_to_process = categories
        logger.info("Rescrape mode: processing ALL categories")
    else:
        completed = load_completed_categories(output_dir)
        categories_to_process = [c for c in categories if c.category_id not in completed]
        logger.info(
            f"Resume mode: {len(completed)} categories already done, "
            f"{len(categories_to_process)} remaining"
        )

    if not categories_to_process:
        logger.info("All categories already scraped! Use --rescrape to force re-download.")
        # Still regenerate colors.csv from accumulated data
        color_names = load_color_names(output_dir)
        if color_names:
            write_colors_csv(color_names, output_dir)
        return

    # Sort by part_count descending (longest-job-first) so big categories
    # start early and don't create a long tail at the end.
    categories_to_process.sort(key=lambda c: c.part_count or 0, reverse=True)

    # Load accumulated color names from previous runs
    global_color_names: dict[int, str] = load_color_names(output_dir)

    # ------------------------------------------------------------------
    # Phase 1: Fetch category pages concurrently (discover parts)
    # ------------------------------------------------------------------
    logger.info(f"Phase 1: Fetching pages for {len(categories_to_process)} categories...")
    t0 = time.monotonic()

    # category_id → (Category, list[PartListing])
    category_parts: dict[int, tuple[Category, list[PartListing]]] = {}
    phase1_errors: list[tuple[Category, Exception]] = []

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(fetch_category_pages, cat, client): cat
            for cat in categories_to_process
        }

        done_count = 0
        for future in as_completed(futures):
            cat = futures[future]
            done_count += 1
            try:
                parts = future.result()
                category_parts[cat.category_id] = (cat, parts)
                logger.info(
                    f"[Phase 1: {done_count}/{len(categories_to_process)}] "
                    f"Category {cat.category_id} ({cat.category_name}): {len(parts)} parts"
                )
            except Exception as e:
                phase1_errors.append((cat, e))
                logger.error(
                    f"[Phase 1: {done_count}/{len(categories_to_process)}] "
                    f"FAILED category {cat.category_id} ({cat.category_name}): {e}"
                )

    elapsed1 = time.monotonic() - t0
    total_parts_found = sum(len(parts) for _, parts in category_parts.values())
    logger.info(
        f"Phase 1 complete in {elapsed1:.1f}s: "
        f"{len(category_parts)} categories, {total_parts_found} total parts, "
        f"{len(phase1_errors)} errors"
    )

    # ------------------------------------------------------------------
    # Phase 2: Fetch colors for ALL unique parts concurrently
    # ------------------------------------------------------------------
    # Collect all unique part numbers across all categories
    unique_parts: set[str] = set()
    for _, parts in category_parts.values():
        for p in parts:
            unique_parts.add(p.part_no)

    logger.info(
        f"Phase 2: Fetching colors for {len(unique_parts)} unique parts "
        f"with {concurrency} concurrent workers..."
    )
    t1 = time.monotonic()

    # part_no → list[PartColor]
    part_colors_map: dict[str, list[PartColor]] = {}
    # part_no → set[int] (color IDs)
    part_color_ids_map: dict[str, set[int]] = {}
    phase2_errors: list[tuple[str, Exception]] = []

    # Thread-safe counter for progress logging
    _progress_lock = threading.Lock()
    _progress = {"done": 0, "total": len(unique_parts)}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(fetch_single_part_colors, part_no, client): part_no
            for part_no in unique_parts
        }

        for future in as_completed(futures):
            part_no = futures[future]
            with _progress_lock:
                _progress["done"] += 1
                done = _progress["done"]
                total = _progress["total"]

            try:
                pno, part_colors, colors = future.result()
                part_colors_map[pno] = part_colors

                # Collect color IDs for this part
                color_ids = set()
                for pc in part_colors:
                    if pc.color_id is not None:
                        color_ids.add(pc.color_id)
                part_color_ids_map[pno] = color_ids

                # Accumulate global color names
                for c in colors:
                    if c.color_id not in global_color_names:
                        global_color_names[c.color_id] = c.color_name

                if done % 50 == 0 or done == total:
                    elapsed = time.monotonic() - t1
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else 0
                    logger.info(
                        f"[Phase 2: {done}/{total}] "
                        f"{rate:.1f} parts/sec, ETA {eta:.0f}s"
                    )

            except Exception as e:
                phase2_errors.append((part_no, e))
                if done % 50 == 0:
                    logger.error(
                        f"[Phase 2: {done}/{total}] "
                        f"FAILED part {part_no}: {e}"
                    )

    elapsed2 = time.monotonic() - t1
    logger.info(
        f"Phase 2 complete in {elapsed2:.1f}s: "
        f"{len(part_colors_map)} parts with colors, "
        f"{len(phase2_errors)} errors"
    )

    # ------------------------------------------------------------------
    # Phase 3: Write outputs
    # ------------------------------------------------------------------
    logger.info("Phase 3: Writing output files...")

    for cat_id, (cat, parts) in category_parts.items():
        write_category_parts_csv(cat, parts, part_color_ids_map, output_dir)

    # Save color names for future resume runs
    save_color_names(global_color_names, output_dir)

    # Write global colors.csv
    write_colors_csv(global_color_names, output_dir)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.monotonic() - t0
    logger.info("=" * 80)
    logger.info("Scraping complete!")
    logger.info(f"  Output directory:    {output_dir}")
    logger.info(f"  Categories processed: {len(category_parts)}")
    logger.info(f"  Total parts found:    {total_parts_found}")
    logger.info(f"  Unique parts colored: {len(part_colors_map)}")
    logger.info(f"  Unique colors:        {len(global_color_names)}")
    logger.info(f"  Phase 1 errors:       {len(phase1_errors)}")
    logger.info(f"  Phase 2 errors:       {len(phase2_errors)}")
    logger.info(f"  Total time:           {total_elapsed:.1f}s")
    logger.info("=" * 80)

    if phase1_errors:
        logger.warning("Failed categories:")
        for cat, err in phase1_errors:
            logger.warning(f"  {cat.category_id} ({cat.category_name}): {err}")

    if phase2_errors:
        logger.warning(f"Failed parts ({len(phase2_errors)} total):")
        for pno, err in phase2_errors[:20]:
            logger.warning(f"  {pno}: {err}")
        if len(phase2_errors) > 20:
            logger.warning(f"  ... and {len(phase2_errors) - 20} more")


def _load_categories_from_csv(path: Path) -> list[Category]:
    """Load categories from an existing categories.csv file."""
    categories = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            categories.append(Category(
                item_type=row['item_type'],
                category_id=int(row['category_id']),
                category_name=row['category_name'],
                category_url=row['category_url'],
                part_count=int(row['part_count']) if row.get('part_count') else None,
                source_page_url=row['source_page_url'],
            ))
    return categories

# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="BrickLink Parts Catalog Scraper")
    parser.add_argument(
        "--concurrency", type=int, default=CONCURRENCY,
        help=f"Number of concurrent workers (default: {CONCURRENCY})",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--rescrape", action="store_true", default=False,
        help="Force re-scrape: ignore cached data and re-download everything",
    )

    args = parser.parse_args()

    run_scraper(
        concurrency=args.concurrency,
        output_dir=args.output,
        rescrape=args.rescrape,
    )


if __name__ == "__main__":
    main()

