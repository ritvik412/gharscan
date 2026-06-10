#!/usr/bin/env python3
"""
scripts/dataset/scrape_tier2.py
────────────────────────────────
Scrapes India-specific building defect images for domain adaptation.
Target: ~2,000–3,000 images with Indian residential visual characteristics.

Sources:
  - Google Images (via requests + BeautifulSoup)
  - Reddit (r/india, r/delhi via pushshift/PRAW)
  - Bing Image Search API (free tier, 1,000 calls/month)

Run:
  python scripts/dataset/scrape_tier2.py \
    --output data/raw/tier2 \
    --bing_key $BING_API_KEY \
    --limit 300
"""

import os
import time
import hashlib
import argparse
import requests
from pathlib import Path
from urllib.parse import quote_plus

from tqdm import tqdm
from loguru import logger
from PIL import Image
from io import BytesIO


# ── Search queries — India-specific ───────────────────────────────────────────
SEARCH_QUERIES = [
    # Wall cracks — Indian context
    "indian wall crack repair DDA flat Delhi",
    "wall crack plaster Indian house monsoon",
    "Indian building wall damage crack settlement",
    "Delhi flat wall crack before after repair",
    "wall seepage Indian home damp patch",
    "Indian house wall efflorescence salt deposit",
    # Structural
    "RCC slab crack Indian building",
    "concrete spalling Indian building reinforcement",
    "rebar rust stain Indian construction wall",
    "Indian apartment wall horizontal crack",
    # Plaster / surface
    "plaster peeling Indian home brick wall",
    "lime plaster crack old Indian house",
    "cement plaster bubbling India",
    # Specific building types common in India
    "DDA flat wall damage Delhi NCR",
    "old building wall crack Mumbai",
    "MHADA flat seepage wall",
    "Bangalore apartment wall crack",
    # Monsoon damage
    "monsoon wall damage India seepage",
    "roof seepage ceiling stain India",
    "terrace waterproofing failure India damp",
]

MIN_WIDTH  = 300
MIN_HEIGHT = 300
MAX_FILE_MB = 5


def is_valid_image(img_bytes: bytes) -> bool:
    """Check if bytes represent a valid, large-enough image."""
    try:
        if len(img_bytes) > MAX_FILE_MB * 1024 * 1024:
            return False
        img = Image.open(BytesIO(img_bytes))
        w, h = img.size
        return w >= MIN_WIDTH and h >= MIN_HEIGHT and img.mode in {"RGB", "L", "RGBA"}
    except Exception:
        return False


def get_image_hash(img_bytes: bytes) -> str:
    return hashlib.md5(img_bytes).hexdigest()


# ── Bing Image Search ─────────────────────────────────────────────────────────
def scrape_bing(query: str, api_key: str, limit: int = 50) -> list[str]:
    """
    Bing Image Search API (v7).
    Free tier: 1,000 calls/month at api.bing.microsoft.com
    Get key: https://portal.azure.com → Cognitive Services → Bing Search v7
    """
    urls = []
    endpoint = "https://api.bing.microsoft.com/v7.0/images/search"
    headers  = {"Ocp-Apim-Subscription-Key": api_key}
    params   = {
        "q":       query,
        "count":   min(limit, 50),
        "mkt":     "en-IN",
        "safeSearch": "Moderate",
        "imageType": "Photo",
    }

    try:
        resp = requests.get(endpoint, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        urls = [img["contentUrl"] for img in data.get("value", [])]
    except Exception as e:
        logger.warning(f"Bing API error for '{query}': {e}")

    return urls


def scrape_google_images(query: str, limit: int = 30) -> list[str]:
    """
    Lightweight Google Image scrape (no API key needed).
    Uses the JSON data embedded in the results page.
    Note: May break if Google changes their page structure.
    """
    import re, json as json_mod

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-IN,en;q=0.9",
    }

    search_url = (
        "https://www.google.com/search?q={}&tbm=isch&hl=en&gl=in"
        "&tbs=itp:photo,isz:m"
    ).format(quote_plus(query))

    try:
        resp = requests.get(search_url, headers=headers, timeout=15)
        # Extract image URLs from AF_initDataCallback JSON payloads
        pattern = r'"(https?://[^"]+\.(?:jpg|jpeg|png|webp))"'
        urls    = re.findall(pattern, resp.text, re.IGNORECASE)
        # Filter out tiny thumbnails (base64 or <200 chars)
        urls = [u for u in urls if len(u) > 60 and "encrypted-tbn" not in u]
        return urls[:limit]
    except Exception as e:
        logger.warning(f"Google scrape error: {e}")
        return []


# ── Download images ────────────────────────────────────────────────────────────
def download_images(
    urls: list[str],
    dest_dir: Path,
    label: str,
    seen_hashes: set,
    max_per_query: int = 50,
) -> int:
    """Download images from URL list into dest_dir/label/."""
    out_dir = dest_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for url in urls[:max_per_query]:
        try:
            resp = requests.get(url, timeout=10, stream=True)
            if resp.status_code != 200:
                continue

            img_bytes = resp.content
            if not is_valid_image(img_bytes):
                continue

            h = get_image_hash(img_bytes)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            ext      = ".jpg"
            filename = f"tier2_{label}_{h[:10]}{ext}"
            with open(out_dir / filename, "wb") as f:
                f.write(img_bytes)

            downloaded += 1
            time.sleep(0.1)    # Polite delay

        except Exception:
            continue

    return downloaded


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",   default="data/raw/tier2")
    parser.add_argument("--bing_key", default=os.getenv("BING_API_KEY", ""))
    parser.add_argument("--limit",    default=300,  type=int,
                        help="Max images per query")
    parser.add_argument("--google",   action="store_true",
                        help="Also scrape Google Images (no API key needed)")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Label assignment by query keyword
    QUERY_LABEL_MAP = {
        "crack":        "settlement_crack",
        "seepage":      "water_seepage",
        "damp":         "water_seepage",
        "efflorescence":"efflorescence",
        "salt":         "efflorescence",
        "spalling":     "spalling",
        "rebar":        "rebar_rust",
        "rust":         "rebar_rust",
        "plaster":      "plaster_delamination",
        "peeling":      "plaster_delamination",
    }

    seen_hashes: set = set()
    total_downloaded = 0
    counts: dict[str, int] = {}

    for query in tqdm(SEARCH_QUERIES, desc="Queries"):
        # Assign label based on keywords in query
        label = "structural_crack"   # default
        for keyword, lbl in QUERY_LABEL_MAP.items():
            if keyword in query.lower():
                label = lbl
                break

        urls = []

        # Bing (preferred — higher quality, respectful API)
        if args.bing_key:
            urls += scrape_bing(query, args.bing_key, limit=args.limit)

        # Google fallback
        if args.google or not args.bing_key:
            time.sleep(1.5)    # Rate-limit Google
            urls += scrape_google_images(query, limit=30)

        if not urls:
            logger.warning(f"No URLs for query: '{query}'")
            continue

        n = download_images(urls, output, label, seen_hashes, max_per_query=args.limit)
        counts[label] = counts.get(label, 0) + n
        total_downloaded += n
        logger.info(f"Query '{query[:40]}' → {n} images ({label})")
        time.sleep(0.5)

    logger.success(f"\nTier-2 collection complete: {total_downloaded} total images")
    for label, n in sorted(counts.items()):
        logger.info(f"  {label:<28} {n:>5}")


if __name__ == "__main__":
    main()
