#!/usr/bin/env python3
"""
scripts/dataset/download_tier1.py
──────────────────────────────────
Downloads and pre-processes all 5 Tier-1 public datasets for GharScan.
Target: ~13,000–15,000 labeled images in GharScan taxonomy.

Run:
  python scripts/dataset/download_tier1.py --output data/raw --datasets all

Datasets:
  1. CODEBRIM     → ~1,590 images (bridges, CVPR 2019)
  2. CrackSeg9k   → ~9,255 images (aggregate cracks)
  3. SDNET2018    → ~56,000 → sub-sampled to 2,000 wall images
  4. MCrack1300   → ~1,300 masonry phone images
  5. dacl1k       → ~1,474 multi-label images (CVPR 2023)
"""

import os
import shutil
import zipfile
import tarfile
import random
import argparse
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm
from loguru import logger


# ── Label mapping: source taxonomy → GharScan 8-class ─────────────────────────
CODEBRIM_LABEL_MAP = {
    "Crack":                   "structural_crack",
    "Spallation":              "spalling",
    "Efflorescence":           "efflorescence",
    "ExposedBars":             "rebar_rust",
    "CorrosionStain":          "rebar_rust",
    "Background":              "no_defect",
}

DACL1K_LABEL_MAP = {
    "crack":                   "structural_crack",
    "efflorescence":           "efflorescence",
    "spalling":                "spalling",
    "exposed-reinforcement":   "rebar_rust",
    "rust":                    "rebar_rust",
    "damage":                  "structural_crack",
    "no-damage":               "no_defect",
}


def download_file(url: str, dest: Path, desc: str = "") -> Path:
    """Stream-download with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    logger.info(f"Downloaded → {dest}")
    return dest


def extract_archive(archive: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif archive.name.endswith(".tar.gz") or archive.name.endswith(".tgz"):
        with tarfile.open(archive) as tf:
            tf.extractall(dest)
    logger.info(f"Extracted → {dest}")


def copy_images(src_dir: Path, dest_dir: Path, label: str, limit: Optional[int] = None):
    """Copy images from src_dir to dest_dir/label/ with optional sub-sampling."""
    dest_label = dest_dir / label
    dest_label.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in src_dir.rglob("*") if p.suffix.lower() in exts]

    if limit and len(images) > limit:
        images = random.sample(images, limit)

    for img in tqdm(images, desc=f"{label} ({len(images)} imgs)"):
        shutil.copy2(img, dest_label / img.name)

    logger.info(f"Copied {len(images)} → {dest_label}")
    return len(images)


# ── Dataset 1: CODEBRIM ────────────────────────────────────────────────────────
def download_codebrim(output_dir: Path) -> dict:
    """
    CODEBRIM (COncrete DEfect BRidge IMage)
    Source: Zenodo DOI 10.5281/zenodo.2620293
    Note: Requires manual download from Zenodo (registration-free).
    This function provides instructions + processes if already downloaded.
    """
    raw_dir    = output_dir / "codebrim_raw"
    target_dir = output_dir / "processed" / "codebrim"

    logger.info("═══ CODEBRIM ═══")
    logger.info("Manual download required from:")
    logger.info("  https://zenodo.org/records/2620293")
    logger.info(f"  Place the extracted archive in: {raw_dir}")
    logger.info("  Then re-run this script — processing will proceed automatically.")

    if not raw_dir.exists():
        logger.warning("CODEBRIM raw dir not found. Skipping.")
        return {}

    # Expected structure: CODEBRIM/CODEBRIM_dataset_v1.0/<class>/*.jpg
    counts = {}
    for src_class, gharscan_label in CODEBRIM_LABEL_MAP.items():
        class_dir = raw_dir / "CODEBRIM_dataset_v1.0" / src_class
        if class_dir.exists():
            n = copy_images(class_dir, target_dir, gharscan_label)
            counts[gharscan_label] = counts.get(gharscan_label, 0) + n

    logger.success(f"CODEBRIM processed: {counts}")
    return counts


# ── Dataset 2: CrackSeg9k ─────────────────────────────────────────────────────
def download_crackseg9k(output_dir: Path) -> dict:
    """
    CrackSeg9k — 9,255 crack images from 10 aggregated public sources.
    Source: https://github.com/Dhananjay42/crackseg9k
    """
    raw_dir    = output_dir / "crackseg9k_raw"
    target_dir = output_dir / "processed" / "crackseg9k"

    logger.info("═══ CrackSeg9k ═══")

    # Try direct Kaggle download (requires KAGGLE_USERNAME + KAGGLE_KEY env vars)
    try:
        import kaggle
        raw_dir.mkdir(parents=True, exist_ok=True)
        kaggle.api.dataset_download_files(
            "dhananjay42/crackseg9k",
            path=str(raw_dir),
            unzip=True,
        )
    except Exception as e:
        logger.warning(f"Kaggle download failed: {e}")
        logger.info(f"Manual download: https://kaggle.com/datasets/dhananjay42/crackseg9k")
        logger.info(f"Place in: {raw_dir}")
        if not raw_dir.exists():
            return {}

    # CrackSeg9k structure: images/ + masks/ — we only need images
    img_dir = raw_dir / "images"
    if img_dir.exists():
        n = copy_images(img_dir, target_dir, "hairline_crack", limit=4000)
        logger.success(f"CrackSeg9k: {n} crack images processed")
        return {"hairline_crack": n, "settlement_crack": 0}
    return {}


# ── Dataset 3: SDNET2018 ──────────────────────────────────────────────────────
def download_sdnet2018(output_dir: Path, wall_limit: int = 2000) -> dict:
    """
    SDNET2018 — 56,000 images.
    We filter to WALL subset only (~8,000 images) then sub-sample to wall_limit.
    Source: IEEE DataPort (requires free registration for download link)
    """
    raw_dir    = output_dir / "sdnet2018_raw"
    target_dir = output_dir / "processed" / "sdnet2018"

    logger.info("═══ SDNET2018 ═══")
    logger.info("Download from: https://ieee-dataport.org/open-access/sdnet2018")
    logger.info(f"Place in: {raw_dir}")

    if not raw_dir.exists():
        logger.warning("SDNET2018 raw dir not found. Skipping.")
        return {}

    # SDNET2018 has folders: D (deck), P (pavement), W (wall)
    # We ONLY want the W folder
    wall_crack_dir    = raw_dir / "W" / "CW"    # Cracked walls
    wall_nocrack_dir  = raw_dir / "W" / "UCW"   # Uncracked walls

    counts = {}
    if wall_crack_dir.exists():
        n = copy_images(wall_crack_dir, target_dir, "structural_crack",
                        limit=wall_limit // 2)
        counts["structural_crack"] = n

    if wall_nocrack_dir.exists():
        n = copy_images(wall_nocrack_dir, target_dir, "no_defect",
                        limit=wall_limit // 4)
        counts["no_defect"] = n

    logger.success(f"SDNET2018 walls processed: {counts}")
    return counts


# ── Dataset 4: MCrack1300 ─────────────────────────────────────────────────────
def download_mcrack1300(output_dir: Path) -> dict:
    """
    MCrack1300 — 1,300 masonry crack images from mobile phones.
    Source: https://github.com/Bencee16/Masonry_crack (arXiv:2401.15266)
    Mobile-phone imagery mirrors real user upload quality.
    """
    raw_dir    = output_dir / "mcrack1300_raw"
    target_dir = output_dir / "processed" / "mcrack1300"

    logger.info("═══ MCrack1300 ═══")

    try:
        # Try GitHub archive download
        url = "https://github.com/Bencee16/Masonry_crack/archive/refs/heads/main.zip"
        archive = raw_dir / "mcrack.zip"
        download_file(url, archive, "MCrack1300")
        extract_archive(archive, raw_dir)
    except Exception as e:
        logger.warning(f"Auto-download failed: {e}")
        logger.info(f"Manual: https://github.com/Bencee16/Masonry_crack")
        if not raw_dir.exists():
            return {}

    # Process masonry cracks → settlement_crack label (closest GharScan match)
    for possible_dir in raw_dir.rglob("images"):
        if possible_dir.is_dir():
            n = copy_images(possible_dir, target_dir, "settlement_crack")
            return {"settlement_crack": n}
    return {}


# ── Dataset 5: dacl1k ────────────────────────────────────────────────────────
def download_dacl1k(output_dir: Path) -> dict:
    """
    dacl1k — 1,474 multi-label images (CVPR 2023 workshop).
    Source: https://github.com/phiyodr/building-inspection-toolkit
    Multi-class labels including efflorescence, spalling, rebar — great coverage.
    """
    raw_dir    = output_dir / "dacl1k_raw"
    target_dir = output_dir / "processed" / "dacl1k"

    logger.info("═══ dacl1k ═══")

    try:
        url = "https://github.com/phiyodr/building-inspection-toolkit/archive/refs/heads/main.zip"
        archive = raw_dir / "dacl1k.zip"
        download_file(url, archive, "dacl1k")
        extract_archive(archive, raw_dir)
    except Exception as e:
        logger.warning(f"dacl1k download: {e}")
        if not raw_dir.exists():
            return {}

    # dacl1k has a labels CSV + images/
    import pandas as pd
    csv_files = list(raw_dir.rglob("*.csv"))
    if not csv_files:
        logger.warning("dacl1k CSV not found")
        return {}

    df = pd.read_csv(csv_files[0])
    counts = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="dacl1k"):
        # Map first non-zero label to GharScan taxonomy
        gharscan_label = "no_defect"
        for src_label, gs_label in DACL1K_LABEL_MAP.items():
            if row.get(src_label, 0) == 1:
                gharscan_label = gs_label
                break

        img_src = raw_dir / str(row.get("image_path", row.get("filename", "")))
        if img_src.exists():
            dest = target_dir / gharscan_label
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_src, dest / img_src.name)
            counts[gharscan_label] = counts.get(gharscan_label, 0) + 1

    logger.success(f"dacl1k processed: {counts}")
    return counts


# ── Summary report ─────────────────────────────────────────────────────────────
def print_summary(all_counts: dict, output_dir: Path):
    logger.info("\n" + "═"*50)
    logger.info("TIER-1 DATASET COLLECTION SUMMARY")
    logger.info("═"*50)

    total = 0
    for ds_name, counts in all_counts.items():
        subtotal = sum(counts.values())
        total   += subtotal
        logger.info(f"\n{ds_name}: {subtotal} images")
        for label, n in sorted(counts.items()):
            logger.info(f"  {label:<28} {n:>5}")

    logger.info(f"\n{'─'*40}")
    logger.info(f"TOTAL Tier-1 images: {total}")
    logger.info(f"Output dir: {output_dir}/processed/")
    logger.info("═"*50)


# ── CLI ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Download GharScan Tier-1 datasets")
    parser.add_argument("--output",   default="data/raw",  help="Output base directory")
    parser.add_argument("--datasets", default="all",       help="Comma-separated list or 'all'")
    parser.add_argument("--seed",     default=42, type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    output = Path(args.output)

    available = {
        "codebrim":    download_codebrim,
        "crackseg9k":  download_crackseg9k,
        "sdnet2018":   download_sdnet2018,
        "mcrack1300":  download_mcrack1300,
        "dacl1k":      download_dacl1k,
    }

    to_run = list(available.keys()) if args.datasets == "all" \
             else [d.strip() for d in args.datasets.split(",")]

    all_counts = {}
    for ds in to_run:
        if ds in available:
            all_counts[ds] = available[ds](output)
        else:
            logger.warning(f"Unknown dataset: {ds}")

    print_summary(all_counts, output)


if __name__ == "__main__":
    main()
