#!/usr/bin/env python3
"""
scripts/dataset/build_vqa_dataset.py
──────────────────────────────────────
Pipeline:  processed images → CLIP dedup → severity heuristics → VQA JSONL → HF Hub

Stages:
  1. Load all images from data/raw/processed/ (Tier 1 + Tier 2)
  2. Compute CLIP embeddings → remove near-duplicates (cosine sim > 0.95)
  3. Assign severity scores via visual heuristics
  4. Convert to MiniCPM-V chat format (VQA JSONL)
  5. Split train/val (80/20)
  6. Upload to HF Hub as <username>/gharscan-defect-dataset

Run:
  python scripts/dataset/build_vqa_dataset.py \
    --input  data/raw/processed \
    --output data/vqa \
    --hub_id ritvik412/gharscan-defect-dataset \
    --hf_token $HF_TOKEN
"""

import os
import json
import uuid
import argparse
import random
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from loguru import logger
from datasets import Dataset, DatasetDict, Features, Value, Image as HFImage
from huggingface_hub import login


# ── Severity heuristics ────────────────────────────────────────────────────────
# Based on IS 456:2000 (Indian Standard for Plain and Reinforced Concrete)
# and BRE Good Repair Guide 11 (UK — widely referenced in Indian practice).
SEVERITY_RULES = {
    "hairline_crack":       1,   # Always cosmetic by definition
    "plaster_delamination": 2,   # Minor unless widespread
    "efflorescence":        2,   # Moisture indicator, rarely structural
    "water_seepage":        3,   # Source identification needed
    "settlement_crack":     3,   # Medium default; visual heuristics may upgrade
    "structural_crack":     4,   # Default serious; may be 3 or 5
    "spalling":             4,   # Concrete deterioration — serious by default
    "rebar_rust":           4,   # Always serious
    "no_defect":            1,
}

# ── Prompt templates for VQA ──────────────────────────────────────────────────
CLASSIFY_PROMPT = (
    "You are GharScan, an expert Indian building inspector. "
    "Analyze this image of a building defect and return ONLY valid JSON:\n"
    '{"defect_type": "<type>", "description": "<25 words>", '
    '"primary_cause": "<1 sentence>", "monsoon_risk": <true|false>, "confidence": <0.0-1.0>}'
)

SEVERITY_PROMPT_TEMPLATE = (
    "You are GharScan. The defect in this image is: {defect_type}. "
    "Assess the severity and return ONLY valid JSON:\n"
    '{{"severity": <1-5>, "is_structural": <bool>, '
    '"structural_reasoning": "<1 sentence>", '
    '"immediate_action": "<specific action>", '
    '"urgency_timeline": "<timeline>"}}'
)


def build_classify_target(label: str, cause_map: dict) -> dict:
    return {
        "defect_type":  label,
        "description":  f"Building defect: {label.replace('_', ' ')}.",
        "primary_cause": cause_map.get(label, "Typical causes for this defect type."),
        "monsoon_risk": label in {"water_seepage", "efflorescence", "settlement_crack"},
        "confidence":   0.85,
    }


def build_severity_target(label: str) -> dict:
    sev = SEVERITY_RULES.get(label, 2)
    return {
        "severity":             sev,
        "is_structural":        label in {"structural_crack", "rebar_rust", "spalling"},
        "structural_reasoning": "Based on defect type and visual pattern.",
        "immediate_action":     "Consult a professional for assessment.",
        "urgency_timeline":     "within_6_months" if sev <= 2 else
                                "within_1_month"  if sev == 3 else
                                "this_week"       if sev == 4 else "immediately",
    }


CAUSE_MAP = {
    "hairline_crack":       "Thermal expansion and contraction of plaster surface.",
    "settlement_crack":     "Differential foundation settlement or beam deflection.",
    "structural_crack":     "Structural overload, lateral pressure, or foundation failure.",
    "water_seepage":        "Waterproofing failure at terrace, roof, or external walls.",
    "efflorescence":        "Moisture migration through masonry dissolving and depositing salts.",
    "spalling":             "Carbonation or chloride ingress causing rebar corrosion and concrete pop-off.",
    "rebar_rust":           "Exposed steel reinforcement corroding due to cover deterioration.",
    "plaster_delamination": "Moisture behind plaster layer causing bond failure.",
    "no_defect":            "No defect present in this image.",
}


# ── CLIP deduplication ────────────────────────────────────────────────────────
def clip_deduplicate(image_paths: list[Path], threshold: float = 0.95) -> list[Path]:
    """Remove near-duplicate images using CLIP cosine similarity."""
    logger.info(f"Running CLIP deduplication on {len(image_paths)} images …")

    try:
        import open_clip
    except ImportError:
        logger.warning("open_clip not installed — skipping deduplication.")
        return image_paths

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model = model.to(device).eval()

    embeddings = []
    valid_paths = []

    BATCH = 64
    for i in tqdm(range(0, len(image_paths), BATCH), desc="CLIP embed"):
        batch_paths = image_paths[i:i+BATCH]
        imgs = []
        good_paths = []
        for p in batch_paths:
            try:
                img = preprocess(Image.open(p).convert("RGB"))
                imgs.append(img)
                good_paths.append(p)
            except Exception:
                continue

        if not imgs:
            continue

        batch_tensor = torch.stack(imgs).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        embeddings.extend(feats.cpu().numpy())
        valid_paths.extend(good_paths)

    if not embeddings:
        return valid_paths

    E = np.array(embeddings)   # (N, 512)
    keep = [True] * len(valid_paths)

    logger.info("Computing pairwise similarities …")
    # Compare in blocks to avoid OOM on large datasets
    BLOCK = 512
    for i in tqdm(range(0, len(E), BLOCK), desc="Dedup"):
        if not keep[i]:
            continue
        block = E[i:i+BLOCK]
        sims  = E @ block.T   # (N, block)
        for j_local in range(len(block)):
            j_global = i + j_local
            if not keep[j_global]:
                continue
            dupes = np.where(sims[:, j_local] > threshold)[0]
            for d in dupes:
                if d != j_global and keep[d]:
                    keep[d] = False

    kept = [p for p, k in zip(valid_paths, keep) if k]
    removed = len(valid_paths) - len(kept)
    logger.info(f"Dedup removed {removed} near-duplicates → {len(kept)} remain")
    return kept


# ── VQA record builder ────────────────────────────────────────────────────────
def make_vqa_records(image_paths: list[Path], label_from_parent: bool = True) -> list[dict]:
    """Convert each image to two VQA records (classify + severity)."""
    records = []
    for img_path in image_paths:
        label = img_path.parent.name if label_from_parent else "hairline_crack"

        classify_out = build_classify_target(label, CAUSE_MAP)
        severity_out = build_severity_target(label)

        record_id = str(uuid.uuid4())[:8]

        # Record 1: Classification
        records.append({
            "id":    f"{record_id}_cls",
            "image": str(img_path),
            "label": label,
            "task":  "classify",
            "conversations": [
                {"role": "user",      "content": f"<image>\n{CLASSIFY_PROMPT}"},
                {"role": "assistant", "content": json.dumps(classify_out, ensure_ascii=False)},
            ],
        })

        # Record 2: Severity
        records.append({
            "id":    f"{record_id}_sev",
            "image": str(img_path),
            "label": label,
            "task":  "severity",
            "conversations": [
                {"role": "user",      "content": f"<image>\n{SEVERITY_PROMPT_TEMPLATE.format(defect_type=label)}"},
                {"role": "assistant", "content": json.dumps(severity_out, ensure_ascii=False)},
            ],
        })

    return records


# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     default="data/raw/processed")
    parser.add_argument("--output",    default="data/vqa")
    parser.add_argument("--hub_id",    default="ritvik412/gharscan-defect-dataset")
    parser.add_argument("--hf_token",  default=os.getenv("HF_TOKEN", ""))
    parser.add_argument("--no_dedup",  action="store_true")
    parser.add_argument("--seed",      default=42, type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Collect all images ──────────────────────────────────────────────────
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_paths = [p for p in input_dir.rglob("*") if p.suffix.lower() in exts]
    logger.info(f"Found {len(all_paths)} images in {input_dir}")

    if not all_paths:
        logger.error("No images found. Run download_tier1.py first.")
        return

    # ── CLIP dedup ──────────────────────────────────────────────────────────
    if not args.no_dedup:
        all_paths = clip_deduplicate(all_paths)

    # ── Build VQA records ───────────────────────────────────────────────────
    logger.info("Building VQA records …")
    records = make_vqa_records(all_paths)
    random.shuffle(records)

    split_idx = int(0.85 * len(records))
    train_records = records[:split_idx]
    val_records   = records[split_idx:]
    logger.info(f"Split: {len(train_records)} train / {len(val_records)} val")

    # Save JSONL
    for split, data in [("train", train_records), ("validation", val_records)]:
        out_path = output_dir / f"{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in data:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logger.info(f"Saved {split} → {out_path} ({len(data)} records)")

    # ── Upload to HF Hub ────────────────────────────────────────────────────
    if args.hf_token and args.hub_id:
        logger.info(f"Uploading to HF Hub: {args.hub_id}")
        login(token=args.hf_token)

        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.hub_id, repo_type="dataset", exist_ok=True, private=False)

        for split in ["train", "validation"]:
            api.upload_file(
                path_or_fileobj=str(output_dir / f"{split}.jsonl"),
                path_in_repo=f"data/{split}.jsonl",
                repo_id=args.hub_id,
                repo_type="dataset",
                commit_message=f"Add {split} split",
            )

        logger.success(f"Dataset published: https://huggingface.co/datasets/{args.hub_id}")
    else:
        logger.warning("HF_TOKEN not set — dataset saved locally only.")

    logger.success(f"Total records: {len(records)} | Train: {len(train_records)} | Val: {len(val_records)}")


if __name__ == "__main__":
    main()
