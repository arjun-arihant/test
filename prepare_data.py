"""
GLM-OCR Manga Dataset Preparation Pipeline
===========================================
Combines two data sources into a unified ShareGPT-format training corpus:

1. Manga109-s — Real manga pages with XML bounding-box annotations.
   Text regions are cropped out as individual training samples.

2. jzhang533/manga-synthetic — ~58k synthetic manga-style text images
   from HuggingFace Datasets.

Outputs are saved as LLaMA-Factory-compatible JSON splits (train/val)
inside the LLaMA-Factory data directory.

Usage:
    python prepare_data.py --manga109-root /path/to/Manga109s
    python prepare_data.py --manga109-root /path/to/Manga109s --output-dir ./LLaMA-Factory/data
"""

import os
import json
import random
import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
import manga109api


# ── CLI ──────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare manga OCR dataset in ShareGPT format for LLaMA-Factory."
    )
    p.add_argument(
        "--manga109-root", type=str,
        default=os.environ.get("MANGA109_ROOT", ""),
        help="Path to Manga109-s dataset root (or set MANGA109_ROOT env var).",
    )
    p.add_argument(
        "--output-dir", type=str, default="./LLaMA-Factory/data",
        help="Output directory for JSON and image files (default: ./LLaMA-Factory/data).",
    )
    p.add_argument(
        "--dataset-name", type=str, default="glm_ocr_manga",
        help="Base name for the output dataset files (default: glm_ocr_manga).",
    )
    p.add_argument(
        "--split-ratio", type=float, default=0.9,
        help="Train/val split ratio (default: 0.9 = 90%% train).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return p.parse_args()


def ensure_dirs(output_dir, image_subdir):
    img_dir = Path(output_dir) / image_subdir
    img_dir.mkdir(parents=True, exist_ok=True)
    return img_dir


def format_sharegpt(image_filename, gt_text, image_subdir):
    return {
        "messages": [
            {"role": "user",      "content": "<image>Text Recognition:"},
            {"role": "assistant", "content": gt_text},
        ],
        "images": [f"{image_subdir}/{image_filename}"],
    }


def process_manga_synthetic(img_dir, image_subdir):
    """Download and process the jzhang533/manga-synthetic HuggingFace dataset."""
    print("Downloading/Loading manga-synthetic dataset...")
    ds = load_dataset("jzhang533/manga-synthetic", split="train")

    samples = []
    print("Processing manga-synthetic...")
    for idx, item in enumerate(tqdm(ds)):
        try:
            image = item["images"][0]
            text = item["completion"][0]["content"].strip()

            if len(text) < 1:
                continue

            img_filename = f"synth_{idx:06d}.png"
            img_path = img_dir / img_filename

            if not img_path.exists():
                image.convert("RGB").save(img_path)

            samples.append(format_sharegpt(img_filename, text, image_subdir))
        except Exception as e:
            print(f"Error on synthetic idx {idx}: {e}")
            continue

    print(f"Extracted {len(samples)} synthetic samples.")
    return samples


def process_manga109s(img_dir, image_subdir, manga109_root):
    """Extract text crops from Manga109-s using bounding-box annotations."""
    print("Extracting text crops from Manga109-s...")
    try:
        parser = manga109api.Parser(root_dir=manga109_root)
    except Exception as e:
        print(f"Warning: Could not load Manga109-s ({e}). Skipping...")
        return []

    samples = []

    for book in tqdm(parser.books, desc="Manga109-s Books"):
        ann = parser.get_annotation(book=book)
        pages = ann["page"]

        for page in pages:
            img_path = parser.img_path(book=book, index=page["@index"])
            try:
                img = None  # lazy load

                text_objects = page.get("text", [])
                if not text_objects:
                    continue

                for text_obj in text_objects:
                    x1, y1 = int(text_obj["@xmin"]), int(text_obj["@ymin"])
                    x2, y2 = int(text_obj["@xmax"]), int(text_obj["@ymax"])
                    gt_text = text_obj.get("#text", "").strip()

                    if len(gt_text) < 2:
                        continue
                    if (x2 - x1) < 20 or (y2 - y1) < 20:
                        continue

                    if img is None:
                        img = Image.open(img_path).convert("RGB")

                    crop = img.crop((x1, y1, x2, y2))
                    img_filename = f"m109s_{book}_p{page['@index']}_{x1}_{y1}.png"
                    save_path = img_dir / img_filename

                    if not save_path.exists():
                        crop.save(save_path)

                    samples.append(format_sharegpt(img_filename, gt_text, image_subdir))
            except Exception:
                continue

    print(f"Extracted {len(samples)} Manga109-s samples.")
    return samples


def main():
    args = parse_args()
    random.seed(args.seed)

    if not args.manga109_root:
        raise SystemExit(
            "ERROR: Manga109-s root not specified.\n"
            "  Use --manga109-root /path/to/Manga109s  or  set MANGA109_ROOT env var."
        )

    img_dir = ensure_dirs(args.output_dir, args.dataset_name)

    synthetic_samples = process_manga_synthetic(img_dir, args.dataset_name)
    manga109s_samples = process_manga109s(img_dir, args.dataset_name, args.manga109_root)

    all_samples = synthetic_samples + manga109s_samples
    print(f"\nTotal combined samples: {len(all_samples)}")

    if len(all_samples) == 0:
        print("No samples collected. Exiting.")
        return

    random.shuffle(all_samples)

    split_idx = int(len(all_samples) * args.split_ratio)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    print(f"Splitting into {len(train_samples)} Train, {len(val_samples)} Validation.")

    train_json = Path(args.output_dir) / f"{args.dataset_name}_train.json"
    val_json = Path(args.output_dir) / f"{args.dataset_name}_val.json"

    with open(train_json, "w", encoding="utf-8") as f:
        json.dump(train_samples, f, ensure_ascii=False, indent=2)

    with open(val_json, "w", encoding="utf-8") as f:
        json.dump(val_samples, f, ensure_ascii=False, indent=2)

    print(f"\nDataset saved to {args.output_dir}")
    print(
        f"Remember to add dataset entries for both "
        f"{args.dataset_name}_train and {args.dataset_name}_val "
        f"in LLaMA-Factory/data/dataset_info.json"
    )


if __name__ == "__main__":
    main()
