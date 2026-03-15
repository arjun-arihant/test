"""
GLM-OCR Evaluation Script — Manga109-s Benchmark
=================================================
Measures Character Error Rate (CER) and Exact Match Accuracy for the
GLM-OCR model on real manga text crops extracted from Manga109-s.

Supports both baseline (no adapter) and LoRA-finetuned evaluation.

Usage:
    # Baseline evaluation
    python evaluate.py --manga109-root /path/to/Manga109s

    # LoRA evaluation
    python evaluate.py --manga109-root /path/to/Manga109s --lora-path ./saves/lora/sft
"""

import os
import random
import json
import argparse

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import manga109api
import evaluate as hf_evaluate
from jiwer import cer as cer_per_sample
from transformers import AutoProcessor, AutoModelForImageTextToText


# ── CLI ──────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate GLM-OCR on Manga109-s text crops."
    )
    p.add_argument(
        "--manga109-root", type=str,
        default=os.environ.get("MANGA109_ROOT", ""),
        help="Path to Manga109-s dataset root (or set MANGA109_ROOT env var).",
    )
    p.add_argument(
        "--lora-path", type=str, default=None,
        help="Path to LoRA adapter checkpoint. Omit for baseline evaluation.",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path. Defaults to glm_ocr_{baseline|lora}_results.json",
    )
    p.add_argument(
        "--num-books", type=int, default=30,
        help="Number of books to sample (default: 30).",
    )
    p.add_argument(
        "--pages-per-book", type=int, default=3,
        help="Pages to sample per book (default: 3).",
    )
    p.add_argument(
        "--texts-per-page", type=int, default=3,
        help="Text crops to sample per page (default: 3).",
    )
    p.add_argument(
        "--jp-font", type=str, default=None,
        help="Path to a Japanese font file for matplotlib (optional).",
    )
    return p.parse_args()


# ── STEP 1: Extract crops from Manga109-s ───────────────────
def extract_crops(args):
    print("Extracting text crops from Manga109-s...")
    parser = manga109api.Parser(root_dir=args.manga109_root)

    samples = []
    random.seed(42)
    books_to_sample = random.sample(
        parser.books, min(args.num_books, len(parser.books))
    )

    for book in books_to_sample:
        ann = parser.get_annotation(book=book)
        pages = ann["page"]
        sampled_pages = random.sample(
            pages, min(args.pages_per_book, len(pages))
        )

        for page in sampled_pages:
            img_path = parser.img_path(book=book, index=page["@index"])
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"  Skipping {img_path}: {e}")
                continue

            text_objects = page.get("text", [])
            if not text_objects:
                continue

            for text_obj in random.sample(
                text_objects, min(args.texts_per_page, len(text_objects))
            ):
                x1, y1 = int(text_obj["@xmin"]), int(text_obj["@ymin"])
                x2, y2 = int(text_obj["@xmax"]), int(text_obj["@ymax"])
                gt_text = text_obj.get("#text", "").strip()

                if len(gt_text) < 2:
                    continue
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue

                crop = img.crop((x1, y1, x2, y2))
                samples.append({
                    "image":    crop,
                    "gt_text":  gt_text,
                    "book":     book,
                    "page_idx": page["@index"],
                    "bbox":     (x1, y1, x2, y2),
                })

    print(f"  → {len(samples)} crops from {len(books_to_sample)} books\n")
    return samples


# ── STEP 2: Load model ──────────────────────────────────────
def load_model(lora_path=None):
    MODEL_ID = "zai-org/GLM-OCR"
    print("Loading GLM-OCR...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda",
        trust_remote_code=True,
    )

    if lora_path and os.path.exists(lora_path):
        print(f"  → Loading LoRA adapter from: {lora_path}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)

    model.eval()
    print(f"  → Model loaded on: {next(model.parameters()).device}")
    print(f"  → VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB\n")
    return processor, model


# ── STEP 3: Inference ────────────────────────────────────────
def run_glm_ocr(image, processor, model):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": "Text Recognition:"},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    inputs.pop("token_type_ids", None)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=512)

    prompt_len = inputs["input_ids"].shape[1]
    return processor.decode(
        generated_ids[0][prompt_len:],
        skip_special_tokens=True,
    ).strip()


# ── STEP 4: Metrics ─────────────────────────────────────────
def compute_metrics(samples):
    cer_metric = hf_evaluate.load("cer")

    gt_clean   = ["".join(s["gt_text"].split())   for s in samples]
    pred_clean = ["".join(s["prediction"].split()) for s in samples]

    cer_score   = cer_metric.compute(predictions=pred_clean, references=gt_clean)
    exact_match = float(np.mean(np.array(pred_clean) == np.array(gt_clean)))

    for s, g, p in zip(samples, gt_clean, pred_clean):
        s["cer"] = float(cer_per_sample(g, p))

    return cer_score, exact_match


# ── STEP 5: Reporting ───────────────────────────────────────
def print_report(samples, cer_score, exact_match, is_lora):
    label = "LoRA FINE-TUNED" if is_lora else "BASE MODEL"
    print("=" * 55)
    print(f"  GLM-OCR {label} — Manga109-s Evaluation")
    print("=" * 55)
    print(f"  CER (Character Error Rate) : {cer_score * 100:.2f}%")
    print(f"  Exact Match Accuracy       : {exact_match * 100:.2f}%")
    print(f"  Samples evaluated          : {len(samples)}")
    print("=" * 55)

    # Error distribution
    n = len(samples)
    perfect      = sum(1 for s in samples if s["cer"] == 0.0)
    mostly_right = sum(1 for s in samples if 0.0 < s["cer"] <= 0.2)
    partial      = sum(1 for s in samples if 0.2 < s["cer"] <= 0.8)
    fully_wrong  = sum(1 for s in samples if s["cer"] > 0.8)

    print("\n  Error distribution:")
    print(f"    Perfect  (CER = 0)    : {perfect:4d}  ({perfect / n * 100:.1f}%)")
    print(f"    Good     (CER ≤ 0.2)  : {mostly_right:4d}  ({mostly_right / n * 100:.1f}%)")
    print(f"    Partial  (0.2–0.8)    : {partial:4d}  ({partial / n * 100:.1f}%)")
    print(f"    Bad      (CER > 0.8)  : {fully_wrong:4d}  ({fully_wrong / n * 100:.1f}%)")
    print()

    # Worst & best
    samples_sorted = sorted(samples, key=lambda x: x["cer"], reverse=True)
    for label_str, sl in [("WORST", samples_sorted[:10]),
                          ("BEST",  samples_sorted[-10:])]:
        print(f"── 10 {label_str} PREDICTIONS ──")
        for s in sl:
            print(f"  [{s['book']}]  CER: {s['cer']:.2f}")
            print(f"    GT:   {s['gt_text']}")
            print(f"    PRED: {s['prediction']}")
            print()


def save_results(samples, cer_score, exact_match, output_path):
    results = {
        "model": "zai-org/GLM-OCR",
        "num_samples": len(samples),
        "cer": float(cer_score),
        "exact_match": exact_match,
        "per_sample": [
            {
                "book":       s["book"],
                "page_idx":   s["page_idx"],
                "gt_text":    s["gt_text"],
                "prediction": s["prediction"],
                "cer":        s["cer"],
            }
            for s in samples
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")


# ── MAIN ─────────────────────────────────────────────────────
def main():
    args = parse_args()

    if not args.manga109_root:
        raise SystemExit(
            "ERROR: Manga109-s root not specified.\n"
            "  Use --manga109-root /path/to/Manga109s  or  set MANGA109_ROOT env var."
        )

    is_lora = args.lora_path is not None
    if args.output is None:
        args.output = "glm_ocr_lora_results.json" if is_lora else "glm_ocr_baseline_results.json"

    samples = extract_crops(args)
    processor, model = load_model(args.lora_path)

    print("Running inference...")
    for s in tqdm(samples, desc="GLM-OCR eval"):
        s["prediction"] = run_glm_ocr(s["image"], processor, model)
    print()

    cer_score, exact_match = compute_metrics(samples)
    print_report(samples, cer_score, exact_match, is_lora)
    save_results(samples, cer_score, exact_match, args.output)


if __name__ == "__main__":
    main()