# GLM-OCR Manga Fine-tuning Pipeline

> LoRA fine-tuning of [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) (0.9B) for high-accuracy Japanese manga text recognition.

[![Base Model](https://img.shields.io/badge/Base_Model-GLM--OCR_(0.9B)-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/zai-org/GLM-OCR)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![LLaMA-Factory](https://img.shields.io/badge/Framework-LLaMA--Factory-00D4AA)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <a href="#-key-results">Results</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="docs/methodology.md">Methodology</a> •
  <a href="docs/fine_tuning_guide.md">Training Guide</a> •
  <a href="MODEL_CARD.md">Model Card</a>
</p>

---

## 🎯 Project Overview

This repository contains a complete, reproducible pipeline for **fine-tuning the [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) vision-language model** to specialize in recognizing text from Japanese manga speech bubbles.

The base GLM-OCR model, while powerful on general OCR tasks, struggles with manga-specific challenges: **vertical text**, **stylized fonts**, **furigana** (phonetic guides), and **hallucination** on short inputs. This project addresses all of these through targeted LoRA fine-tuning on ~143k real + synthetic manga text crops.

### What's Included

| Component | Description |
|-----------|-------------|
| [`prepare_data.py`](prepare_data.py) | Dataset pipeline — combines Manga109-s crops + HuggingFace synthetic data into ShareGPT format |
| [`glm_ocr_lora_sft.yaml`](glm_ocr_lora_sft.yaml) | Training config tuned for 12GB VRAM (BF16, gradient checkpointing, batch 4×4) |
| [`evaluate.py`](evaluate.py) | Benchmarking script with CER & Exact Match metrics, supports baseline vs. LoRA comparison |
| [`web_ui.py`](web_ui.py) | Gradio web interface for interactive inference with the fine-tuned model |
| [`docs/methodology.md`](docs/methodology.md) | Detailed technical methodology and experimental results |
| [`docs/fine_tuning_guide.md`](docs/fine_tuning_guide.md) | Step-by-step LLaMA-Factory training guide |

---

## 📊 Key Results

<table>
<tr>
<td width="50%">

### Before Fine-Tuning (Baseline)
| Metric | Value |
|--------|-------|
| **Character Error Rate** | 111.43% |
| **Exact Match Accuracy** | 12.72% |

> ⚠️ CER > 100% indicates severe hallucination — the base model frequently outputs hundreds of repetitive characters for short manga text inputs.

</td>
<td width="50%">

### After Fine-Tuning (LoRA)
| Metric | Value |
|--------|-------|
| **Character Error Rate** | **26.02%** |
| **Exact Match Accuracy** | **55.91%** |

> ✅ Hallucination nearly eliminated. Exact match accuracy **quadrupled** from 12.7% to 55.9%.

</td>
</tr>
</table>

### Error Distribution (Post-Training)

```
Perfect  (CER = 0)  : ████████████████████░░  55.9%
Good     (CER ≤ 0.2): ████░░░░░░░░░░░░░░░░░  ~15%
Partial  (0.2–0.8)  : ████░░░░░░░░░░░░░░░░░  ~15%
Bad      (CER > 0.8): ███░░░░░░░░░░░░░░░░░░  ~14%
```

---

## 🔧 Architecture

```mermaid
graph LR
    subgraph Data Pipeline
        A[Manga109-s<br/>Real manga pages] -->|Bounding box crop| C[ShareGPT JSON]
        B[manga-synthetic<br/>58k synthetic images] -->|Direct format| C
    end

    subgraph Training
        C -->|143k train / 2k val| D[LLaMA-Factory]
        D -->|LoRA rank=8, BF16| E[GLM-OCR + LoRA Adapter]
    end

    subgraph Inference
        E --> F[evaluate.py<br/>CER & Exact Match]
        E --> G[web_ui.py<br/>Gradio Interface]
    end

    style A fill:#1a1a2e,stroke:#58a6ff,color:#fff
    style B fill:#1a1a2e,stroke:#58a6ff,color:#fff
    style C fill:#16213e,stroke:#f778ba,color:#fff
    style D fill:#0f3460,stroke:#58a6ff,color:#fff
    style E fill:#533483,stroke:#f778ba,color:#fff
    style F fill:#1a1a2e,stroke:#58a6ff,color:#fff
    style G fill:#1a1a2e,stroke:#58a6ff,color:#fff
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/Psyka/glm-ocr-manga-finetune.git
cd glm-ocr-manga-finetune

python -m venv venv && source venv/bin/activate  # or .\venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Install LLaMA-Factory

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory && pip install -e . && pip install -r requirements/metrics.txt
pip install --upgrade transformers
cd ..
```

### 3. Prepare Data

```bash
# Set your Manga109-s path (or use --manga109-root)
export MANGA109_ROOT=/path/to/Manga109s_released_2023_12_07

python prepare_data.py
```

### 4. Train

```bash
cd LLaMA-Factory
DISABLE_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES=0 llamafactory-cli train ../glm_ocr_lora_sft.yaml
```

### 5. Evaluate

```bash
# Baseline
python evaluate.py --manga109-root /path/to/Manga109s

# With LoRA adapter
python evaluate.py --manga109-root /path/to/Manga109s --lora-path ./LLaMA-Factory/saves/glm-ocr/lora/sft
```

### 6. Interactive Demo

```bash
python web_ui.py --lora-path ./LLaMA-Factory/saves/glm-ocr/lora/sft
# Open http://127.0.0.1:7860
```

---

## 📁 Repository Structure

```
glm-ocr-manga-finetune/
├── docs/
│   ├── fine_tuning_guide.md     # LLaMA-Factory step-by-step guide
│   └── methodology.md          # Technical methodology & results
├── .gitignore
├── LICENSE                      # MIT
├── MODEL_CARD.md                # HuggingFace model card
├── README.md                    # ← You are here
├── requirements.txt             # Python dependencies
├── evaluate.py                  # Benchmark evaluation script
├── prepare_data.py              # Dataset preparation pipeline
├── web_ui.py                    # Gradio inference UI
├── glm_ocr_lora_sft.yaml       # Training configuration
├── glm_ocr_baseline_results.json    # Baseline evaluation results
└── glm_ocr_lora_results.json       # Post-training evaluation results
```

---

<details>
<summary><b>⚙️ Training Hyperparameters</b></summary>

| Parameter | Value |
|-----------|-------|
| Base Model | zai-org/GLM-OCR (0.9B) |
| Fine-tuning Method | LoRA |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.1 |
| LoRA Target | All linear layers |
| Precision | BFloat16 |
| Batch Size | 4 |
| Gradient Accumulation | 4 (effective batch = 16) |
| Learning Rate | 1e-4 |
| LR Scheduler | Cosine |
| Warmup Ratio | 0.1 |
| Epochs | 3 |
| Max Sequence Length | 1024 |
| Gradient Checkpointing | Enabled |
| Hardware | RTX 3060 12GB |
| Training Time | ~12 hours |
| Total Steps | ~26,856 |

</details>

<details>
<summary><b>📚 Data Sources</b></summary>

### Manga109-s
- Academic manga dataset with XML bounding-box annotations
- Full-page scans → programmatic text region cropping
- Provides real-world manga typography (vertical text, varied fonts, furigana)

### manga-synthetic (HuggingFace)
- ~58,000 synthetic manga-style text images
- Diverse fonts, orientations, and text lengths
- Provides training volume and typographic variety

### Combined Corpus
- **Total**: ~159,145 image-text pairs
- **Train**: 143,230 samples (90%)
- **Validation**: 2,000 samples (truncated from ~15k for faster eval)

</details>

<details>
<summary><b>🔍 Technical Decisions & Lessons Learned</b></summary>

### The Quantization Misstep
Initially attempted **QLoRA (4-bit quantization)** via `bitsandbytes`, assuming it was necessary for a 12GB GPU. This broke the visual projection layers with an `AttributeError`.

### The Pivot
GLM-OCR is only **0.9B parameters** — small enough for standard **BF16 LoRA** on 12GB VRAM. Removing quantization preserved mathematical precision in the visual encoder and resulted in successful training without OOM errors.

### Why CER > 100% at Baseline
The base model exhibited severe hallucination on manga inputs — a single comma in the ground truth could produce hundreds of repeated characters. The LoRA adapter nearly eliminates this failure mode.

</details>

---

## 📄 Citation

```bibtex
@misc{glm-ocr-manga-lora,
  title   = {GLM-OCR-Manga-LoRA: Fine-tuning GLM-OCR for Manga Text Recognition},
  author  = {Psyka},
  year    = {2026},
  url     = {https://github.com/Psyka/glm-ocr-manga-finetune},
}
```

## Acknowledgments

- **[GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)** by ZhipuAI — The compact 0.9B vision-language OCR model
- **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** by hiyouga — Training framework
- **[Manga109-s](http://www.manga109.org/)** — Academic manga dataset
- **[manga-synthetic](https://huggingface.co/datasets/jzhang533/manga-synthetic)** — Synthetic training data

---

<p align="center">
  <sub>Built with ❤️ for the manga translation community</sub>
</p>
