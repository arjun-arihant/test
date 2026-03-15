# Methodology: Fine-Tuning GLM-OCR for Manga Translation

This document details the exact technical approach, architecture decisions, and experimental methodology used to fine-tune the Base **GLM-OCR** model for specialized Japanese manga text recognition.

## 1. Objective Setup

**Goal:** Improve GLM-OCR's baseline Character Error Rate (CER) on manga text by addressing specific failure modes identified during baseline evaluation:
*   Inability to parse complex, vertical typography.
*   Interference from *furigana* (small phonetic guides).
*   Hallucinations (e.g., endlessly repeating characters like commas).

## 2. Dataset Sourcing and Pipeline

A robust model requires diverse and plentiful data. We aggregated two distinct datasets to build our corpus:

### 2.1 The Data Sources
1.  **Manga109-s (Real-World Benchmark):** An academic dataset containing fully annotated, high-quality manga pages.
2.  **jzhang533/manga-synthetic (HuggingFace Volume):** A large-scale (~58,000 images) synthetic dataset containing varied manga-style Japanese text, fonts, and orientations to provide volume and diversity.

### 2.2 Extraction & Preprocessing
A custom data pipeline (`prepare_data.py`) was engineered to process these datasets:
*   **Bounding Box Cropping:** Bounding box coordinates from Manga109-s XML annotations were used to crop out exact text regions, isolating the speech bubbles from the complex background art.
*   **ShareGPT Formatting:** All text/image pairs were reformatted into the conversational ShareGPT structure required by modern instruction-tuning frameworks.
    *   **User:** `<image>Text Recognition:`
    *   **Assistant:** `[Ground Truth Text]`

### 2.3 Split Methodology
*   **Total Corpus Size:** 159,145 processed image-text pairs.
*   **Training Set (90%):** 143,230 samples.
*   **Validation Set:** Explicitly truncated from ~15k down to exactly **2,000 samples**. This optimization drastically reduces the computational overhead of the intermittent evaluation phase, turning a multi-hour bottleneck into a quick checkpoint metric.

## 3. Training Architecture & Hyperparameters

We utilized **LLaMA-Factory**, a state-of-the-art framework for efficient model fine-tuning.

### 3.1 Initial Deployment Hurdle: The Quantization Misstep
Initially, we assumed 4-bit Quantization (QLoRA) using `bitsandbytes` was mandatory to fit the multimodal model onto a 12GB VRAM RTX 3060. However, forcing 4-bit quantization on GLM-OCR broke the visual projection layer mapping (`AttributeError: 'GlmOcrForConditionalGeneration' object has no attribute 'visual'`).

### 3.2 The Pivot: Standard LoRA
Upon reviewing the official GLM-OCR documentation, we identified that the model is exceptionally lightweight (**0.9B parameters**). We pivoted our strategy:
*   **Removed 4-bit Quantization:** This avoided the visual layer corruption.
*   **Maintained BF16 Precision:** Training natively in Bfloat16 preserves mathematical accuracy for the visual encoder while easily fitting into 12GB VRAM.
*   **Parameter-Efficient Fine-Tuning (PEFT):** We injected Low-Rank Adaptation (LoRA) matrices into all linear layers (`lora_target: all`) with a `lora_rank` of 8.

### 3.3 Training Configuration
The final configuration deployed via `glm_ocr_lora_sft.yaml`:
*   **Precision:** Bfloat16 (`bf16: true`)
*   **Batch Size:** `per_device_train_batch_size: 4`
*   **Gradient Accumulation:** 4 steps (Effective Batch Size = 16)
*   **Learning Rate:** `1.0e-4` with Cosine Scheduler
*   **VRAM Optimization:** Gradient Checkpointing (`true`)
*   **Epochs:** 3

## 4. Training Execution & Loss Dynamics

*   **Training Infrastructure:** Single NVIDIA RTX 3060 (12GB VRAM).
*   **Total Steps:** ~26,856 steps.
*   **Loss Curve Analysis:** 
    *   The model converged beautifully. The initial validation loss quickly plummeted from `~1.40` to `~0.75` within the first 1,000 steps.
    *   Over the remaining 12 hours of training running across the 143k dataset, the loss steadily decayed down to `~0.30`, maintaining stable gradients without any anomalous spikes, proving the learning rate and gradient accumulation configurations were perfectly scaled limits for the batch size.

## 5. Evaluation & Results

To objectively measure the efficacy of the LoRA adapter, we utilized our custom `evaluate.py` benchmarking script. The script dynamically overlays the trained LoRA `PeftModel` onto the frozen GLM-OCR base model and evaluates a withheld test split from Manga109-s.

### 5.1 Baseline Metrics (Pre-Training)
*   **Character Error Rate (CER):** 111.43%
*   **Exact Match Accuracy:** 12.72%

### 5.2 Fine-Tuned Metrics (Post-Training)
*   **Character Error Rate (CER):** 26.02%
*   **Exact Match Accuracy:** 55.91%

### 5.3 Comparative Analysis
*   **Hallucination Elimination:** The baseline model's >100% CER was heavily skewed by severe hallucinations (e.g., a single comma in the ground truth resulting in the model outputting hundreds of repetitive characters). Post-LoRA, this failure mode was almost entirely eliminated.
*   **Accuracy Quadrupled:** The model went from correctly parsing 1/8th of crops identically to over half (56%).
*   **Overall:** The LoRA on the BFloat16 backbone successfully mapped the intricate manga font features to their standard Japanese text equivalents and completely restructured the model's tendency to break on vertical orientation.

