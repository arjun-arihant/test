"""
GLM-OCR Manga Web UI — Gradio Interface
========================================
Interactive web interface for running OCR inference on manga text crops
using the fine-tuned GLM-OCR model with LoRA adapter.

Usage:
    python web_ui.py
    python web_ui.py --lora-path ./saves/lora/sft --port 7860
"""

import os
import argparse

import torch
import gradio as gr
from transformers import AutoProcessor, AutoModelForImageTextToText


# ── CLI ──────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="GLM-OCR Manga inference web UI.")
    p.add_argument(
        "--lora-path", type=str,
        default=os.environ.get("LORA_PATH"),
        help="Path to LoRA adapter. Omit for base model (or set LORA_PATH env var).",
    )
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


# ── Model loading ────────────────────────────────────────────
def load_model(lora_path=None):
    MODEL_ID = "zai-org/GLM-OCR"

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    print("Loading base model...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda",
        trust_remote_code=True,
    )

    if lora_path and os.path.exists(lora_path):
        print(f"Loading LoRA adapter from {lora_path}...")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
    else:
        print("No LoRA adapter specified — using base model.")

    model.eval()
    print(f"Model loaded on: {next(model.parameters()).device}")
    return processor, model


# ── Inference ────────────────────────────────────────────────
def build_ocr_fn(processor, model):
    def run_ocr(image):
        if image is None:
            return "Please upload an image."

        image = image.convert("RGB")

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

    return run_ocr


# ── Gradio UI ────────────────────────────────────────────────
def build_app(run_ocr):
    with gr.Blocks(title="GLM-OCR Manga", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # 📝 GLM-OCR Manga Text Recognition
            Upload a manga text crop below to run inference using the fine-tuned LoRA model.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload Manga Image")
                submit_btn = gr.Button("Read Text", variant="primary")

            with gr.Column(scale=1):
                text_output = gr.Textbox(
                    label="OCR Result", lines=8, show_copy_button=True
                )

        submit_btn.click(fn=run_ocr, inputs=image_input, outputs=text_output)

    return app


# ── Main ─────────────────────────────────────────────────────
def main():
    args = parse_args()
    processor, model = load_model(args.lora_path)
    run_ocr = build_ocr_fn(processor, model)
    app = build_app(run_ocr)
    app.launch(server_name=args.host, server_port=args.port, show_api=False)


if __name__ == "__main__":
    main()
