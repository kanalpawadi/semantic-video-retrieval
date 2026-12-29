"""Check that CLIP runs correctly on this machine and report speed and memory.

Usage: python scripts/check_gpu.py
"""
import time

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
COLORS = {"red": (220, 20, 20), "green": (20, 180, 20), "blue": (20, 20, 220)}


def to_unit(features):
    # transformers 5 returns an output object; earlier versions return a tensor.
    if not torch.is_tensor(features):
        features = features.pooler_output
    return torch.nn.functional.normalize(features.float(), dim=-1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"torch {torch.__version__} on {name}")

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL)

    # Correctness: each colour image must match its own caption best.
    images = [Image.new("RGB", (224, 224), rgb) for rgb in COLORS.values()]
    texts = [f"a plain {color} image" for color in COLORS]
    with torch.inference_mode():
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        tokens = processor(text=texts, return_tensors="pt", padding=True).to(device)
        image_vecs = to_unit(model.get_image_features(pixel_values=pixels.to(device, dtype)))
        text_vecs = to_unit(model.get_text_features(**tokens))
        scores = (image_vecs @ text_vecs.T).cpu().numpy()
    print("image/text similarity:\n", np.round(scores, 3))
    assert (scores.argmax(axis=1) == np.arange(len(COLORS))).all(), "wrong matches"

    # Speed of the model alone (no video decoding or preprocessing).
    batch = torch.randn(32, 3, 224, 224, device=device, dtype=dtype)
    with torch.inference_mode():
        for _ in range(3):
            model.get_image_features(pixel_values=batch)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            model.get_image_features(pixel_values=batch)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    print(f"encoder speed: {320 / seconds:.0f} frames/s at batch size 32")
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print("CHECK_OK")


if __name__ == "__main__":
    main()
