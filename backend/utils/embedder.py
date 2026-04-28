"""
CLIP embedding utilities.
Model is loaded once at module import time so it's shared across all requests.
"""
from __future__ import annotations

import clip  # openai/CLIP
import torch
import numpy as np
from PIL import Image


_MODEL_NAME = "ViT-B/32"
_device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[embedder] Loading CLIP model '{_MODEL_NAME}' on {_device}…")
_model, _preprocess = clip.load(_MODEL_NAME, device=_device)
_model.eval()
print("[embedder] CLIP ready.")


def embed_images(frame_paths: list[str], batch_size: int = 32) -> np.ndarray:
    """
    Encode a list of image paths using CLIP.
    Returns a float32 numpy array of shape (N, D), L2-normalized.
    """
    all_embeddings = []

    for start in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[start : start + batch_size]
        images = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(_preprocess(img))
            except Exception:
                # If a frame is corrupt, use a blank image
                images.append(_preprocess(Image.new("RGB", (224, 224))))

        image_tensor = torch.stack(images).to(_device)
        with torch.no_grad():
            features = _model.encode_image(image_tensor)
            features = features / features.norm(dim=-1, keepdim=True)  # L2 normalize
        all_embeddings.append(features.cpu().numpy().astype(np.float32))

    return np.concatenate(all_embeddings, axis=0)  # shape: (N, 512)


def embed_text(query: str) -> np.ndarray:
    """
    Encode a natural-language query using CLIP.
    Returns a float32 numpy array of shape (1, D), L2-normalized.
    """
    tokens = clip.tokenize([query]).to(_device)
    with torch.no_grad():
        features = _model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy().astype(np.float32)  # shape: (1, 512)
