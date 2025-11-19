from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

EMBEDDER = None
PREPROC = None


def init_embedder() -> None:
    """Load and freeze the MobileNetV3-Large feature extractor."""
    global EMBEDDER, PREPROC
    if EMBEDDER is not None:
        return
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = mobilenet_v3_large(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    EMBEDDER = model
    PREPROC = weights.transforms()


@torch.inference_mode()
def embed_crop(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    size = min(img.width, img.height)
    img = img.crop(
        (
            (img.width - size) // 2,
            (img.height - size) // 2,
            (img.width + size) // 2,
            (img.height + size) // 2,
        )
    )
    img = ImageOps.autocontrast(img, cutoff=1)
    tensor = PREPROC(img).unsqueeze(0)
    vec = EMBEDDER(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    vec /= np.linalg.norm(vec) + 1e-8
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8))
    )


__all__ = ["init_embedder", "embed_crop", "cosine_similarity"]
