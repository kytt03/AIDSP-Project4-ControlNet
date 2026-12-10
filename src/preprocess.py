from __future__ import annotations

import numpy as np
from PIL import Image
from skimage import feature, morphology


def resize_to_multiple(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize to the diffusion canvas while keeping RGB mode predictable."""
    return image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)


def canny_image(
    image: Image.Image,
    low_threshold: int = 100,
    high_threshold: int = 200,
    width: int = 512,
    height: int = 512,
) -> Image.Image:
    image = resize_to_multiple(image, width, height)
    gray = np.array(image.convert("L"), dtype=np.float32) / 255.0
    low = max(0.0, min(1.0, low_threshold / 255.0))
    high = max(0.0, min(1.0, high_threshold / 255.0))
    edges = feature.canny(gray, low_threshold=low, high_threshold=high)
    edges = (edges.astype(np.uint8) * 255)[:, :, None]
    edges = np.concatenate([edges, edges, edges], axis=2)
    return Image.fromarray(edges)


def sketch_to_control(image: Image.Image, width: int = 512, height: int = 512) -> Image.Image:
    image = resize_to_multiple(image, width, height).convert("L")
    np_image = np.array(image)
    binary = np_image < 245
    binary = morphology.binary_dilation(binary, morphology.square(2))
    control = np.where(binary, 0, 255).astype(np.uint8)
    control = np.stack([control, control, control], axis=2)
    return Image.fromarray(control)
