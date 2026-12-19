"""The single image-processing contract for the Phase9 B0 release.

Both materialised-PNG preparation and raw-video inference must call this module.
Changing interpolation, channel order, or normalisation changes model inputs and
therefore invalidates direct comparison with the B0 training run.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image


IMAGE_NET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_NET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
PREPROCESS_PROFILE = "opencv_bgr_to_rgb__pil_bilinear_short224_then_400x224__imagenet_norm_v1"


def resize_rgb_like_training(
    frame_rgb: np.ndarray,
    input_height: int = 224,
    input_width: int = 400,
) -> Image.Image:
    """Apply B0's historical two-stage Pillow resize without crop or padding."""
    height = int(input_height)
    width = int(input_width)
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid target geometry: {width}x{height}")
    image = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8), mode="RGB")
    source_width, source_height = image.size
    if source_width <= 0 or source_height <= 0:
        return Image.new("RGB", (width, height), (0, 0, 0))
    if min(source_width, source_height) != height:
        if source_height < source_width:
            resized_width = max(1, int(round(source_width * height / source_height)))
            resized_height = height
        else:
            resized_width = height
            resized_height = max(1, int(round(source_height * height / source_width)))
        image = image.resize((resized_width, resized_height), PIL_BILINEAR)
    if image.size != (width, height):
        image = image.resize((width, height), PIL_BILINEAR)
    return image


def bgr_frame_to_model_tensor(
    frame_bgr: np.ndarray,
    input_height: int = 224,
    input_width: int = 400,
) -> torch.Tensor:
    """Convert one OpenCV BGR frame to the B0 CxHxW inference tensor."""
    if frame_bgr is None or np.asarray(frame_bgr).ndim != 3:
        raise ValueError("Expected a non-empty HxWx3 BGR frame")
    rgb = cv2.cvtColor(np.asarray(frame_bgr), cv2.COLOR_BGR2RGB)
    resized = np.asarray(
        resize_rgb_like_training(rgb, input_height=input_height, input_width=input_width),
        dtype=np.float32,
    )
    normalized = (resized / 255.0 - IMAGE_NET_MEAN) / IMAGE_NET_STD
    return torch.from_numpy(normalized).permute(2, 0, 1).contiguous()


def rgb_frame_to_png_array(
    frame_rgb: np.ndarray,
    input_height: int = 224,
    input_width: int = 400,
) -> np.ndarray:
    """Return the exact RGB pixels written by the B0 PNG-preparation path."""
    return np.asarray(
        resize_rgb_like_training(frame_rgb, input_height=input_height, input_width=input_width),
        dtype=np.uint8,
    )
