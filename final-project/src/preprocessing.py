"""Hand cropping and tensor conversion matching the training data pipeline."""
import math

import numpy as np
import torch
from PIL import Image, ImageOps

from . import config


def landmark_box(landmarks, width, height, expand=config.LANDMARK_EXPAND):
    """Pixel box (l, t, r, b) around 21 normalized landmarks.

    Landmarks sit on joints and fingertips, so the box is widened slightly to
    approximate the HaGRID annotation boxes used during training.
    """
    xs = [p.x * width for p in landmarks]
    ys = [p.y * height for p in landmarks]
    l, r, t, b = min(xs), max(xs), min(ys), max(ys)
    w, h = r - l, b - t
    return l - expand * w, t - expand * h, r + expand * w, b + expand * h


def crop_hand(frame_rgb, box, pad=config.CROP_PAD, size=config.IMAGE_SIZE):
    """Crop, add context and letterbox to size x size, as in Notebook 01."""
    H, W = frame_rgb.shape[:2]
    l, t, r, b = box
    l, t, r, b = max(0, l), max(0, t), min(W, r), min(H, b)
    cw, ch = r - l, b - t
    if cw < 8 or ch < 8:
        return None
    coords = (max(0, math.floor(l - pad * cw)), max(0, math.floor(t - pad * ch)),
              min(W, math.ceil(r + pad * cw)), min(H, math.ceil(b + pad * ch)))
    image = Image.fromarray(frame_rgb).crop(coords)
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


_MEAN = torch.tensor(config.MEAN).view(3, 1, 1)
_STD = torch.tensor(config.STD).view(3, 1, 1)


def to_tensor(image):
    """PIL RGB image -> normalized 1x3xHxW tensor."""
    x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - _MEAN) / _STD).unsqueeze(0)
