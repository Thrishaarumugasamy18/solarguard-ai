"""Image validation, preprocessing and encoding helpers (no deep-learning imports)."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..models.model_config import ModelConfig

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_SIDE = 16        # infrared module crops can be as small as 24x40 pixels
DISPLAY_MIN_LONG_SIDE = 320
MAX_PIXELS = 50_000_000
DISPLAY_MAX_SIDE = 1024

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageValidationError(Exception):
    """The uploaded file cannot be analysed. ``message`` is safe to show to an engineer."""

    def __init__(self, message: str, code: str = "invalid_image"):
        super().__init__(message)
        self.message = message
        self.code = code


def validate_upload(filename: str, data: bytes, max_bytes: int) -> Image.Image:
    """Validate an uploaded file and return a fully loaded PIL image (EXIF-rotated)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a JPG, JPEG or PNG image.",
            "unsupported_type",
        )
    if not data:
        raise ImageValidationError("The file is empty.", "empty_file")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"The file is {len(data) / 1048576:.1f} MB; the limit is {max_bytes // 1048576} MB.",
            "file_too_large",
        )
    try:
        probe = Image.open(io.BytesIO(data))
        fmt = probe.format
        probe.verify()  # structural check; the image must be re-opened afterwards
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError:
        raise ImageValidationError("The image has too many pixels to process safely.", "too_large_pixels")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageValidationError(
            "The file could not be read as an image. It may be corrupted or renamed from another format.",
            "corrupt_image",
        )
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"The file content is {fmt or 'unknown'}, not JPG/PNG, even though the extension says otherwise.",
            "format_mismatch",
        )
    if min(img.size) < MIN_SIDE:
        raise ImageValidationError(
            f"The image is only {img.size[0]}x{img.size[1]} pixels; at least {MIN_SIDE}x{MIN_SIDE} is required.",
            "too_small",
        )
    img = ImageOps.exif_transpose(img)
    return img


def to_8bit(img: Image.Image) -> Image.Image:
    """Convert 16-bit / 32-bit / float grayscale images to 8-bit by proper scaling."""
    if img.mode in ("I;16", "I;16L", "I;16B", "I"):
        arr = np.asarray(img, dtype=np.float32)
        top = 65535.0 if arr.max() > 255 else 255.0
        return Image.fromarray(np.clip(arr / top * 255.0, 0, 255).astype(np.uint8), "L")
    if img.mode == "F":
        arr = np.asarray(img, dtype=np.float32)
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "L")
    return img


def to_model_image(img: Image.Image, channels: int) -> Image.Image:
    """Channel conversion used at training time: grayscale replicated to RGB, or single channel."""
    img = to_8bit(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA").convert("RGB") if img.mode != "LA" else img.convert("L")
    return img.convert("L") if channels == 1 else img.convert("RGB")


def preprocess_array(img: Image.Image, cfg: ModelConfig) -> np.ndarray:
    """Resize, convert and normalise -> float32 array shaped (C, H, W)."""
    h, w = cfg.input_size
    work = to_model_image(img, cfg.input_channels).resize((w, h), Image.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    mean = np.asarray(cfg.mean, dtype=np.float32).reshape(1, 1, -1)
    std = np.asarray(cfg.std, dtype=np.float32).reshape(1, 1, -1)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def make_display_image(img: Image.Image, max_side: int = DISPLAY_MAX_SIDE) -> Image.Image:
    """RGB image no larger than ``max_side``; Grad-CAM overlays are rendered at this size."""
    rgb = to_8bit(img)
    rgb = rgb.convert("RGB")
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.LANCZOS)
    elif max(rgb.size) < DISPLAY_MIN_LONG_SIDE:  # tiny images: enlarge for display so the heatmap overlay is legible
        up = DISPLAY_MIN_LONG_SIDE / max(rgb.size)
        rgb = rgb.resize((round(rgb.width * up), round(rgb.height * up)), Image.BICUBIC)
    return rgb


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def data_url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
