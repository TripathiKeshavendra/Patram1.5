"""Selective OpenCV recovery preprocessing and ROI cropping (Stage 4 only)."""

from __future__ import annotations

import cv2
import numpy as np


def _decode_png(png_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode PNG bytes")
    return img


def _encode_png(img: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Failed to encode image to PNG")
    return enc.tobytes()


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate skew angle in degrees using HoughLinesP."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0
    angles = []
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = line
        if x1 == x2 and y1 == y2:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if -45.0 <= angle <= 45.0:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def deskew_image(img: np.ndarray, angle_deg: float | None = None) -> np.ndarray:
    """Rotate image to correct skew if |angle| > 0.3 deg."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    angle = estimate_skew_angle(gray) if angle_deg is None else angle_deg
    if abs(angle) <= 0.3:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=border_val)


def preprocess_for_recovery(
    png_bytes: bytes,
    apply_binarization: bool = True,
    clahe_clip_limit: float = 2.0,
) -> bytes:
    """Run OpenCV recovery pipeline: grayscale -> Gaussian -> deskew -> CLAHE -> adaptive binarize."""
    img = _decode_png(png_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    deskewed = deskew_image(blurred)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(deskewed)

    if apply_binarization:
        result = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10,
        )
    else:
        result = enhanced

    return _encode_png(result)


def crop_roi(
    png_bytes: bytes,
    bbox: tuple[int, int, int, int],
    pad_px: int = 12,
) -> bytes:
    """Return a padded tight ROI crop around (x0, y0, x1, y1)."""
    img = _decode_png(png_bytes)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    cx0 = max(0, x0 - pad_px)
    cy0 = max(0, y0 - pad_px)
    cx1 = min(w, x1 + pad_px)
    cy1 = min(h, y1 + pad_px)
    if cx1 <= cx0 or cy1 <= cy0:
        raise ValueError(f"Invalid crop bbox after clamping: {(cx0, cy0, cx1, cy1)}")
    crop = img[cy0:cy1, cx0:cx1]
    return _encode_png(crop)
