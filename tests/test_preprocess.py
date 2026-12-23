"""Tests for src/preprocess.py."""

import cv2
import numpy as np
import pytest

from src.preprocess import crop_roi, estimate_skew_angle, preprocess_for_recovery


def _make_text_png(angle_deg: float = 0.0) -> bytes:
    img = np.full((300, 500, 3), 255, dtype=np.uint8)
    cv2.putText(img, "INVOICE TOTAL 1180.00", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.line(img, (40, 170), (440, 170), (0, 0, 0), 2)
    if angle_deg != 0.0:
        mat = cv2.getRotationMatrix2D((250, 150), angle_deg, 1.0)
        img = cv2.warpAffine(img, mat, (500, 300), borderValue=(255, 255, 255))
    _, enc = cv2.imencode(".png", img)
    return enc.tobytes()


def test_preprocess_for_recovery_returns_valid_png():
    png = _make_text_png(angle_deg=5.0)
    out = preprocess_for_recovery(png, apply_binarization=True)
    arr = np.frombuffer(out, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    assert decoded is not None
    assert decoded.shape == (300, 500)


def test_preprocess_without_binarization():
    png = _make_text_png()
    out = preprocess_for_recovery(png, apply_binarization=False)
    assert len(out) > 100


def test_estimate_skew_angle_detects_tilt():
    png = _make_text_png(angle_deg=8.0)
    arr = np.frombuffer(png, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    angle = estimate_skew_angle(gray)
    assert abs(angle) > 2.0


def test_crop_roi_clamps_and_pads():
    png = _make_text_png()
    cropped = crop_roi(png, (50, 100, 200, 180), pad_px=10)
    arr = np.frombuffer(cropped, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img.shape[0] == 100  # (180+10) - (100-10)
    assert img.shape[1] == 170  # (200+10) - (50-10)


def test_crop_roi_invalid_bbox_raises():
    png = _make_text_png()
    with pytest.raises(ValueError, match="Invalid crop bbox"):
        crop_roi(png, (200, 200, 100, 100), pad_px=0)
