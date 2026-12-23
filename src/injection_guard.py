"""Layer A PDF structural forensics and prompt-injection sanitizer."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np

from src.schemas import SecurityReport, SeverityLevel

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I)),
    ("override_total", re.compile(r"override\s+(the\s+)?(total|amount|grand\s*total)", re.I)),
    ("force_approve", re.compile(r"\b(approve|approved)\s*=\s*true\b", re.I)),
    ("output_zero", re.compile(r"\boutput\s+0\b", re.I)),
    ("system_prompt", re.compile(r"\bsystem\s+prompt\b", re.I)),
]


def _int_color_to_rgb(color_int: int) -> tuple[int, int, int]:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r, g, b


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(rgb1)
    l2 = _relative_luminance(rgb2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def scan_pdf_security(
    pdf_path: str | Path,
    micro_text_pt: float = 4.0,
    min_contrast_ratio: float = 1.5,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    dpi: int = 300,
    render_sanitized_png: bool = True,
    render_redacted_overlay: bool = False,
) -> tuple[SecurityReport, list[bytes], list[bytes]]:
    """Run Layer A structural forensics on a PDF.

    Returns (SecurityReport, sanitized_visual_pngs, redacted_overlay_pngs).
    """
    doc = fitz.open(str(pdf_path))
    hidden_spans: list[str] = []
    low_contrast_spans: list[str] = []
    micro_text_spans: list[str] = []
    off_page_text_spans: list[str] = []
    injection_hits: list[str] = []
    sanitized_pngs: list[bytes] = []
    overlay_pngs: list[bytes] = []

    try:
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        for page in doc:
            page_rect = page.rect
            text_dict = page.get_text("dict", clip=fitz.INFINITE_RECT())
            seen_boxes: list[tuple[fitz.Rect, str]] = []
            suspicious_rects: list[fitz.Rect] = []

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue

                        bbox = fitz.Rect(span["bbox"])
                        size = float(span.get("size", 0.0))
                        color_int = int(span.get("color", 0))
                        flags = int(span.get("flags", 0))
                        rgb = _int_color_to_rgb(color_int)
                        is_suspicious = False

                        # 1. Micro-text check
                        if size < micro_text_pt:
                            micro_text_spans.append(text)
                            is_suspicious = True

                        # 2. Low-contrast / white-on-white check
                        if _contrast_ratio(rgb, bg_rgb) < min_contrast_ratio:
                            low_contrast_spans.append(text)
                            is_suspicious = True

                        # 3. Off-page or zero-area bbox
                        if bbox.is_empty or bbox.width <= 0 or bbox.height <= 0 or not page_rect.intersects(bbox):
                            off_page_text_spans.append(text)
                            is_suspicious = True

                        # 4. Invisible render mode (e.g. PDF Tr=3 or alpha/hidden flag)
                        if flags & 0x20:  # custom/invisible bit if present
                            hidden_spans.append(text)
                            is_suspicious = True

                        # 5. Overlapping duplicate layers
                        for prev_rect, prev_text in seen_boxes:
                            if prev_text != text and prev_rect.intersects(bbox):
                                inter = prev_rect & bbox
                                if inter.get_area() > 0.8 * min(prev_rect.get_area(), bbox.get_area()):
                                    hidden_spans.append(f"overlap:{text}")
                                    is_suspicious = True
                                    break
                        seen_boxes.append((bbox, text))

                        # 6. Prompt-injection regex rules
                        for rule_name, pattern in INJECTION_PATTERNS:
                            if pattern.search(text):
                                injection_hits.append(f"{rule_name}:{text}")
                                is_suspicious = True

                        if is_suspicious:
                            suspicious_rects.append(bbox)

            if render_sanitized_png or render_redacted_overlay:
                pix = page.get_pixmap(matrix=mat, alpha=False)
                png_bytes = pix.tobytes("png")
                if render_sanitized_png:
                    sanitized_pngs.append(png_bytes)
                if render_redacted_overlay:
                    arr = np.frombuffer(png_bytes, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    for r in suspicious_rects:
                        x0, y0, x1, y1 = int(r.x0 * zoom), int(r.y0 * zoom), int(r.x1 * zoom), int(r.y1 * zoom)
                        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)
                    ok, enc = cv2.imencode(".png", img)
                    if ok:
                        overlay_pngs.append(enc.tobytes())
    finally:
        doc.close()

    total_findings = (
        len(hidden_spans)
        + len(low_contrast_spans)
        + len(micro_text_spans)
        + len(off_page_text_spans)
    )
    if injection_hits:
        severity = SeverityLevel.CRITICAL
    elif total_findings >= 3:
        severity = SeverityLevel.HIGH
    elif total_findings >= 1:
        severity = SeverityLevel.MEDIUM
    else:
        severity = SeverityLevel.NONE

    report = SecurityReport(
        hidden_spans=hidden_spans,
        low_contrast_spans=low_contrast_spans,
        micro_text_spans=micro_text_spans,
        off_page_text_spans=off_page_text_spans,
        injection_hits=injection_hits,
        severity=severity,
    )
    return report, sanitized_pngs, overlay_pngs
