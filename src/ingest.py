"""Document ingestion, safety checks, 300 DPI rendering, and image quality metrics."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_MAX_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

MAGIC_HEADERS: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
}

PDF_SCRIPT_TOKENS = (b"/JS", b"/JavaScript", b"/OpenAction", b"/Launch")


class IngestError(ValueError):
    """Raised when an input file fails safety or integrity checks."""


@dataclass
class ImageQualityMetrics:
    blur_score: float  # Laplacian variance; lower means blurrier
    skew_angle_deg: float
    contrast_ratio: float
    is_blank: bool


@dataclass
class IngestedPage:
    page_number: int
    png_bytes: bytes
    image_sha256: str
    width: int
    height: int
    quality: ImageQualityMetrics


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_file_safety(
    file_path: str | Path,
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
) -> tuple[Path, str, list[str]]:
    """Validate extension, size, magic bytes, integrity, and PDF script actions.

    Returns (resolved_path, extension, script_warnings).
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise IngestError(f"File does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestError(f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    size = path.stat().st_size
    if size == 0:
        raise IngestError(f"File is empty: {path}")
    if size > max_size_bytes:
        raise IngestError(f"File size {size} exceeds max {max_size_bytes} bytes")

    raw_bytes = path.read_bytes()
    expected_magics = MAGIC_HEADERS[ext]
    if not any(raw_bytes.startswith(m) for m in expected_magics):
        raise IngestError(f"Magic-byte header mismatch for {ext}: {path}")
    if ext == ".webp" and raw_bytes[8:12] != b"WEBP":
        raise IngestError(f"Invalid WEBP container header: {path}")

    script_warnings: list[str] = []
    if ext == ".pdf":
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            if doc.page_count < 1:
                raise IngestError("PDF has 0 pages")
            doc.close()
        except IngestError:
            raise
        except Exception as exc:
            raise IngestError(f"Corrupt PDF: {exc}") from exc

        for token in PDF_SCRIPT_TOKENS:
            if re.search(rb"(?<![A-Za-z0-9])" + re.escape(token) + rb"(?![A-Za-z0-9])", raw_bytes):
                script_warnings.append(token.decode("ascii"))
    else:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
        except Exception as exc:
            raise IngestError(f"Corrupt image: {exc}") from exc

    return path, ext, script_warnings


def compute_image_quality(png_bytes: bytes) -> ImageQualityMetrics:
    """Compute blur (Laplacian variance), skew angle, contrast ratio, and blank check."""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise IngestError("Failed to decode image bytes for quality metrics")

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    p5, p95 = np.percentile(gray, [5, 95])
    contrast_ratio = float((p95 + 1.0) / (p5 + 1.0))
    is_blank = bool(np.std(gray) < 2.0)

    # Estimate skew angle via Hough lines on Canny edges
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)
    skew_angle = 0.0
    if lines is not None and len(lines) > 0:
        angles = []
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0 and dy == 0:
                continue
            angle = np.degrees(np.arctan2(dy, dx))
            # Normalize near-horizontal lines to [-45, 45]
            if -45.0 <= angle <= 45.0:
                angles.append(angle)
        if angles:
            skew_angle = float(np.median(angles))

    return ImageQualityMetrics(
        blur_score=blur_score,
        skew_angle_deg=skew_angle,
        contrast_ratio=contrast_ratio,
        is_blank=is_blank,
    )


def ingest_document(
    file_path: str | Path,
    dpi: int = 300,
    max_pages: int = 10,
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
    output_dir: str | Path | None = None,
) -> tuple[list[IngestedPage], list[str]]:
    """Verify file safety, render pages to 300 DPI PNGs, hash, and score quality.

    Returns (pages, script_warnings).
    """
    path, ext, script_warnings = verify_file_safety(file_path, max_size_bytes=max_size_bytes)
    out_path = Path(output_dir) if output_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    pages: list[IngestedPage] = []

    if ext == ".pdf":
        doc = fitz.open(str(path))
        try:
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for idx in range(min(doc.page_count, max_pages)):
                page = doc.load_page(idx)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                png_bytes = pix.tobytes("png")
                sha = compute_sha256(png_bytes)
                quality = compute_image_quality(png_bytes)
                if out_path:
                    (out_path / f"{path.stem}_p{idx + 1}.png").write_bytes(png_bytes)
                pages.append(
                    IngestedPage(
                        page_number=idx + 1,
                        png_bytes=png_bytes,
                        image_sha256=sha,
                        width=pix.width,
                        height=pix.height,
                        quality=quality,
                    )
                )
        finally:
            doc.close()
    else:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            w, h = rgb.size
        sha = compute_sha256(png_bytes)
        quality = compute_image_quality(png_bytes)
        if out_path:
            (out_path / f"{path.stem}_p1.png").write_bytes(png_bytes)
        pages.append(
            IngestedPage(
                page_number=1,
                png_bytes=png_bytes,
                image_sha256=sha,
                width=w,
                height=h,
                quality=quality,
            )
        )

    return pages, script_warnings
