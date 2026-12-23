"""Tests for src/ingest.py."""

import fitz
import numpy as np
import pytest
from PIL import Image

from src.ingest import IngestError, compute_image_quality, ingest_document, verify_file_safety


def _make_clean_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Invoice #INV-1001\nTotal: INR 1180.00", fontsize=12)
    doc.save(str(path))
    doc.close()


def test_verify_valid_pdf(tmp_path):
    pdf = tmp_path / "clean.pdf"
    _make_clean_pdf(pdf)
    p, ext, warnings = verify_file_safety(pdf)
    assert p == pdf
    assert ext == ".pdf"
    assert warnings == []


def test_verify_rejects_bad_extension(tmp_path):
    bad = tmp_path / "script.exe"
    bad.write_bytes(b"MZ...")
    with pytest.raises(IngestError, match="Unsupported extension"):
        verify_file_safety(bad)


def test_verify_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(IngestError, match="empty"):
        verify_file_safety(empty)


def test_verify_rejects_magic_mismatch(tmp_path):
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"NOT_A_PDF_HEADER")
    with pytest.raises(IngestError, match="Magic-byte"):
        verify_file_safety(fake_pdf)


def test_verify_rejects_oversized_file(tmp_path):
    pdf = tmp_path / "big.pdf"
    _make_clean_pdf(pdf)
    with pytest.raises(IngestError, match="exceeds max"):
        verify_file_safety(pdf, max_size_bytes=10)


def test_verify_detects_pdf_js_action(tmp_path):
    pdf = tmp_path / "js.pdf"
    pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /OpenAction << /S /JavaScript /JS (app.alert(1)) >> >>\nendobj\n")
    # Use a real PDF and append /JS token in metadata/stream or test raw token detection
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello")
    doc.set_metadata({"title": "/JS /OpenAction"})
    doc.save(str(pdf))
    doc.close()
    _, _, warnings = verify_file_safety(pdf)
    assert "/JS" in warnings or "/OpenAction" in warnings


def test_ingest_pdf_300dpi_and_hash(tmp_path):
    pdf = tmp_path / "inv.pdf"
    _make_clean_pdf(pdf)
    pages, warnings = ingest_document(pdf, dpi=300, output_dir=tmp_path / "out")
    assert len(pages) == 1
    assert len(pages[0].image_sha256) == 64
    assert pages[0].width > 2000  # 300 DPI letter/A4
    assert (tmp_path / "out" / "inv_p1.png").exists()


def test_ingest_png_image(tmp_path):
    img_path = tmp_path / "test.png"
    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    img.save(img_path)
    pages, warnings = ingest_document(img_path)
    assert len(pages) == 1
    assert pages[0].quality.is_blank is True


def test_image_quality_blur_detection(tmp_path):
    import cv2

    sharp = np.full((200, 200), 255, dtype=np.uint8)
    cv2.putText(sharp, "INVOICE", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    _, sharp_enc = cv2.imencode(".png", sharp)

    blurred = cv2.GaussianBlur(sharp, (15, 15), 5)
    _, blur_enc = cv2.imencode(".png", blurred)

    q_sharp = compute_image_quality(sharp_enc.tobytes())
    q_blur = compute_image_quality(blur_enc.tobytes())
    assert q_sharp.blur_score > q_blur.blur_score
    assert q_sharp.is_blank is False
