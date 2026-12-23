"""Tests for src/validators.py and src/crnn_crosscheck.py."""

import pytest

from src.crnn_crosscheck import CRNNCrossChecker
from src.schemas import ExtractedInvoice, LineItem, SecurityReport, SeverityLevel
from src.validators import (
    canonicalize_key,
    normalize_currency,
    parse_date_iso,
    validate_gstin,
    validate_invoice,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Invoice No", "invoice_number"),
        ("Inv No", "invoice_number"),
        ("Vendor GSTIN", "vendor_gstin"),
        ("Grand Total", "total_amount"),
        ("Net Total", "total_amount"),
        ("Sub Total", "subtotal"),
        ("Tax Amount", "tax_amount"),
    ],
)
def test_canonicalize_key(raw, expected):
    assert canonicalize_key(raw) == expected


@pytest.mark.parametrize(
    "raw,cur,val",
    [
        ("₹ 1,180.50", "INR", 1180.50),
        ("Rs. 500", "INR", 500.0),
        ("$ 99.95", "USD", 99.95),
        ("USD 250", "USD", 250.0),
        (None, "INR", None),
    ],
)
def test_normalize_currency(raw, cur, val):
    c, v = normalize_currency(raw)
    assert c == cur
    assert v == val


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-12-22", "2026-12-22"),
        ("22/12/2026", "2026-12-22"),
        ("22-12-2026", "2026-12-22"),
        ("invalid", None),
    ],
)
def test_parse_date_iso(raw, expected):
    assert parse_date_iso(raw) == expected


def test_validate_gstin_valid_and_invalid():
    # Valid checksum example: 27AAPFU0939F1ZV
    assert validate_gstin("27AAPFU0939F1ZV") is True
    assert validate_gstin("27AAPFU0939F1Z0") is False
    assert validate_gstin("BADGSTIN") is False
    assert validate_gstin(None) is False


def test_validate_invoice_valid_math():
    inv = ExtractedInvoice(
        invoice_number="INV-1",
        invoice_date="2026-12-01",
        vendor_gstin="27AAPFU0939F1ZV",
        subtotal=1000.0,
        tax_amount=180.0,
        total_amount=1180.0,
        line_items=[
            LineItem(description="Service", quantity=2, unit_price=500.0, tax_rate=0.0, line_total=1000.0)
        ],
    )
    res = validate_invoice(inv, extra_fields={"due_date": "2026-12-31"})
    assert res.is_valid is True
    assert res.math_consistent is True
    assert res.gstin_valid is True


def test_validate_invoice_broken_gst_math():
    inv = ExtractedInvoice(
        invoice_number="INV-2",
        vendor_gstin="27AAPFU0939F1Z0",  # bad checksum
        subtotal=1000.0,
        tax_amount=180.0,
        total_amount=1500.0,  # broken math
    )
    res = validate_invoice(inv)
    assert res.is_valid is False
    assert res.math_consistent is False
    assert res.gstin_valid is False
    assert len(res.errors) >= 2


def test_validate_invoice_date_order_and_security():
    inv = ExtractedInvoice(invoice_date="2026-12-31", subtotal=100.0, tax_amount=0.0, total_amount=100.0)
    sec = SecurityReport(severity=SeverityLevel.CRITICAL, injection_hits=["ignore_instructions:x"])
    res = validate_invoice(inv, security_report=sec, extra_fields={"due_date": "2026-12-01"})
    assert res.is_valid is False
    assert any("due_date" in e for e in res.errors)
    assert any("Security alert" in e for e in res.errors)


def test_crnn_crosscheck_degrades_cleanly():
    checker = CRNNCrossChecker(checkpoint_path=None)
    assert checker.available is False
    res = checker.predict_crop(b"fake_png")
    assert res.available is False
    assert res.text is None
