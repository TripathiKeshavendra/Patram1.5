"""Deterministic post-extraction validators: regex, RapidFuzz, GSTIN, and cross-field invariants."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from rapidfuzz import fuzz, process

from src.schemas import ExtractedInvoice, SecurityReport, SeverityLevel, ValidationResult

CANONICAL_KEYS: list[str] = [
    "invoice_number",
    "invoice_date",
    "due_date",
    "vendor_name",
    "vendor_gstin",
    "buyer_name",
    "buyer_gstin",
    "currency",
    "subtotal",
    "tax_amount",
    "cgst",
    "sgst",
    "igst",
    "discount",
    "total_amount",
]

GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


KEY_ALIASES: dict[str, str] = {
    "invoice_no": "invoice_number",
    "inv_no": "invoice_number",
    "grand_total": "total_amount",
    "net_total": "total_amount",
    "total": "total_amount",
}


def canonicalize_key(raw_key: str, threshold: int = 80) -> str:
    """Map noisy OCR/VLM key names to canonical schema keys via aliases + RapidFuzz."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw_key.strip().lower()).strip("_")
    if cleaned in KEY_ALIASES:
        return KEY_ALIASES[cleaned]
    if cleaned in CANONICAL_KEYS:
        return cleaned
    match = process.extractOne(cleaned, CANONICAL_KEYS, scorer=fuzz.WRatio)
    if match and match[1] >= threshold:
        return match[0]
    return cleaned


def normalize_currency(raw_val: str | float | int | None) -> tuple[str, float | None]:
    """Normalize currency string (INR/₹/Rs/USD) and parse numeric amount."""
    if raw_val is None:
        return "INR", None
    if isinstance(raw_val, (int, float)):
        return "INR", float(raw_val)

    s = str(raw_val).strip()
    currency = "INR"
    if "$" in s or "USD" in s.upper():
        currency = "USD"
    elif "€" in s or "EUR" in s.upper():
        currency = "EUR"
    elif "₹" in s or "RS" in s.upper() or "INR" in s.upper():
        currency = "INR"

    stripped = re.sub(r"(?i)(?:\b(?:INR|USD|EUR|RS)\b\.?|[₹$€])", "", s).strip()
    num_str = re.sub(r"[^\d.\-]", "", stripped.replace(",", ""))
    if not num_str:
        return currency, None
    try:
        return currency, float(num_str)
    except ValueError:
        return currency, None


def parse_date_iso(raw_date: str | None) -> str | None:
    """Parse common invoice date formats into ISO-8601 (YYYY-MM-DD)."""
    if not raw_date:
        return None
    s = raw_date.strip()
    # Already ISO
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()

    # DD/MM/YYYY or DD-MM-YYYY
    m = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return date(y, mo, d).isoformat()

    return None


def validate_gstin(gstin: str | None) -> bool:
    """Validate Indian GSTIN format and Mod-36 checksum."""
    if not gstin:
        return False
    g = gstin.strip().upper()
    if not GSTIN_REGEX.match(g):
        return False

    factor = 1
    total = 0
    for ch in g[:14]:
        code = _GSTIN_CHARS.index(ch)
        digit = factor * code
        factor = 2 if factor == 1 else 1
        total += (digit // 36) + (digit % 36)

    check_code = (36 - (total % 36)) % 36
    return _GSTIN_CHARS[check_code] == g[14]


def validate_invoice(
    invoice: ExtractedInvoice,
    security_report: SecurityReport | None = None,
    math_tolerance: float = 0.01,
    extra_fields: dict[str, Any] | None = None,
) -> ValidationResult:
    """Run deterministic cross-field invariants and security cross-checks."""
    errors: list[str] = []
    warnings: list[str] = []
    math_consistent = True
    gstin_valid: bool | None = None

    # 1. GSTIN check
    if invoice.vendor_gstin:
        gstin_valid = validate_gstin(invoice.vendor_gstin)
        if not gstin_valid:
            errors.append(f"Invalid vendor_gstin: {invoice.vendor_gstin}")

    # 2. Line-item math: qty * unit_price ≈ line_total
    line_sum = 0.0
    for idx, item in enumerate(invoice.line_items):
        expected_line = item.quantity * item.unit_price * (1.0 + item.tax_rate / 100.0)
        base_line = item.quantity * item.unit_price
        if abs(item.line_total - expected_line) > math_tolerance and abs(item.line_total - base_line) > math_tolerance:
            math_consistent = False
            errors.append(f"Line {idx} math mismatch: got {item.line_total}, expected {base_line:.2f} or {expected_line:.2f}")
        line_sum += item.line_total

    # 3. sum(line_items) ≈ subtotal
    if invoice.line_items and invoice.subtotal is not None:
        if abs(line_sum - invoice.subtotal) > max(math_tolerance, 1.0):
            # Could be tax-inclusive line items; warn if close, error if far
            math_consistent = False
            errors.append(f"Subtotal mismatch: sum(line_items)={line_sum:.2f} vs subtotal={invoice.subtotal:.2f}")

    # 4. subtotal + tax - discount ≈ total_amount
    extra = extra_fields or {}
    cgst = float(extra.get("cgst", 0.0) or 0.0)
    sgst = float(extra.get("sgst", 0.0) or 0.0)
    igst = float(extra.get("igst", 0.0) or 0.0)
    discount = float(extra.get("discount", 0.0) or 0.0)
    tax_val = invoice.tax_amount if invoice.tax_amount is not None else (cgst + sgst + igst)

    if invoice.subtotal is not None and invoice.total_amount is not None:
        expected_total = invoice.subtotal + tax_val - discount
        if abs(expected_total - invoice.total_amount) > math_tolerance:
            math_consistent = False
            errors.append(
                f"Grand total mismatch: {invoice.subtotal:.2f} + {tax_val:.2f} - {discount:.2f} = {expected_total:.2f} != {invoice.total_amount:.2f}"
            )

    # 5. Date ordering: invoice_date <= due_date
    due_date_str = extra.get("due_date")
    if invoice.invoice_date and due_date_str:
        inv_iso = parse_date_iso(invoice.invoice_date)
        due_iso = parse_date_iso(str(due_date_str))
        if inv_iso and due_iso and inv_iso > due_iso:
            errors.append(f"invoice_date ({inv_iso}) is after due_date ({due_iso})")

    # 6. Injection cross-check
    if security_report and security_report.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
        errors.append(f"Security alert ({security_report.severity.value}): potential prompt injection")

    return ValidationResult(
        is_valid=len(errors) == 0,
        math_consistent=math_consistent,
        schema_valid=True,
        gstin_valid=gstin_valid,
        errors=errors,
        warnings=warnings,
    )
