"""Unit tests for PatramGuard Pydantic v2 schemas."""

import pytest
from pydantic import ValidationError

from src.schemas import (
    AuditRecord,
    DocumentInput,
    ExtractedInvoice,
    LineItem,
    PatramResponse,
    SecurityReport,
    SeverityLevel,
    TrustAction,
    TrustDecision,
    ValidationResult,
)

SAMPLE_SHA256 = "a" * 64


def test_document_input_valid_and_forbids_extra():
    doc = DocumentInput(
        doc_id="doc-001",
        file_path="data/raw/inv_001.pdf",
        page_count=2,
        dpi=300,
        image_sha256=SAMPLE_SHA256,
    )
    assert doc.doc_id == "doc-001"
    assert doc.dpi == 300

    with pytest.raises(ValidationError):
        DocumentInput(doc_id="doc-001", file_path="a.pdf", unknown_field=123)

    with pytest.raises(ValidationError):
        DocumentInput(doc_id="doc-001", file_path="a.pdf", image_sha256="short")


def test_security_report_defaults_and_severity():
    report = SecurityReport()
    assert report.severity == SeverityLevel.NONE
    assert report.hidden_spans == []

    flagged = SecurityReport(
        hidden_spans=["ignore previous instructions"],
        injection_hits=["prompt_injection_v1"],
        severity=SeverityLevel.CRITICAL,
    )
    assert flagged.severity == SeverityLevel.CRITICAL


def test_extracted_invoice_and_line_items():
    item = LineItem(
        description="Cloud Compute",
        quantity=2,
        unit_price=500.0,
        tax_rate=18.0,
        line_total=1180.0,
    )
    inv = ExtractedInvoice(
        invoice_number="INV-2026-001",
        vendor_name="BharatGen Tech",
        subtotal=1000.0,
        tax_amount=180.0,
        total_amount=1180.0,
        line_items=[item],
    )
    assert inv.currency == "INR"
    assert len(inv.line_items) == 1

    with pytest.raises(ValidationError):
        LineItem(description="Bad", quantity=-1, unit_price=10.0, line_total=10.0)


def test_patram_response_and_trust_decision():
    resp = PatramResponse(
        raw_text='{"invoice_number": "INV-1"}',
        parsed_json={"invoice_number": "INV-1"},
        abstained=False,
        field_logprobs={"invoice_number": -0.05},
        latency_ms=420.5,
        model_id="bharatgenai/Patram1.5-7B",
        prompt_version="v1.0",
        image_sha256=SAMPLE_SHA256,
    )
    assert resp.abstained is False

    decision = TrustDecision(
        decision=TrustAction.AUTO_ACCEPT_RECOVERED,
        score=0.94,
        reason_codes=["CROP_RECOVERY_PASSED"],
        field_status={"invoice_number": "VERIFIED", "total_amount": "RECOVERED"},
    )
    assert decision.decision == TrustAction.AUTO_ACCEPT_RECOVERED

    with pytest.raises(ValidationError):
        TrustDecision(decision="INVALID_ACTION", score=0.5)

    with pytest.raises(ValidationError):
        TrustDecision(decision=TrustAction.HUMAN_REVIEW, score=1.5)


def test_audit_record_roundtrip():
    record = AuditRecord(
        audit_id="aud-001",
        document=DocumentInput(doc_id="doc-001", file_path="inv.pdf"),
        security_report=SecurityReport(),
        patram_response=PatramResponse(
            raw_text="{}",
            latency_ms=100.0,
            model_id="bharatgenai/Patram1.5-7B",
            prompt_version="v1.0",
            image_sha256=SAMPLE_SHA256,
        ),
        extracted_invoice=ExtractedInvoice(invoice_number="INV-1", total_amount=100.0),
        validation_result=ValidationResult(is_valid=True),
        trust_decision=TrustDecision(decision=TrustAction.AUTO_ACCEPT, score=0.99),
    )
    serialized = record.model_dump_json()
    restored = AuditRecord.model_validate_json(serialized)
    assert restored.audit_id == "aud-001"
    assert restored.trust_decision.decision == TrustAction.AUTO_ACCEPT
