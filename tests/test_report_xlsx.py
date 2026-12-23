"""Tests for src/report_xlsx.py."""

import openpyxl

from src.report_xlsx import generate_audit_workbook
from src.schemas import (
    AuditRecord,
    DocumentInput,
    PatramResponse,
    SecurityReport,
    SeverityLevel,
    TrustAction,
    TrustDecision,
    ValidationResult,
)

SHA = "b" * 64


def _make_record(audit_id: str, action: TrustAction, severity: SeverityLevel) -> AuditRecord:
    return AuditRecord(
        audit_id=audit_id,
        document=DocumentInput(doc_id=f"doc-{audit_id}", file_path=f"{audit_id}.pdf"),
        security_report=SecurityReport(severity=severity, injection_hits=["hit"] if severity != SeverityLevel.NONE else []),
        patram_response=PatramResponse(
            raw_text="{}",
            latency_ms=50.0,
            model_id="Patram1.5-7B",
            prompt_version="v1",
            image_sha256=SHA,
        ),
        validation_result=ValidationResult(is_valid=(action != TrustAction.HUMAN_REVIEW)),
        trust_decision=TrustDecision(decision=action, score=0.95),
    )


def test_generate_audit_workbook_sheets_and_counts(tmp_path):
    records = [
        _make_record("1", TrustAction.AUTO_ACCEPT, SeverityLevel.NONE),
        _make_record("2", TrustAction.AUTO_ACCEPT_RECOVERED, SeverityLevel.LOW),
        _make_record("3", TrustAction.HUMAN_REVIEW, SeverityLevel.CRITICAL),
    ]
    out_xlsx = tmp_path / "audit.xlsx"
    generate_audit_workbook(records, out_xlsx)
    assert out_xlsx.exists()

    wb = openpyxl.load_workbook(out_xlsx)
    assert set(wb.sheetnames) == {
        "Summary_KPIs",
        "Auto_Accepted",
        "Recovered",
        "Human_Review_Queue",
        "Security_Alerts",
    }
    assert wb["Auto_Accepted"].max_row == 2
    assert wb["Recovered"].max_row == 2
    assert wb["Human_Review_Queue"].max_row == 2
    assert wb["Security_Alerts"].max_row == 3  # 2 alerts + header
