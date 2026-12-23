"""Generate openpyxl Excel Audit Workbook for PatramGuard."""

from __future__ import annotations

from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill

from src.schemas import AuditRecord, SeverityLevel, TrustAction

SEVERITY_FILLS: dict[SeverityLevel, PatternFill] = {
    SeverityLevel.NONE: PatternFill(start_color="E8F5E9", end_color="E8F5E9", fill_type="solid"),
    SeverityLevel.LOW: PatternFill(start_color="FFFDE7", end_color="FFFDE7", fill_type="solid"),
    SeverityLevel.MEDIUM: PatternFill(start_color="FFF3E0", end_color="FFF3E0", fill_type="solid"),
    SeverityLevel.HIGH: PatternFill(start_color="FFEBEE", end_color="FFEBEE", fill_type="solid"),
    SeverityLevel.CRITICAL: PatternFill(start_color="FFCDD2", end_color="FFCDD2", fill_type="solid"),
}


def generate_audit_workbook(records: list[AuditRecord], output_path: str | Path) -> Path:
    """Create an Excel Audit Workbook with Summary_KPIs, routing queues, and Security_Alerts."""
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    ws_summary = wb.create_sheet("Summary_KPIs")
    ws_auto = wb.create_sheet("Auto_Accepted")
    ws_rec = wb.create_sheet("Recovered")
    ws_human = wb.create_sheet("Human_Review_Queue")
    ws_sec = wb.create_sheet("Security_Alerts")

    headers = [
        "audit_id",
        "doc_id",
        "decision",
        "score",
        "severity",
        "reason_codes",
        "validation_errors",
        "file_path",
    ]
    for ws in (ws_auto, ws_rec, ws_human):
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True)

    sec_headers = ["audit_id", "doc_id", "severity", "injection_hits", "hidden_spans", "low_contrast_spans", "micro_text_spans"]
    ws_sec.append(sec_headers)
    for cell in ws_sec[1]:
        cell.font = Font(bold=True)

    counts = {
        TrustAction.AUTO_ACCEPT: 0,
        TrustAction.AUTO_ACCEPT_RECOVERED: 0,
        TrustAction.HUMAN_REVIEW: 0,
    }
    sec_alerts = 0

    for rec in records:
        counts[rec.trust_decision.decision] += 1
        row = [
            rec.audit_id,
            rec.document.doc_id,
            rec.trust_decision.decision.value,
            round(rec.trust_decision.score, 4),
            rec.security_report.severity.value,
            ", ".join(rec.trust_decision.reason_codes),
            "; ".join(rec.validation_result.errors),
            rec.document.file_path,
        ]
        if rec.trust_decision.decision == TrustAction.AUTO_ACCEPT:
            target_ws = ws_auto
        elif rec.trust_decision.decision == TrustAction.AUTO_ACCEPT_RECOVERED:
            target_ws = ws_rec
        else:
            target_ws = ws_human

        target_ws.append(row)
        sev_cell = target_ws.cell(row=target_ws.max_row, column=5)
        sev_cell.fill = SEVERITY_FILLS.get(rec.security_report.severity, SEVERITY_FILLS[SeverityLevel.NONE])

        if rec.security_report.severity != SeverityLevel.NONE:
            sec_alerts += 1
            ws_sec.append([
                rec.audit_id,
                rec.document.doc_id,
                rec.security_report.severity.value,
                "; ".join(rec.security_report.injection_hits),
                "; ".join(rec.security_report.hidden_spans),
                "; ".join(rec.security_report.low_contrast_spans),
                "; ".join(rec.security_report.micro_text_spans),
            ])

    ws_summary.append(["Metric", "Value"])
    ws_summary[1][0].font = Font(bold=True)
    ws_summary[1][1].font = Font(bold=True)
    ws_summary.append(["Total Documents", len(records)])
    ws_summary.append(["Auto Accepted", counts[TrustAction.AUTO_ACCEPT]])
    ws_summary.append(["Recovered", counts[TrustAction.AUTO_ACCEPT_RECOVERED]])
    ws_summary.append(["Human Review Queue", counts[TrustAction.HUMAN_REVIEW]])
    ws_summary.append(["Security Alerts", sec_alerts])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out))
    return out
