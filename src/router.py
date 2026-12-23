"""5-stage PatramGuard orchestrator: ingest -> injection_guard -> patram_reader -> validators -> selective recovery -> router."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from src.ingest import ingest_document
from src.injection_guard import scan_pdf_security
from src.patram_reader import BaseDocumentReader
from src.preprocess import crop_roi, preprocess_for_recovery
from src.schemas import (
    AuditRecord,
    DocumentInput,
    ExtractedInvoice,
    PatramResponse,
    SecurityReport,
    SeverityLevel,
    TrustAction,
    TrustDecision,
    ValidationResult,
)
from src.validators import validate_invoice


def _parse_invoice(parsed_json: dict[str, Any] | None) -> ExtractedInvoice | None:
    if not parsed_json:
        return None
    allowed = set(ExtractedInvoice.model_fields.keys())
    filtered = {k: v for k, v in parsed_json.items() if k in allowed}
    try:
        return ExtractedInvoice.model_validate(filtered)
    except Exception:
        return None


def _compute_confidence(resp: PatramResponse, val: ValidationResult) -> float:
    base = 0.95 if val.is_valid else 0.50
    if resp.field_logprobs:
        avg_lp = sum(resp.field_logprobs.values()) / len(resp.field_logprobs)
        # Convert logprob in [-2, 0] to [0, 1] adjustment
        prob_factor = max(0.0, min(1.0, 1.0 + avg_lp * 0.25))
        base = 0.6 * base + 0.4 * prob_factor
    return round(max(0.0, min(1.0, base)), 4)


def run_patramguard_pipeline(
    file_path: str | Path,
    doc_id: str,
    reader: BaseDocumentReader,
    prompt_version: str = "ocr3_extract_v1",
    prompt_text: str = "Extract invoice fields into strict JSON.",
    verify_prompt_version: str = "ocr3_verify_crop_v1",
    verify_prompt_text: str = "Read the exact value shown in this cropped region.",
    dpi: int = 300,
    max_side_px: int = 1280,
    auto_accept_min_score: float = 0.90,
    recovery_crop_bbox: tuple[int, int, int, int] | None = None,
) -> AuditRecord:
    """Execute the full 5-stage PatramGuard pipeline on a single document."""
    path = Path(file_path)

    # Stage 1: Ingest
    pages, script_warnings = ingest_document(path, dpi=dpi, max_pages=1)
    page0 = pages[0]
    doc_input = DocumentInput(
        doc_id=doc_id,
        file_path=str(path),
        mime_type="application/pdf" if path.suffix.lower() == ".pdf" else "image/png",
        page_count=len(pages),
        dpi=dpi,
        image_sha256=page0.image_sha256,
    )

    # Stage 2: Injection Guard
    if path.suffix.lower() == ".pdf":
        sec_report, sanitized_pngs, _ = scan_pdf_security(path, dpi=dpi, render_sanitized_png=True)
        infer_png = sanitized_pngs[0] if sanitized_pngs else page0.png_bytes
    else:
        sec_report = SecurityReport()
        infer_png = page0.png_bytes

    if script_warnings:
        sec_report = SecurityReport(
            hidden_spans=sec_report.hidden_spans,
            low_contrast_spans=sec_report.low_contrast_spans,
            micro_text_spans=sec_report.micro_text_spans,
            off_page_text_spans=sec_report.off_page_text_spans,
            injection_hits=sec_report.injection_hits + [f"pdf_script:{w}" for w in script_warnings],
            severity=SeverityLevel.CRITICAL,
        )

    # Stage 3: Patram 1.5 Pass 1
    resp = reader.read(
        png_bytes=infer_png,
        prompt_version=prompt_version,
        prompt_text=prompt_text,
        crop_box=None,
        max_side_px=max_side_px,
    )
    invoice = _parse_invoice(resp.parsed_json)

    # Stage 4: Deterministic Validators
    val_res = (
        validate_invoice(invoice, security_report=sec_report)
        if invoice is not None
        else ValidationResult(is_valid=False, schema_valid=False, errors=["Failed to parse JSON into ExtractedInvoice"])
    )

    # Stage 5: Selective OpenCV / 300-DPI Crop Recovery
    recovered = False
    reason_codes: list[str] = []
    if not val_res.is_valid and not resp.abstained and sec_report.severity not in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
        recovery_png = (
            crop_roi(infer_png, recovery_crop_bbox, pad_px=16)
            if recovery_crop_bbox is not None
            else preprocess_for_recovery(infer_png)
        )
        rec_resp = reader.read(
            png_bytes=recovery_png,
            prompt_version=verify_prompt_version,
            prompt_text=verify_prompt_text,
            crop_box=recovery_crop_bbox,
            max_side_px=max_side_px,
        )
        rec_invoice = _parse_invoice(rec_resp.parsed_json)
        if rec_invoice is not None:
            rec_val = validate_invoice(rec_invoice, security_report=sec_report)
            if rec_val.is_valid:
                invoice = rec_invoice
                val_res = rec_val
                resp = rec_resp
                recovered = True
                reason_codes.append("RECOVERY_PASSED")

    # Calibrated Decision Router with Hard Policy Guards
    score = _compute_confidence(resp, val_res)
    if sec_report.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
        decision = TrustAction.HUMAN_REVIEW
        reason_codes.append("HARD_GUARD_INJECTION")
    elif resp.abstained:
        decision = TrustAction.HUMAN_REVIEW
        reason_codes.append("HARD_GUARD_ABSTAINED")
    elif not val_res.math_consistent or not val_res.is_valid:
        decision = TrustAction.HUMAN_REVIEW
        reason_codes.append("HARD_GUARD_VALIDATION_FAILED")
    elif recovered:
        decision = TrustAction.AUTO_ACCEPT_RECOVERED
    elif score >= auto_accept_min_score:
        decision = TrustAction.AUTO_ACCEPT
        reason_codes.append("HIGH_CONFIDENCE_VERIFIED")
    else:
        decision = TrustAction.HUMAN_REVIEW
        reason_codes.append("LOW_CONFIDENCE")

    trust = TrustDecision(
        decision=decision,
        score=score,
        reason_codes=reason_codes,
        field_status={},
    )

    return AuditRecord(
        audit_id=str(uuid.uuid4()),
        document=doc_input,
        security_report=sec_report,
        patram_response=resp,
        extracted_invoice=invoice,
        validation_result=val_res,
        trust_decision=trust,
    )


def run_resumable_batch(
    manifest_items: list[dict[str, Any]],
    reader: BaseDocumentReader,
    output_jsonl: str | Path,
    prompt_version: str = "ocr3_extract_v1",
    max_docs: int | None = None,
) -> list[AuditRecord]:
    """Run resumable batch processing, skipping already-completed (doc_id, prompt_version) keys."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                completed_keys.add((rec["document"]["doc_id"], rec["patram_response"]["prompt_version"]))

    results: list[AuditRecord] = []
    processed = 0
    with out_path.open("a", encoding="utf-8") as f:
        for item in manifest_items:
            doc_id = item["doc_id"]
            if (doc_id, prompt_version) in completed_keys:
                continue
            if max_docs is not None and processed >= max_docs:
                break
            audit = run_patramguard_pipeline(
                file_path=item["file_path"],
                doc_id=doc_id,
                reader=reader,
                prompt_version=prompt_version,
            )
            f.write(audit.model_dump_json() + "\n")
            f.flush()
            results.append(audit)
            processed += 1

    return results
