"""Strict Pydantic v2 schemas for PatramGuard (Zero Silent Errors)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model forbidding extra fields."""

    model_config = ConfigDict(extra="forbid")


class SeverityLevel(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TrustAction(str, Enum):
    AUTO_ACCEPT = "AUTO_ACCEPT"
    AUTO_ACCEPT_RECOVERED = "AUTO_ACCEPT_RECOVERED"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class DocumentInput(StrictModel):
    """Input document metadata and source reference."""

    doc_id: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    mime_type: str = Field(default="application/pdf")
    page_count: int = Field(default=1, ge=1)
    dpi: int = Field(default=300, ge=72, le=1200)
    image_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")


class SecurityReport(StrictModel):
    """Pre-inference document security & adversarial sanitization report."""

    hidden_spans: list[str] = Field(default_factory=list)
    low_contrast_spans: list[str] = Field(default_factory=list)
    micro_text_spans: list[str] = Field(default_factory=list)
    off_page_text_spans: list[str] = Field(default_factory=list)
    injection_hits: list[str] = Field(default_factory=list)
    severity: SeverityLevel = Field(default=SeverityLevel.NONE)


class LineItem(StrictModel):
    """Single invoice line item."""

    description: str = Field(..., min_length=1)
    quantity: float = Field(..., ge=0)
    unit_price: float = Field(..., ge=0)
    tax_rate: float = Field(default=0.0, ge=0, le=100)
    line_total: float = Field(..., ge=0)


class ExtractedInvoice(StrictModel):
    """Structured invoice fields extracted by Patram."""

    invoice_number: str | None = None
    invoice_date: str | None = None
    vendor_name: str | None = None
    vendor_gstin: str | None = None
    buyer_name: str | None = None
    buyer_gstin: str | None = None
    currency: str = Field(default="INR")
    subtotal: float | None = Field(default=None, ge=0)
    tax_amount: float | None = Field(default=None, ge=0)
    total_amount: float | None = Field(default=None, ge=0)
    line_items: list[LineItem] = Field(default_factory=list)


class PatramResponse(StrictModel):
    """Raw and parsed output from Patram 1.5 inference."""

    raw_text: str
    parsed_json: dict[str, Any] | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    field_logprobs: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = Field(..., ge=0)
    model_id: str = Field(..., min_length=1)
    prompt_version: str = Field(..., min_length=1)
    image_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")


class ValidationResult(StrictModel):
    """Deterministic post-extraction validation outcome."""

    is_valid: bool
    math_consistent: bool = True
    schema_valid: bool = True
    gstin_valid: bool | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TrustDecision(StrictModel):
    """Final routing decision for Zero Silent Errors."""

    decision: TrustAction
    score: float = Field(..., ge=0.0, le=1.0)
    reason_codes: list[str] = Field(default_factory=list)
    field_status: dict[str, Literal["VERIFIED", "RECOVERED", "FLAGGED", "ABSTAINED"]] = Field(
        default_factory=dict
    )


class AuditRecord(StrictModel):
    """Immutable end-to-end audit trail record."""

    audit_id: str = Field(..., min_length=1)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    document: DocumentInput
    security_report: SecurityReport
    patram_response: PatramResponse
    extracted_invoice: ExtractedInvoice | None = None
    validation_result: ValidationResult
    trust_decision: TrustDecision
