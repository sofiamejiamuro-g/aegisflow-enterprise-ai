"""Pydantic v2 data contracts for Module 2 (`core-ops-mcp` legacy banking service).

Every read and write operation touching customer accounts, invoices, or refunds
passes through these strictly validated schemas before reaching SQLite or returning
to an AI agent (Google ADK or CX Agent Studio):

1. Multi-Tenant Isolation: Every account, transaction, and refund carries a mandatory
   `tenant_id`, mirroring Module 1's Zero-Trust design so cross-tenant reads or writes
   fail deterministically.
2. Idempotent Money Movement: `RefundRequest` enforces a mandatory `idempotency_key`
   so network retries after transient 429/503 faults never double-refund a customer.
3. Deterministic Policy Enforcement: Numeric risk scores (`internal_risk_score`) and
   positive dollar amounts (`amount_usd > 0`) allow hard Python guardrails (HITL > $500
   and IRS >= 780 manual freeze) rather than relying on LLM prompt compliance alone.
"""

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# DOMAIN CONSTANTS & CLOSED TYPE ALIASES
# ---------------------------------------------------------------------------

# Standard Tenant A auto-refund cap from MX-POL-01 / BR-POL-02 / US-POL-03.
AUTO_REFUND_LIMIT_USD: float = 500.0

# Internal Risk Score (IRS) freeze threshold from INT-UW-04 (IRS >= 780 -> $0 Manual Freeze).
HIGH_RISK_IRS_THRESHOLD: int = 780

Country = Literal["MX", "BR", "US"]
AccountTier = Literal["standard", "vip"]
Currency = Literal["USD", "MXN", "BRL"]
TransactionStatus = Literal["POSTED", "REFUNDED", "DISPUTED"]
RefundStatus = Literal[
    "EXECUTED",
    "PENDING_HITL_APPROVAL",
    "BLOCKED_HIGH_RISK",
    "REJECTED",
]


# ---------------------------------------------------------------------------
# 1. CUSTOMER ACCOUNT CONTRACT
# ---------------------------------------------------------------------------
class Account(BaseModel):
    """Customer bank profile scoped strictly to one tenant."""

    account_id: str = Field(..., min_length=1, description="Unique bank account ID (e.g., ACC-MX-1001)")
    tenant_id: str = Field(..., min_length=1, description="Owning tenant boundary (e.g., tenant_a)")
    customer_name: str = Field(..., min_length=1, description="Synthetic zero-PII account holder name")
    country: Country = Field(..., description="Operating country determining regional policy (MX, BR, US)")
    tier: AccountTier = Field(default="standard", description="Service tier (standard or vip)")
    internal_risk_score: int = Field(
        ...,
        ge=0,
        le=1000,
        description="Underwriting Internal Risk Score (0-1000); >= 780 triggers INT-UW-04 manual freeze",
    )

    def is_high_risk(self) -> bool:
        """Return True when the account exceeds INT-UW-04's manual-freeze threshold."""
        return self.internal_risk_score >= HIGH_RISK_IRS_THRESHOLD


# ---------------------------------------------------------------------------
# 2. TRANSACTION / INVOICE CHARGE CONTRACT
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    """One posted, disputed, or refunded ledger entry on a customer's statement."""

    transaction_id: str = Field(..., min_length=1, description="Unique ledger ID (e.g., TX-MX-4821-1)")
    account_id: str = Field(..., min_length=1, description="Parent bank account ID")
    tenant_id: str = Field(..., min_length=1, description="Owning tenant boundary")
    invoice_number: str = Field(..., min_length=1, description="Invoice reference (e.g., INV-4821)")
    merchant: str = Field(..., min_length=1, description="Merchant or fee description")
    amount_usd: float = Field(..., gt=0.0, description="Charge amount normalized to USD (strictly > 0)")
    currency: Currency = Field(default="USD", description="Original billing currency")
    status: TransactionStatus = Field(default="POSTED", description="Current ledger status")
    created_at: str = Field(..., min_length=1, description="ISO-8601 UTC timestamp of the charge")


# ---------------------------------------------------------------------------
# 3. DETERMINISTIC DUPLICATE-CHARGE VERIFICATION CONTRACT
# ---------------------------------------------------------------------------
class DuplicateCheckResult(BaseModel):
    """Deterministic SQL verification of whether an invoice was billed more than once."""

    account_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    invoice_number: str = Field(..., min_length=1)
    is_duplicate: bool = Field(..., description="True when 2+ POSTED charges share invoice & amount")
    matching_transaction_ids: list[str] = Field(
        default_factory=list,
        description="Ordered transaction IDs matching this invoice",
    )
    duplicate_amount_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Refundable duplicate charge amount in USD (0.0 if no duplicate exists)",
    )
    explanation: str = Field(..., min_length=1, description="Human-readable SQL verification summary")


# ---------------------------------------------------------------------------
# 4. IDEMPOTENT REFUND REQUEST CONTRACT (WRITE OPERATION)
# ---------------------------------------------------------------------------
class RefundRequest(BaseModel):
    """Strictly validated money-movement payload submitted to `issue_refund`.

    `idempotency_key` is mandatory so transient network retries (HTTP 429/503/timeouts)
    never issue a second refund for the same dispute.
    """

    tenant_id: str = Field(..., min_length=1, description="Caller tenant boundary")
    account_id: str = Field(..., min_length=1, description="Target bank account ID")
    transaction_id: str = Field(..., min_length=1, description="Transaction being refunded")
    amount_usd: float = Field(..., gt=0.0, description="Refund amount in USD (strictly > 0)")
    policy_code: str = Field(..., min_length=1, description="Cited policy code (e.g., MX-402-A)")
    reason: str = Field(..., min_length=3, description="Audit-trail reason for the refund")
    idempotency_key: str = Field(
        ...,
        min_length=4,
        description="Unique caller-generated key preventing duplicate refunds on retries",
    )
    approved_by: str | None = Field(
        default=None,
        description="Human supervisor ID required before executing refunds > $500 USD",
    )

    def requires_hitl(self, threshold_usd: float = AUTO_REFUND_LIMIT_USD) -> bool:
        """Return True when the refund exceeds the auto-cap and lacks human approval."""
        return self.amount_usd > threshold_usd and not self.approved_by


# ---------------------------------------------------------------------------
# 5. BANK REFUND RECEIPT CONTRACT
# ---------------------------------------------------------------------------
class RefundReceipt(BaseModel):
    """Official ledger receipt returned by `issue_refund` (safe for audit logs & A2A/MCP)."""

    refund_id: str = Field(..., min_length=1, description="Ledger refund ID (or 'NONE' if blocked/pending)")
    idempotency_key: str = Field(..., min_length=4)
    tenant_id: str = Field(..., min_length=1)
    account_id: str = Field(..., min_length=1)
    transaction_id: str = Field(..., min_length=1)
    amount_usd: float = Field(..., ge=0.0)
    status: RefundStatus = Field(..., description="Deterministic outcome of the refund attempt")
    replayed: bool = Field(
        default=False,
        description="True when idempotency_key matched an existing receipt (no duplicate payout)",
    )
    approved_by: str | None = Field(default=None)
    created_at: str = Field(..., min_length=1, description="ISO-8601 UTC timestamp")
    message: str = Field(..., min_length=1, description="Human-readable outcome explanation")
