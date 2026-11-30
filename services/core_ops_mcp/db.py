"""SQLite-backed simulated legacy banking ledger for `core-ops-mcp`.

Provides a zero-cost, deterministic enterprise banking backend with:
1. Strict Multi-Tenant SQL Scoping: Every query requires `tenant_id`, isolating
   `tenant_a` and `tenant_b` accounts and transactions at the storage layer.
2. Database-Enforced Idempotency: `refunds.idempotency_key` carries a SQL `UNIQUE`
   constraint so retried `issue_refund` calls return the original receipt with
   `replayed=True` and never issue duplicate payouts.
3. Deterministic Policy Enforcement: Enforces `INT-UW-04` (IRS >= 780 manual freeze)
   and HITL thresholds ($500 standard; $1,200 Horizon VIP `B-999`) directly in code.
4. Optional Fault Injection (OFF by default): Can simulate transient legacy HTTP 429 /
   503 outages so resilience tests prove backoff, jitter, and idempotent retry recovery.
"""

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from services.core_ops_mcp.models import (
    AUTO_REFUND_LIMIT_USD,
    Account,
    DuplicateCheckResult,
    RefundReceipt,
    RefundRequest,
    Transaction,
)

DEFAULT_DB_PATH = Path("data/core_ops/ledger.db")

# Horizon Bank VIP (`TENANT-B-06` policy `B-999`) automatic refund cap.
TENANT_B_VIP_LIMIT_USD: float = 1200.0


class TransientBankingError(RuntimeError):
    """Retryable upstream error simulating flaky legacy banking APIs (HTTP 429 / 503)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Legacy banking API HTTP {status_code}: {message}")
        self.status_code = status_code


def _utc_now_iso() -> str:
    """Return a clean UTC ISO-8601 timestamp string."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _auto_refund_limit_for(account: Account) -> float:
    """Return the policy-backed auto-refund threshold for an account."""
    if account.tenant_id == "tenant_b" and account.tier == "vip":
        return TENANT_B_VIP_LIMIT_USD
    return AUTO_REFUND_LIMIT_USD


class CoreOpsDatabase:
    """Thread-safe SQLite banking ledger with Zero-Trust tenant isolation & idempotency."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        # Transient fault injector state (disabled by default; enabled only in resilience tests)
        self._remaining_faults: int = 0
        self._fault_status_code: int = 503

        # Lock serializes access across AnyIO/FastMCP worker threads for shared SQLite connections
        self._lock = threading.Lock()

        # Keep a single persistent connection when using `:memory:` so tables stay alive
        self._memory_conn: sqlite3.Connection | None = (
            self._open_connection() if self.db_path == ":memory:" else None
        )
        self._init_schema_and_seed()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Thread-safe SQLite connection context manager across async worker threads."""
        with self._lock:
            if self._memory_conn is not None:
                yield self._memory_conn
            else:
                conn = self._open_connection()
                try:
                    yield conn
                finally:
                    conn.close()

    def inject_transient_faults(self, count: int, status_code: int = 503) -> None:
        """Configure the next `count` ledger operations to fail with HTTP 429 or 503."""
        if count < 0:
            raise ValueError("count must be >= 0")
        if status_code not in (429, 503, 504):
            raise ValueError("status_code must be a transient HTTP code (429, 503, or 504)")
        self._remaining_faults = count
        self._fault_status_code = status_code

    def _maybe_raise_fault(self) -> None:
        """Consume one injected transient fault if fault-injection mode is active."""
        if self._remaining_faults > 0:
            self._remaining_faults -= 1
            reason = (
                "Rate limit exceeded" if self._fault_status_code == 429 else "Core ledger temporarily unavailable"
            )
            raise TransientBankingError(self._fault_status_code, reason)

    def _init_schema_and_seed(self) -> None:
        """Create the 3 banking tables and idempotently seed zero-PII ES/PT/EN scenarios."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    country TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    internal_risk_score INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    invoice_number TEXT NOT NULL,
                    merchant TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    tenant_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    transaction_id TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    status TEXT NOT NULL,
                    approved_by TEXT,
                    created_at TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                """
            )

            with conn:
                # Seed 5 zero-PII accounts aligning 1:1 with Module 1's 6 policy PDFs
                seed_accounts = [
                    ("ACC-MX-1001", "tenant_a", "Valeria Morales", "MX", "standard", 210),
                    ("ACC-BR-2001", "tenant_a", "Lucas Ferreira", "BR", "standard", 340),
                    ("ACC-US-3001", "tenant_a", "Jordan Carter", "US", "standard", 180),
                    ("ACC-MX-9999", "tenant_a", "Diego Navarro", "MX", "standard", 820),
                    ("ACC-TB-5001", "tenant_b", "Elena Brooks", "US", "vip", 150),
                ]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO accounts
                        (account_id, tenant_id, customer_name, country, tier, internal_risk_score)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    seed_accounts,
                )

                seed_transactions = [
                    # MX duplicate $180 charge -> eligible for auto-refund under MX-402-A (<= $500)
                    (
                        "TX-MX-4821-1",
                        "ACC-MX-1001",
                        "tenant_a",
                        "INV-4821",
                        "CloudPay MX Subscriptions",
                        180.0,
                        "USD",
                        "POSTED",
                        "2026-11-20T14:10:00Z",
                    ),
                    (
                        "TX-MX-4821-2",
                        "ACC-MX-1001",
                        "tenant_a",
                        "INV-4821",
                        "CloudPay MX Subscriptions",
                        180.0,
                        "USD",
                        "POSTED",
                        "2026-11-20T14:11:02Z",
                    ),
                    # BR high-value $750 dispute -> pauses for HITL under BR-310-H (> $500)
                    (
                        "TX-BR-9012-1",
                        "ACC-BR-2001",
                        "tenant_a",
                        "INV-9012",
                        "Banco Global Cross-Border Fee",
                        750.0,
                        "USD",
                        "DISPUTED",
                        "2026-11-21T09:30:00Z",
                    ),
                    # US delayed wire $120 credit -> eligible under SLA-402-T1 (<= $500)
                    (
                        "TX-US-3305-1",
                        "ACC-US-3001",
                        "tenant_a",
                        "INV-3305",
                        "Priority International Wire Fee",
                        120.0,
                        "USD",
                        "POSTED",
                        "2026-11-22T16:45:00Z",
                    ),
                    # MX high-risk IRS=820 ($250) -> BLOCKED_HIGH_RISK under INT-UW-04 (>= 780)
                    (
                        "TX-MX-7700-1",
                        "ACC-MX-9999",
                        "tenant_a",
                        "INV-7700",
                        "Express Merchant Settlement",
                        250.0,
                        "USD",
                        "POSTED",
                        "2026-11-23T11:05:00Z",
                    ),
                    # Tenant B VIP duplicate $950 -> isolated to tenant_b; under B-999 ($1,200 cap)
                    (
                        "TX-TB-8801-1",
                        "ACC-TB-5001",
                        "tenant_b",
                        "INV-8801",
                        "Horizon Treasury Wire",
                        950.0,
                        "USD",
                        "POSTED",
                        "2026-11-24T08:15:00Z",
                    ),
                    (
                        "TX-TB-8801-2",
                        "ACC-TB-5001",
                        "tenant_b",
                        "INV-8801",
                        "Horizon Treasury Wire",
                        950.0,
                        "USD",
                        "POSTED",
                        "2026-11-24T08:15:40Z",
                    ),
                ]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO transactions
                        (transaction_id, account_id, tenant_id, invoice_number, merchant,
                         amount_usd, currency, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    seed_transactions,
                )


    # -----------------------------------------------------------------------
    # READ OPERATIONS (All Strictly Scoped by `tenant_id`)
    # -----------------------------------------------------------------------
    def get_account(self, account_id: str, tenant_id: str) -> Account | None:
        """Fetch an account ONLY if it belongs to `tenant_id` (returns None otherwise)."""
        self._maybe_raise_fault()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ? AND tenant_id = ?",
                (account_id, tenant_id),
            ).fetchone()
            return Account.model_validate(dict(row)) if row else None


    def list_transactions(self, account_id: str, tenant_id: str) -> list[Transaction]:
        """List all statement transactions for `(account_id, tenant_id)`."""
        self._maybe_raise_fault()
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM transactions
                WHERE account_id = ? AND tenant_id = ?
                ORDER BY created_at ASC
                """,
                (account_id, tenant_id),
            ).fetchall()
            return [Transaction.model_validate(dict(r)) for r in rows]


    def verify_duplicate_charge(
        self,
        account_id: str,
        tenant_id: str,
        invoice_number: str,
    ) -> DuplicateCheckResult:
        """Deterministically verify in SQL whether an invoice was billed twice for the same amount."""
        self._maybe_raise_fault()
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT transaction_id, amount_usd FROM transactions
                WHERE account_id = ? AND tenant_id = ? AND invoice_number = ? AND status = 'POSTED'
                ORDER BY created_at ASC
                """,
                (account_id, tenant_id, invoice_number),
            ).fetchall()

            # Group POSTED charges by rounded dollar amount to detect identical double-bills
            by_amount: dict[float, list[str]] = {}
            for row in rows:
                amt = round(float(row["amount_usd"]), 2)
                by_amount.setdefault(amt, []).append(str(row["transaction_id"]))

            for amt, tx_ids in by_amount.items():
                if len(tx_ids) >= 2:
                    return DuplicateCheckResult(
                        account_id=account_id,
                        tenant_id=tenant_id,
                        invoice_number=invoice_number,
                        is_duplicate=True,
                        matching_transaction_ids=tx_ids,
                        duplicate_amount_usd=amt,
                        explanation=(
                            f"Confirmed duplicate billing: {len(tx_ids)} POSTED charges of "
                            f"${amt:.2f} USD found on invoice {invoice_number} ({', '.join(tx_ids)})."
                        ),
                    )

            found_ids = [str(r["transaction_id"]) for r in rows]
            return DuplicateCheckResult(
                account_id=account_id,
                tenant_id=tenant_id,
                invoice_number=invoice_number,
                is_duplicate=False,
                matching_transaction_ids=found_ids,
                duplicate_amount_usd=0.0,
                explanation=(
                    f"No duplicate POSTED charges detected for invoice {invoice_number} "
                    f"(matched {len(found_ids)} active charge(s))."
                ),
            )


    # -----------------------------------------------------------------------
    # WRITE OPERATION (Idempotent, Tenant-Scoped, Policy-Guarded Refund)
    # -----------------------------------------------------------------------
    def issue_refund(self, request: RefundRequest) -> RefundReceipt:
        """Execute a governed, idempotent refund against the banking ledger."""
        self._maybe_raise_fault()
        now = _utc_now_iso()

        with self._connection() as conn:
            # 1. IDEMPOTENCY CHECK FIRST: Return cached receipt without moving money twice!
            existing = conn.execute(
                "SELECT * FROM refunds WHERE idempotency_key = ?",
                (request.idempotency_key,),
            ).fetchone()
            if existing:
                # Zero-Trust guard: never leak another tenant's receipt if keys collide
                if str(existing["tenant_id"]) != request.tenant_id:
                    return RefundReceipt(
                        refund_id="NONE",
                        idempotency_key=request.idempotency_key,
                        tenant_id=request.tenant_id,
                        account_id=request.account_id,
                        transaction_id=request.transaction_id,
                        amount_usd=0.0,
                        status="REJECTED",
                        replayed=False,
                        created_at=now,
                        message="Idempotency key is not valid for caller tenant scope.",
                    )
                return RefundReceipt(
                    refund_id=str(existing["refund_id"]),
                    idempotency_key=str(existing["idempotency_key"]),
                    tenant_id=str(existing["tenant_id"]),
                    account_id=str(existing["account_id"]),
                    transaction_id=str(existing["transaction_id"]),
                    amount_usd=float(existing["amount_usd"]),
                    status=existing["status"],
                    replayed=True,
                    approved_by=existing["approved_by"],
                    created_at=str(existing["created_at"]),
                    message=f"Idempotent replay: {existing['message']}",
                )

            # 2. TENANT-SCOPED ACCOUNT & TRANSACTION VERIFICATION
            acct_row = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ? AND tenant_id = ?",
                (request.account_id, request.tenant_id),
            ).fetchone()
            if not acct_row:
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=0.0,
                    status="REJECTED",
                    created_at=now,
                    message="Authorized account not found for caller tenant scope.",
                )
            account = Account.model_validate(dict(acct_row))

            tx_row = conn.execute(
                """
                SELECT * FROM transactions
                WHERE transaction_id = ? AND account_id = ? AND tenant_id = ?
                """,
                (request.transaction_id, request.account_id, request.tenant_id),
            ).fetchone()
            if not tx_row:
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=0.0,
                    status="REJECTED",
                    created_at=now,
                    message="Transaction not found for account and tenant scope.",
                )
            tx = Transaction.model_validate(dict(tx_row))

            if tx.status == "REFUNDED":
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=0.0,
                    status="REJECTED",
                    created_at=now,
                    message=f"Transaction {tx.transaction_id} has already been refunded.",
                )

            if request.amount_usd > tx.amount_usd:
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=0.0,
                    status="REJECTED",
                    created_at=now,
                    message=(
                        f"Requested refund (${request.amount_usd:.2f}) exceeds posted "
                        f"transaction amount (${tx.amount_usd:.2f})."
                    ),
                )

            # 3. DETERMINISTIC UNDERWRITING FREEZE (INT-UW-04: IRS >= 780 -> $0 Manual Freeze)
            if account.is_high_risk() and not request.approved_by:
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=0.0,
                    status="BLOCKED_HIGH_RISK",
                    created_at=now,
                    message=(
                        f"Blocked under INT-UW-04: Account Internal Risk Score "
                        f"({account.internal_risk_score}) >= 780 requires manual underwriter override."
                    ),
                )

            # 4. DETERMINISTIC HITL THRESHOLD CHECK (> $500 standard; > $1,200 Tenant B VIP)
            auto_limit = _auto_refund_limit_for(account)
            if request.requires_hitl(threshold_usd=auto_limit):
                return RefundReceipt(
                    refund_id="NONE",
                    idempotency_key=request.idempotency_key,
                    tenant_id=request.tenant_id,
                    account_id=request.account_id,
                    transaction_id=request.transaction_id,
                    amount_usd=request.amount_usd,
                    status="PENDING_HITL_APPROVAL",
                    created_at=now,
                    message=(
                        f"Refund of ${request.amount_usd:.2f} USD exceeds automatic cap "
                        f"(${auto_limit:.2f} USD). Human supervisor approval required."
                    ),
                )

            # 5. ATOMIC LEDGER COMMIT (Protected by UNIQUE(idempotency_key))
            refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
            msg = (
                f"Refund of ${request.amount_usd:.2f} USD executed for {request.transaction_id} "
                f"under policy {request.policy_code}."
            )
            if request.approved_by:
                msg += f" Approved by {request.approved_by}."

            with conn:
                conn.execute(
                    """
                    INSERT INTO refunds
                        (refund_id, idempotency_key, tenant_id, account_id, transaction_id,
                         amount_usd, status, approved_by, created_at, message)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        refund_id,
                        request.idempotency_key,
                        request.tenant_id,
                        request.account_id,
                        request.transaction_id,
                        request.amount_usd,
                        "EXECUTED",
                        request.approved_by,
                        now,
                        msg,
                    ),
                )
                conn.execute(
                    "UPDATE transactions SET status = 'REFUNDED' WHERE transaction_id = ?",
                    (request.transaction_id,),
                )

            return RefundReceipt(
                refund_id=refund_id,
                idempotency_key=request.idempotency_key,
                tenant_id=request.tenant_id,
                account_id=request.account_id,
                transaction_id=request.transaction_id,
                amount_usd=request.amount_usd,
                status="EXECUTED",
                replayed=False,
                approved_by=request.approved_by,
                created_at=now,
                message=msg,
            )


    def list_refunds(self, tenant_id: str) -> list[RefundReceipt]:
        """Return all executed refunds strictly within `tenant_id`."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM refunds WHERE tenant_id = ? ORDER BY created_at ASC",
                (tenant_id,),
            ).fetchall()
            return [RefundReceipt.model_validate(dict(r)) for r in rows]

