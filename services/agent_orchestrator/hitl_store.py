"""Durable SQLite checkpoint store for Human-in-the-Loop (HITL) > $500 approvals.

Because Cloud Run containers are stateless and may scale to zero between a customer's
dispute submission and a supervisor's approval hours later, AegisFlow persists every
paused high-value case to durable SQL storage (SQLite in sandbox; Cloud SQL in prod):

  1. Pause (`create_checkpoint`): Freezes caller identity, original query, verified
     RAG policy citations, and the exact typed `RefundRequest` (including its
     `idempotency_key`) under status `PENDING`.
  2. Review (`list_checkpoints` / `get_checkpoint`): Strictly scoped by `tenant_id`
     so supervisors only ever view and act on their own organization's queue.
  3. Resume (`approve` -> `mark_executed`) or Reject (`reject`): Enforces a strict
     state machine so tickets can never be approved or rejected twice.
"""

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from services.core_ops_mcp.models import RefundReceipt, RefundRequest

DEFAULT_HITL_DB_PATH = Path("data/core_ops/hitl_approvals.db")

ApprovalStatus = Literal["PENDING", "APPROVED", "EXECUTED", "REJECTED"]


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ApprovalCheckpoint(BaseModel):
    """Serialized pause-and-resume state for one high-value (> $500) refund dispute."""

    approval_id: str = Field(..., min_length=1, description="Unique ticket ID (e.g., APR-8F2A91C0)")
    tenant_id: str = Field(..., min_length=1, description="Owning tenant boundary")
    user_id: str = Field(..., min_length=1, description="Customer or analyst who initiated the case")
    original_query: str = Field(..., min_length=1, description="User request preserved for audit logs")
    policy_citations: list[str] = Field(
        default_factory=list,
        description="Verified RAG citations justifying this escalation (e.g., [BR-POL-02 §2 p.1])",
    )
    proposed_refund: RefundRequest = Field(..., description="Exact frozen RefundRequest payload")
    status: ApprovalStatus = Field(default="PENDING")
    created_at: str = Field(..., min_length=1)
    reviewer_id: str | None = Field(default=None, description="Human supervisor who decided the ticket")
    decision_note: str | None = Field(default=None, description="Audit justification from supervisor")
    decided_at: str | None = Field(default=None)
    receipt: RefundReceipt | None = Field(
        default=None,
        description="Final banking ledger receipt attached once status reaches EXECUTED",
    )


class HitlApprovalStore:
    """Durable, tenant-scoped SQLite state machine for HITL refund checkpoints."""

    def __init__(self, db_path: Path | str = DEFAULT_HITL_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = (
            self._open_connection() if self.db_path == ":memory:" else None
        )
        self._init_schema()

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

    def _init_schema(self) -> None:
        with self._connection() as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    original_query TEXT NOT NULL,
                    policy_citations_json TEXT NOT NULL,
                    proposed_refund_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reviewer_id TEXT,
                    decision_note TEXT,
                    decided_at TEXT,
                    receipt_json TEXT
                )
                """
            )


    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> ApprovalCheckpoint:
        return ApprovalCheckpoint(
            approval_id=str(row["approval_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]),
            original_query=str(row["original_query"]),
            policy_citations=json.loads(str(row["policy_citations_json"])),
            proposed_refund=RefundRequest.model_validate_json(str(row["proposed_refund_json"])),
            status=row["status"],
            created_at=str(row["created_at"]),
            reviewer_id=row["reviewer_id"],
            decision_note=row["decision_note"],
            decided_at=row["decided_at"],
            receipt=(
                RefundReceipt.model_validate_json(str(row["receipt_json"]))
                if row["receipt_json"]
                else None
            ),
        )

    def create_checkpoint(
        self,
        *,
        tenant_id: str,
        user_id: str,
        original_query: str,
        policy_citations: list[str],
        proposed_refund: RefundRequest,
    ) -> ApprovalCheckpoint:
        """Persist a new PENDING checkpoint (deduplicates if same idempotency_key is already PENDING)."""
        if proposed_refund.tenant_id != tenant_id:
            raise ValueError("proposed_refund.tenant_id must match checkpoint tenant_id")

        with self._connection() as conn:
            # Avoid duplicate supervisor queue cards if a caller retries while PENDING
            existing = conn.execute(
                """
                SELECT * FROM hitl_approvals
                WHERE tenant_id = ? AND idempotency_key = ? AND status = 'PENDING'
                """,
                (tenant_id, proposed_refund.idempotency_key),
            ).fetchone()
            if existing:
                return self._row_to_checkpoint(existing)

            checkpoint = ApprovalCheckpoint(
                approval_id=f"APR-{uuid.uuid4().hex[:8].upper()}",
                tenant_id=tenant_id,
                user_id=user_id,
                original_query=original_query,
                policy_citations=list(policy_citations),
                proposed_refund=proposed_refund,
                status="PENDING",
                created_at=_utc_now_iso(),
            )
            with conn:
                conn.execute(
                    """
                    INSERT INTO hitl_approvals
                        (approval_id, idempotency_key, tenant_id, user_id, original_query,
                         policy_citations_json, proposed_refund_json, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint.approval_id,
                        proposed_refund.idempotency_key,
                        checkpoint.tenant_id,
                        checkpoint.user_id,
                        checkpoint.original_query,
                        json.dumps(checkpoint.policy_citations),
                        checkpoint.proposed_refund.model_dump_json(),
                        checkpoint.status,
                        checkpoint.created_at,
                    ),
                )
            return checkpoint


    def get_checkpoint(self, approval_id: str, tenant_id: str) -> ApprovalCheckpoint | None:
        """Retrieve one checkpoint strictly within `tenant_id` (None if missing or other tenant)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ? AND tenant_id = ?",
                (approval_id, tenant_id),
            ).fetchone()
            return self._row_to_checkpoint(row) if row else None


    def list_checkpoints(
        self,
        tenant_id: str,
        status: ApprovalStatus | None = None,
    ) -> list[ApprovalCheckpoint]:
        """List approval checkpoints for `tenant_id`, optionally filtered by status."""
        with self._connection() as conn:
            if status is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM hitl_approvals
                    WHERE tenant_id = ? AND status = ?
                    ORDER BY created_at ASC
                    """,
                    (tenant_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM hitl_approvals
                    WHERE tenant_id = ?
                    ORDER BY created_at ASC
                    """,
                    (tenant_id,),
                ).fetchall()
            return [self._row_to_checkpoint(r) for r in rows]


    def approve(
        self,
        approval_id: str,
        tenant_id: str,
        reviewer_id: str,
        note: str = "",
    ) -> ApprovalCheckpoint:
        """Transition a PENDING checkpoint to APPROVED and stamp `approved_by` on the refund."""
        if not reviewer_id.strip():
            raise ValueError("reviewer_id must be non-empty")

        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ? AND tenant_id = ?",
                (approval_id, tenant_id),
            ).fetchone()
            if not row:
                raise KeyError(f"Approval checkpoint {approval_id} not found for tenant {tenant_id}.")

            current = self._row_to_checkpoint(row)
            if current.status != "PENDING":
                raise ValueError(
                    f"Checkpoint {approval_id} is already '{current.status}' and cannot be approved again."
                )

            approved_refund = current.proposed_refund.model_copy(update={"approved_by": reviewer_id})
            decided_at = _utc_now_iso()
            with conn:
                conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = 'APPROVED',
                        proposed_refund_json = ?,
                        reviewer_id = ?,
                        decision_note = ?,
                        decided_at = ?
                    WHERE approval_id = ? AND tenant_id = ?
                    """,
                    (
                        approved_refund.model_dump_json(),
                        reviewer_id,
                        note or "Approved by human supervisor.",
                        decided_at,
                        approval_id,
                        tenant_id,
                    ),
                )
            return current.model_copy(
                update={
                    "status": "APPROVED",
                    "proposed_refund": approved_refund,
                    "reviewer_id": reviewer_id,
                    "decision_note": note or "Approved by human supervisor.",
                    "decided_at": decided_at,
                }
            )


    def mark_executed(
        self,
        approval_id: str,
        tenant_id: str,
        receipt: RefundReceipt,
    ) -> ApprovalCheckpoint:
        """Attach the final banking `RefundReceipt` and mark an APPROVED ticket as EXECUTED."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ? AND tenant_id = ?",
                (approval_id, tenant_id),
            ).fetchone()
            if not row:
                raise KeyError(f"Approval checkpoint {approval_id} not found for tenant {tenant_id}.")

            current = self._row_to_checkpoint(row)
            if current.status != "APPROVED":
                raise ValueError(
                    f"Only APPROVED checkpoints can be marked EXECUTED (current='{current.status}')."
                )

            with conn:
                conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = 'EXECUTED', receipt_json = ?
                    WHERE approval_id = ? AND tenant_id = ?
                    """,
                    (receipt.model_dump_json(), approval_id, tenant_id),
                )
            return current.model_copy(update={"status": "EXECUTED", "receipt": receipt})


    def reject(
        self,
        approval_id: str,
        tenant_id: str,
        reviewer_id: str,
        note: str = "",
    ) -> ApprovalCheckpoint:
        """Transition a PENDING checkpoint to REJECTED (no money moves in the ledger)."""
        if not reviewer_id.strip():
            raise ValueError("reviewer_id must be non-empty")

        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ? AND tenant_id = ?",
                (approval_id, tenant_id),
            ).fetchone()
            if not row:
                raise KeyError(f"Approval checkpoint {approval_id} not found for tenant {tenant_id}.")

            current = self._row_to_checkpoint(row)
            if current.status != "PENDING":
                raise ValueError(
                    f"Checkpoint {approval_id} is already '{current.status}' and cannot be rejected."
                )

            decided_at = _utc_now_iso()
            with conn:
                conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = 'REJECTED',
                        reviewer_id = ?,
                        decision_note = ?,
                        decided_at = ?
                    WHERE approval_id = ? AND tenant_id = ?
                    """,
                    (
                        reviewer_id,
                        note or "Rejected by human supervisor.",
                        decided_at,
                        approval_id,
                        tenant_id,
                    ),
                )
            return current.model_copy(
                update={
                    "status": "REJECTED",
                    "reviewer_id": reviewer_id,
                    "decision_note": note or "Rejected by human supervisor.",
                    "decided_at": decided_at,
                }
            )

