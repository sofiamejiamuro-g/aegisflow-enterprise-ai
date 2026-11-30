"""Deterministic offline ($0) unit tests for Module 2 Banking Ledger & Resilience:
- Legacy Banking Ledger (`CoreOpsDatabase`) idempotency, HITL > $500, IRS >= 780, Tenant ACLs
- Production Resilience (`call_with_resilience`, Full Jitter backoff, Timeouts, CircuitBreaker)
"""

import asyncio

import pytest

from services.agent_orchestrator.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    RetryConfig,
    call_with_resilience,
    compute_full_jitter_delay,
)
from services.core_ops_mcp.db import CoreOpsDatabase, TransientBankingError
from services.core_ops_mcp.models import RefundRequest


async def _instant_sleep(_seconds: float) -> None:
    """No-op async sleep so backoff tests run instantaneously in CI."""


def test_full_jitter_backoff_respects_exponential_cap() -> None:
    """Verify Full Jitter upper bound doubles each attempt and clamps at max_delay_s."""
    # Deterministic RNG returning the upper bound `hi` proves exact cap progression
    def max_rng(_lo: float, hi: float) -> float:
        return hi
    assert compute_full_jitter_delay(0, base_delay_s=0.2, max_delay_s=0.5, rng=max_rng) == pytest.approx(0.2)
    assert compute_full_jitter_delay(1, base_delay_s=0.2, max_delay_s=0.5, rng=max_rng) == pytest.approx(0.4)
    assert compute_full_jitter_delay(2, base_delay_s=0.2, max_delay_s=0.5, rng=max_rng) == pytest.approx(0.5)


def test_recovers_from_transient_503_faults_via_backoff() -> None:
    """Inject two HTTP 503 faults into CoreOpsDatabase and prove Attempt #3 succeeds."""
    db = CoreOpsDatabase(":memory:")
    db.inject_transient_faults(count=2, status_code=503)

    req = RefundRequest(
        tenant_id="tenant_a",
        account_id="ACC-MX-1001",
        transaction_id="TX-MX-4821-2",
        amount_usd=180.0,
        policy_code="MX-402-A",
        reason="Confirmed duplicate billing on INV-4821",
        idempotency_key="resilience-503-mx-4821",
    )
    retries_seen: list[tuple[int, int]] = []

    def record_retry(attempt: int, exc: BaseException, _delay: float) -> None:
        assert isinstance(exc, TransientBankingError)
        retries_seen.append((attempt, exc.status_code))

    receipt = asyncio.run(
        call_with_resilience(
            lambda: db.issue_refund(req),
            config=RetryConfig(max_attempts=3, base_delay_s=0.1, max_delay_s=1.0),
            on_retry=record_retry,
            sleep_fn=_instant_sleep,
        )
    )

    assert receipt.status == "EXECUTED"
    assert receipt.replayed is False
    assert retries_seen == [(1, 503), (2, 503)]
    assert len(db.list_refunds("tenant_a")) == 1


def test_post_commit_network_drop_never_double_refunds() -> None:
    """Simulate a socket drop AFTER the bank commits; retry MUST replay receipt (no double payout)."""
    db = CoreOpsDatabase(":memory:")
    req = RefundRequest(
        tenant_id="tenant_a",
        account_id="ACC-MX-1001",
        transaction_id="TX-MX-4821-2",
        amount_usd=180.0,
        policy_code="MX-402-A",
        reason="Confirmed duplicate billing on INV-4821",
        idempotency_key="post-commit-drop-mx-4821",
    )

    attempts = 0

    def flaky_network_call():
        nonlocal attempts
        attempts += 1
        # Commit happens inside the bank ledger...
        receipt = db.issue_refund(req)
        # ...but on attempt #1, the HTTP response drops before reaching the client!
        if attempts == 1:
            raise ConnectionError("TCP reset after upstream commit")
        return receipt

    receipt = asyncio.run(
        call_with_resilience(
            flaky_network_call,
            config=RetryConfig(max_attempts=3, base_delay_s=0.05),
            sleep_fn=_instant_sleep,
        )
    )

    assert attempts == 2
    assert receipt.status == "EXECUTED"
    assert receipt.replayed is True  # Proof: 2nd call hit SQL UNIQUE(idempotency_key) cache!
    assert len(db.list_refunds("tenant_a")) == 1  # Strictly ONE payout in the ledger!


def test_permanent_errors_never_retry_or_trip_breaker() -> None:
    """Non-retryable validation errors (ValueError) must fail fast on Attempt #1."""
    breaker = CircuitBreaker(name="banking", failure_threshold=2, recovery_timeout_s=30.0)
    attempts = 0

    def bad_input_call() -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("Invalid account format")

    with pytest.raises(ValueError, match="Invalid account format"):
        asyncio.run(
            call_with_resilience(
                bad_input_call,
                config=RetryConfig(max_attempts=3),
                breaker=breaker,
                sleep_fn=_instant_sleep,
            )
        )

    assert attempts == 1
    assert breaker.state == "CLOSED"
    assert breaker.consecutive_failures == 0


def test_timeout_guard_cancels_stalled_async_call() -> None:
    """Verify asyncio.wait_for enforces per-attempt timeout_s and retries cleanly."""
    attempts = 0

    async def slow_then_fast() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(0.2)
            return "too-late"
        return "recovered"

    result = asyncio.run(
        call_with_resilience(
            slow_then_fast,
            config=RetryConfig(max_attempts=2, timeout_s=0.02, base_delay_s=0.01),
            sleep_fn=_instant_sleep,
        )
    )
    assert result == "recovered"
    assert attempts == 2


def test_circuit_breaker_full_lifecycle_closed_open_half_open_closed() -> None:
    """Prove CLOSED -> OPEN (fail-fast) -> HALF_OPEN (after cooldown) -> CLOSED recovery."""
    fake_now = [100.0]
    breaker = CircuitBreaker(
        name="legacy-core",
        failure_threshold=3,
        recovery_timeout_s=30.0,
        clock=lambda: fake_now[0],
    )

    def always_503() -> str:
        raise TransientBankingError(503, "Core ledger down")

    # 3 consecutive failures (single-attempt calls) trip the breaker OPEN
    for _ in range(3):
        with pytest.raises(TransientBankingError):
            asyncio.run(
                call_with_resilience(
                    always_503,
                    config=RetryConfig(max_attempts=1),
                    breaker=breaker,
                    sleep_fn=_instant_sleep,
                )
            )

    assert breaker.state == "OPEN"

    # Next call MUST fail fast with CircuitOpenError without even invoking upstream fn
    upstream_called = False

    def should_not_run() -> str:
        nonlocal upstream_called
        upstream_called = True
        return "never"

    with pytest.raises(CircuitOpenError):
        asyncio.run(
            call_with_resilience(
                should_not_run,
                config=RetryConfig(max_attempts=1),
                breaker=breaker,
                sleep_fn=_instant_sleep,
            )
        )
    assert upstream_called is False

    # Advance fake clock past 30s cooldown -> HALF_OPEN probe succeeds -> CLOSED!
    fake_now[0] += 31.0
    assert breaker.state == "HALF_OPEN"

    probe_result = asyncio.run(
        call_with_resilience(
            lambda: "healthy",
            config=RetryConfig(max_attempts=1),
            breaker=breaker,
            sleep_fn=_instant_sleep,
        )
    )
    assert probe_result == "healthy"
    assert breaker.state == "CLOSED"
    assert breaker.consecutive_failures == 0


def test_ledger_governance_hitl_irs_freeze_and_tenant_isolation() -> None:
    """Lock in deterministic banking governance rules inside CoreOpsDatabase."""
    db = CoreOpsDatabase(":memory:")

    # 1. Cross-tenant isolation: tenant_a cannot read or refund tenant_b
    assert db.get_account("ACC-TB-5001", "tenant_a") is None
    cross_receipt = db.issue_refund(
        RefundRequest(
            tenant_id="tenant_a",
            account_id="ACC-TB-5001",
            transaction_id="TX-TB-8801-2",
            amount_usd=200.0,
            policy_code="MX-402-A",
            reason="Cross-tenant attack probe",
            idempotency_key="cross-tenant-probe",
        )
    )
    assert cross_receipt.status == "REJECTED"

    # 2. Underwriting Freeze (INT-UW-04: IRS 820 >= 780 blocks even $250 <= $500!)
    hr_receipt = db.issue_refund(
        RefundRequest(
            tenant_id="tenant_a",
            account_id="ACC-MX-9999",
            transaction_id="TX-MX-7700-1",
            amount_usd=250.0,
            policy_code="MX-402-A",
            reason="High risk account attempt",
            idempotency_key="irs-820-freeze-test",
        )
    )
    assert hr_receipt.status == "BLOCKED_HIGH_RISK"

    # 3. Deterministic HITL Gate (> $500 pauses until approved_by is provided)
    br_req = RefundRequest(
        tenant_id="tenant_a",
        account_id="ACC-BR-2001",
        transaction_id="TX-BR-9012-1",
        amount_usd=750.0,
        policy_code="BR-310-H",
        reason="High-value fee dispute",
        idempotency_key="br-hitl-9012",
    )
    paused = db.issue_refund(br_req)
    assert paused.status == "PENDING_HITL_APPROVAL"

    resumed = db.issue_refund(br_req.model_copy(update={"approved_by": "supervisor-br-01"}))
    assert resumed.status == "EXECUTED"
    assert resumed.approved_by == "supervisor-br-01"
