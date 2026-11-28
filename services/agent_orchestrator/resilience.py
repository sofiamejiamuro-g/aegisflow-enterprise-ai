"""Production resilience layer for external MCP and legacy banking tool calls.

Protects agent workflows against flaky upstream APIs (HTTP 429 rate limits, HTTP 503
transient outages, and stalled sockets) using three Google SRE primitives:

1. Per-Call Timeout Guard (`asyncio.wait_for`): Prevents hung legacy APIs from
   blocking agent worker threads indefinitely.
2. Exponential Backoff with Full Jitter: Retries ONLY retryable transient errors
   (`TransientBankingError`, `TimeoutError`, `ConnectionError`) using randomized
   delays in `[0, min(max_delay_s, base_delay_s * 2^attempt)]` to prevent thundering
   herds. Permanent validation/business errors fail immediately on attempt #1.
3. Circuit Breaker (`CLOSED -> OPEN -> HALF_OPEN`): Fails fast in 0 ms once
   consecutive upstream failures reach `failure_threshold`, then probes recovery
   automatically after `recovery_timeout_s`.

Safety Prerequisite: Retrying mutating tools (such as `issue_refund`) is safe ONLY
when paired with server-side `idempotency_key` deduplication (enforced by SQLite
`UNIQUE(idempotency_key)` in `services/core_ops_mcp/db.py`).
"""

import asyncio
import inspect
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from services.core_ops_mcp.db import TransientBankingError

T = TypeVar("T")
CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitOpenError(RuntimeError):
    """Raised immediately (0 ms fail-fast) when a CircuitBreaker is in the OPEN state."""


@dataclass(frozen=True)
class RetryConfig:
    """Tuning parameters for bounded retries, backoff, and per-attempt timeouts."""

    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 4.0
    timeout_s: float = 5.0
    retryable_exceptions: tuple[type[BaseException], ...] = (
        TransientBankingError,
        TimeoutError,
        ConnectionError,
    )

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0.0 or self.max_delay_s < 0.0:
            raise ValueError("backoff delays must be >= 0.0")
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0")


def compute_full_jitter_delay(
    attempt: int,
    base_delay_s: float,
    max_delay_s: float,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute a Full Jitter exponential backoff delay in seconds.

    Formula: `random.uniform(0, min(max_delay_s, base_delay_s * (2 ** attempt)))`
    where `attempt` is 0-indexed (0 = delay after 1st failure, 1 = after 2nd failure).
    """
    exponential_cap = min(max_delay_s, base_delay_s * (2**attempt))
    return float(rng(0.0, exponential_cap))


class CircuitBreaker:
    """Three-state circuit breaker protecting callers from cascading upstream outages."""

    def __init__(
        self,
        name: str = "core-ops-mcp",
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s < 0.0:
            raise ValueError("recovery_timeout_s must be >= 0.0")

        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock

        self._state: CircuitState = "CLOSED"
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        """Current circuit state (auto-transitions OPEN -> HALF_OPEN after cooldown)."""
        if (
            self._state == "OPEN"
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.recovery_timeout_s
        ):
            self._state = "HALF_OPEN"
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def before_call(self) -> None:
        """Fail fast if the circuit is OPEN; allow calls in CLOSED or HALF_OPEN states."""
        if self.state == "OPEN":
            raise CircuitOpenError(
                f"Circuit '{self.name}' is OPEN after {self._consecutive_failures} consecutive "
                f"failures. Failing fast until cooldown ({self.recovery_timeout_s}s) elapses."
            )

    def record_success(self) -> None:
        """Reset failure counters and close the circuit after any successful call."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._state = "CLOSED"

    def record_failure(self) -> None:
        """Increment failure count and trip OPEN once `failure_threshold` is reached."""
        self._consecutive_failures += 1
        if self._state == "HALF_OPEN" or self._consecutive_failures >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = self._clock()

    def reset(self) -> None:
        """Manually restore the breaker to a clean CLOSED state."""
        self.record_success()


async def call_with_resilience(
    fn: Callable[[], T | Awaitable[T]],
    *,
    config: RetryConfig | None = None,
    breaker: CircuitBreaker | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute a sync or async tool call with timeout, backoff+jitter, and circuit breaker.

    Args:
        fn: Zero-argument callable (sync or async) invoking the upstream tool.
        config: Retry, backoff, and per-call timeout settings.
        breaker: Optional CircuitBreaker shared across calls to the same dependency.
        on_retry: Optional callback `(attempt_number, exception, delay_s)` for OTel tracing.
        sleep_fn: Injectable async sleep (swap for instant no-op in fast unit tests).
        rng: Injectable uniform RNG for deterministic jitter tests.
    """
    cfg = config or RetryConfig()
    last_exc: BaseException | None = None

    for attempt_idx in range(cfg.max_attempts):
        # 1. Fail immediately if the circuit breaker is OPEN (0 ms fail-fast)
        if breaker is not None:
            breaker.before_call()

        try:
            # 2. Invoke async call with strict timeout guard (or direct sync call)
            raw_result = fn()
            if inspect.isawaitable(raw_result):
                result = await asyncio.wait_for(raw_result, timeout=cfg.timeout_s)
            else:
                result = raw_result

            if breaker is not None:
                breaker.record_success()
            return result

        except cfg.retryable_exceptions as exc:
            last_exc = exc
            if breaker is not None:
                breaker.record_failure()

            is_last_attempt = (attempt_idx + 1) >= cfg.max_attempts
            if is_last_attempt:
                raise

            # If the failure just tripped the circuit OPEN, stop retrying immediately
            if breaker is not None and breaker.state == "OPEN":
                raise CircuitOpenError(
                    f"Circuit '{breaker.name}' tripped OPEN during retries after: {exc}"
                ) from exc

            # 3. Wait using Full Jitter exponential backoff before next attempt
            delay_s = compute_full_jitter_delay(
                attempt=attempt_idx,
                base_delay_s=cfg.base_delay_s,
                max_delay_s=cfg.max_delay_s,
                rng=rng,
            )
            if on_retry is not None:
                on_retry(attempt_idx + 1, exc, delay_s)
            if delay_s > 0.0:
                await sleep_fn(delay_s)

        except Exception:
            # Permanent / non-retryable error (e.g., ValueError / Pydantic ValidationError):
            # do NOT retry and do NOT trip the upstream circuit breaker!
            raise

    # Defensive fallback (unreachable because max_attempts >= 1 always returns or raises)
    assert last_exc is not None
    raise last_exc
