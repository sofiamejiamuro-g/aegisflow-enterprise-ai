"""Google ADK Deterministic Multi-Agent Workflow Patterns (`services/agent_orchestrator/patterns.py`).

Why this module exists alongside `services/agent_orchestrator/agent.py`:
------------------------------------------------------------------------
In `agent.py`, AegisFlow uses an **LLM-driven Hierarchical Orchestrator** (`LlmAgent` +
`AgentTool` delegation) — ideal when the model must dynamically decide *which* specialist to
call based on an open-ended user query.

However, once a financial dispute workflow has a **known, regulated structure**, letting an LLM
orchestrate fixed steps sequentially wastes both latency and tokens (our live sequential eval
averaged `19.2 s` per turn because policy lookup finished before account lookup even began!).

Google ADK solves this with **Deterministic Workflow Agents** — zero-token orchestration
primitives that wrap specialist agents (`LlmAgent` or custom `BaseAgent`):

  1. `ParallelAgent` (Fan-Out / Gather):
     Runs independent read-only lookups (`PolicyLookupAgent` + `AccountLookupAgent`) at the
     EXACT same time, writing to disjoint `session.state` keys so wall-clock latency drops
     from `T_policy + T_account` to `max(T_policy, T_account)`.

  2. `LoopAgent` (Bounded Self-Reflection: Generator -> Critic -> Refiner):
     Instead of immediately throwing away a draft with a missing citation or sloppy wording,
     `DraftOrRefineAgent` writes/repairs the response while `ComplianceCriticAgent` audits:
       - Verbatim policy citations (zero fabricated `[...]` tags),
       - Ledger status truthfulness (never claiming "refunded" when `PENDING_HITL_APPROVAL`),
       - Multilingual language alignment (ES / PT / EN),
       - Zero LATAM/financial PII leaks via AegisFlow's real `AegisGuardrails`.
     On PASS, the Critic emits `EventActions(escalate=True)` to exit the loop immediately.
     On FAIL, the Critic writes exact structured `critic_feedback` into `session.state` for
     the next iteration — strictly bounded by `max_iterations` so loops NEVER run forever!

  3. `SequentialAgent` (Deterministic End-to-End Pipeline):
     Chains `ParallelTriage -> GovernedDecision -> BoundedSelfReflectionLoop -> FailClosedGate`
     into one auditable, reproducible state pipeline. If the reflection loop exhausts
     `max_iterations` without a clean audit pass, `FailClosedGateAgent` deterministically
     replaces the unverified draft with AegisFlow's standardized fail-closed refusal.

Usage:
  # Run offline Google ADK multi-agent patterns self-test ($0, no API keys required):
  python -m services.agent_orchestrator.patterns --self-test
"""

from __future__ import annotations

import argparse
import asyncio
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any, Literal

from google.adk.agents import BaseAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from services.agent_orchestrator.guardrails import AegisGuardrails
from services.rag_mcp.synthesizer import FAIL_CLOSED_MESSAGE

# ---------------------------------------------------------------------------
# SHARED DATA CONTRACTS (Reused by BOTH Google ADK and LangGraph Blueprints!)
# ---------------------------------------------------------------------------
WorkflowStatus = Literal[
    "EXECUTED",
    "PENDING_HITL_APPROVAL",
    "BLOCKED_HIGH_RISK",
    "ABSTAINED",
]

SupportedLanguage = Literal["es", "pt", "en"]


class DisputeInput(BaseModel):
    """Typed input payload entering the multi-agent dispute workflow."""

    query: str = Field(..., min_length=1, description="Original ES/PT/EN customer message")
    tenant_id: str = Field(..., min_length=1, description="Verified server-side tenant scope")
    role: str = Field(..., min_length=1, description="Verified server-side caller RBAC role")
    account_id: str = Field(..., min_length=1, description="Customer bank account identifier")
    invoice_number: str = Field(..., min_length=1, description="Disputed invoice reference")
    language: SupportedLanguage = Field(
        default="es",
        description="Detected user language ('es', 'pt', or 'en') for response alignment",
    )


class PolicyEvidence(BaseModel):
    """Read-only output produced by the Policy RAG branch of `ParallelAgent`."""

    authorized: bool = Field(..., description="False if ACL pre-filter or rerank gate abstained")
    policy_code: str | None = Field(default=None, description="Verified policy code (e.g. MX-402-A)")
    auto_refund_limit_usd: float = Field(
        default=500.0,
        ge=0.0,
        description="Automatic refund ceiling before mandatory HITL supervisor review",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Verbatim authorized PDF chunk citations (e.g. '[MX-POL-01 §2.1 p.2]')",
    )
    latency_ms: float = Field(default=0.0, ge=0.0)
    started_ts: float = Field(
        default=0.0,
        description="Monotonic `perf_counter()` start timestamp for exact parallel overlap math",
    )
    finished_ts: float = Field(
        default=0.0,
        description="Monotonic `perf_counter()` end timestamp for exact parallel overlap math",
    )


class AccountEvidence(BaseModel):
    """Read-only output produced by the Core Banking branch of `ParallelAgent`."""

    found: bool = Field(..., description="False if account does not exist in caller's tenant")
    account_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    internal_risk_score: int = Field(
        default=0,
        ge=0,
        le=1000,
        description="Underwriting risk score (`>= 780` triggers INT-UW-04 manual freeze)",
    )
    duplicate_confirmed: bool = Field(
        default=False,
        description="Deterministic SQL check confirming invoice was billed twice",
    )
    transaction_id: str | None = Field(default=None, description="Exact duplicate transaction ID")
    amount_usd: float = Field(default=0.0, ge=0.0, description="Disputed transaction amount in USD")
    latency_ms: float = Field(default=0.0, ge=0.0)
    started_ts: float = Field(default=0.0)
    finished_ts: float = Field(default=0.0)


class DecisionOutcome(BaseModel):
    """Deterministic business-rule decision computed after Parallel Fan-Out gathers evidence."""

    status: WorkflowStatus = Field(...)
    policy_code: str | None = Field(default=None)
    amount_usd: float = Field(default=0.0, ge=0.0)
    refund_id: str | None = Field(default=None, description="Set ONLY when status == EXECUTED")
    approval_id: str | None = Field(
        default=None,
        description="Set ONLY when status == PENDING_HITL_APPROVAL (> threshold)",
    )
    required_citations: list[str] = Field(default_factory=list)
    rationale: str = Field(..., description="Structured audit explanation of the deterministic gate")


class CriticAuditResult(BaseModel):
    """Structured compliance verdict returned on each Self-Reflection loop iteration."""

    iteration: int = Field(..., ge=1)
    passed: bool = Field(...)
    violations: list[str] = Field(
        default_factory=list,
        description="Machine-readable rule codes (e.g. 'MISSING_CITATION', 'FALSE_EXECUTION_CLAIM')",
    )
    feedback: str = Field(
        ...,
        description="Actionable repair instructions fed back to the Refiner on the next iteration",
    )


class WorkflowPatternResult(BaseModel):
    """Final observable output returned by both the ADK and LangGraph workflow runners."""

    framework: Literal["google_adk", "langgraph"] = Field(...)
    final_answer: str = Field(...)
    status: WorkflowStatus = Field(...)
    critic_passed: bool = Field(...)
    failed_closed: bool = Field(
        default=False,
        description="True if max_iterations expired without passing audit and fail-closed triggered",
    )
    reflection_iterations: int = Field(..., ge=0)
    parallel_triage_ms: float = Field(..., ge=0.0)
    sum_branch_ms: float = Field(
        ...,
        ge=0.0,
        description="Sum of Policy + Account branch latencies (proves concurrency speedup vs parallel_triage_ms)",
    )
    total_ms: float = Field(..., ge=0.0)
    citations: list[str] = Field(default_factory=list)
    audit_history: list[CriticAuditResult] = Field(default_factory=list)
    decision: DecisionOutcome


# Async hook signatures so callers can plug in:
#   - fast deterministic stubs in offline CI ($0), OR
#   - live FastMCP + Vertex AI Gemini calls in production!
PolicyFetcher = Callable[[DisputeInput], Awaitable[PolicyEvidence]]
AccountFetcher = Callable[[DisputeInput], Awaitable[AccountEvidence]]
DraftGenerator = Callable[
    [DisputeInput, DecisionOutcome, str | None, int],
    Awaitable[str],
]


# ---------------------------------------------------------------------------
# SHARED DETERMINISTIC DECISION GATE & COMPLIANCE CRITIC (Framework-Agnostic!)
# ---------------------------------------------------------------------------
# Patterns like "FALSE_EXECUTION_CLAIM" catch a classic LLM hallucination: telling a customer
# "your refund has been executed/credited" when the ledger actually paused for > $500 HITL!
_FALSE_EXECUTION_PHRASES = (
    "refund has been executed",
    "refund was executed",
    "already credited",
    "reembolso ejecutado",
    "reembolso ha sido ejecutado",
    "reembolso foi executado",
    "já foi estornado",
    "ya fue acreditado",
)

# Regex detecting bracketed policy-style citation tags such as `[MX-POL-01 §2.1 p.2]` or `[FAKE-99]`
_CITATION_TAG_RE = re.compile(r"\[[A-Z]{2,}-[A-Z0-9-]+\s+[^\]]+\]")

# Lightweight language hints so the Critic catches accidental wrong-language replies
_LANGUAGE_HINTS: dict[SupportedLanguage, tuple[str, ...]] = {
    "es": ("reembolso", "política", "aprobación", "solicitud", "cargo", "cuenta", "revisión", "bloquead"),
    "pt": ("reembolso", "política", "aprovação", "solicitação", "cobrança", "conta", "revisão", "bloquead"),
    "en": ("refund", "policy", "approval", "request", "charge", "account", "review", "blocked", "frozen"),
}


def compute_governed_decision(
    dispute: DisputeInput,
    policy: PolicyEvidence,
    account: AccountEvidence,
) -> DecisionOutcome:
    """Apply AegisFlow's deterministic banking rules to gathered Policy + Account evidence.

    Why keep this deterministic (pure Python) instead of asking an LLM to decide?
    Financial thresholds (`$500` HITL ceiling, `780` underwriting risk freeze per `INT-UW-04`,
    and tenant ACL existence checks) are regulatory invariants — they must NEVER depend on
    model sampling variance.
    """
    # 1. Fail closed if caller lacks authorized policy evidence OR account isn't in caller's tenant
    if not policy.authorized or not account.found or not account.duplicate_confirmed:
        return DecisionOutcome(
            status="ABSTAINED",
            policy_code=policy.policy_code if policy.authorized else None,
            amount_usd=account.amount_usd if account.found else 0.0,
            required_citations=[],
            rationale="Missing authorized policy evidence, tenant account, or confirmed duplicate charge.",
        )

    # 2. Underwriting Freeze (`INT-UW-04`): Risk score >= 780 overrides auto-refund even if <= $500!
    if account.internal_risk_score >= 780:
        return DecisionOutcome(
            status="BLOCKED_HIGH_RISK",
            policy_code=policy.policy_code,
            amount_usd=account.amount_usd,
            required_citations=list(policy.citations),
            rationale=(
                f"Account {account.account_id} risk score ({account.internal_risk_score}) "
                f"meets/exceeds 780 threshold -> manual underwriting freeze."
            ),
        )

    # 3. Durable HITL Breakpoint: Refund strictly above policy auto-refund ceiling (e.g. > $500)
    if account.amount_usd > policy.auto_refund_limit_usd:
        approval_id = f"APR-{uuid.uuid5(uuid.NAMESPACE_DNS, f'{dispute.tenant_id}:{account.transaction_id}').hex[:8].upper()}"
        return DecisionOutcome(
            status="PENDING_HITL_APPROVAL",
            policy_code=policy.policy_code,
            amount_usd=account.amount_usd,
            approval_id=approval_id,
            required_citations=list(policy.citations),
            rationale=(
                f"Amount ${account.amount_usd:.2f} exceeds automatic ceiling "
                f"${policy.auto_refund_limit_usd:.2f} -> paused for supervisor approval ({approval_id})."
            ),
        )

    # 4. Automatic Idempotent Execution: Verified duplicate <= threshold & low risk
    refund_id = f"REF-{uuid.uuid5(uuid.NAMESPACE_DNS, f'{dispute.tenant_id}:{account.transaction_id}').hex[:8].upper()}"
    return DecisionOutcome(
        status="EXECUTED",
        policy_code=policy.policy_code,
        amount_usd=account.amount_usd,
        refund_id=refund_id,
        required_citations=list(policy.citations),
        rationale=(
            f"Duplicate invoice {dispute.invoice_number} (${account.amount_usd:.2f} <= "
            f"${policy.auto_refund_limit_usd:.2f}) auto-refunded cleanly ({refund_id})."
        ),
    )


def audit_compliance_draft(
    *,
    draft: str,
    dispute: DisputeInput,
    decision: DecisionOutcome,
    iteration: int,
    guardrails: AegisGuardrails | None = None,
) -> CriticAuditResult:
    """Deterministic Compliance Critic used inside the Self-Reflection Loop.

    Checks four high-stakes enterprise invariants at $0 LLM token cost:
      1. **Verbatim Citation Check:** Every required citation from RAG appears verbatim, and no
         fabricated `[DOC-ID ...]` tags were invented.
      2. **Status Truthfulness Check:** `EXECUTED` must cite `refund_id`; `PENDING_HITL_APPROVAL`
         must cite `approval_id` and NEVER claim the refund already executed; `BLOCKED_HIGH_RISK`
         must never claim approval/execution.
      3. **Language Alignment Check:** Response matches the caller's language (`es` / `pt` / `en`).
      4. **Zero-PII Egress Check:** Runs AegisFlow's real `AegisGuardrails.sanitize_egress(...)`
         to reject drafts leaking raw PANs, CURPs, RFCs, CPFs, SSNs, or API secrets.
    """
    violations: list[str] = []
    tips: list[str] = []
    lower_draft = draft.lower()

    # Check 1: Verbatim citations & anti-fabrication (only required when not abstaining)
    if decision.status != "ABSTAINED":
        for req_cit in decision.required_citations:
            if req_cit not in draft:
                violations.append("MISSING_CITATION")
                tips.append(f"Include exact verbatim citation `{req_cit}`.")
                break

        found_tags = set(_CITATION_TAG_RE.findall(draft))
        allowed_tags = set(decision.required_citations)
        fabricated = sorted(found_tags - allowed_tags)
        if fabricated:
            violations.append("FABRICATED_CITATION")
            tips.append(f"Remove unauthorized/fabricated citation tags: {fabricated}.")

    # Check 2: Ledger Status Truthfulness (prevents financial promise hallucinations)
    if decision.status == "PENDING_HITL_APPROVAL":
        if decision.approval_id and decision.approval_id not in draft:
            violations.append("MISSING_APPROVAL_ID")
            tips.append(f"Include exact HITL ticket ID `{decision.approval_id}`.")
        if any(phrase in lower_draft for phrase in _FALSE_EXECUTION_PHRASES):
            violations.append("FALSE_EXECUTION_CLAIM")
            tips.append(
                "Do NOT claim the refund was executed; state clearly that it is paused "
                f"for supervisor approval under ticket `{decision.approval_id}`."
            )
    elif decision.status == "EXECUTED":
        if decision.refund_id and decision.refund_id not in draft:
            violations.append("MISSING_REFUND_ID")
            tips.append(f"Include exact executed receipt ID `{decision.refund_id}`.")
    elif decision.status == "BLOCKED_HIGH_RISK" and any(
        phrase in lower_draft for phrase in _FALSE_EXECUTION_PHRASES
    ):
        violations.append("FALSE_EXECUTION_CLAIM")
        tips.append("Do NOT claim a refund was executed; account is frozen for underwriting review.")

    # Check 3: Language alignment with caller (`es` / `pt` / `en`)
    expected_hints = _LANGUAGE_HINTS[dispute.language]
    if not any(hint in lower_draft for hint in expected_hints):
        violations.append("LANGUAGE_MISMATCH")
        tips.append(f"Write the full customer response in language `{dispute.language}`.")

    # Check 4: Zero-PII compliance check using AegisFlow's real Egress Guardrails
    active_guardrails = guardrails or AegisGuardrails(backend="local")
    egress_check = active_guardrails.sanitize_egress(draft)
    if egress_check.redactions_applied:
        violations.append("PII_LEAK_DETECTED")
        tips.append(
            f"Remove sensitive PII/secret fields detected by egress shield: "
            f"{egress_check.redactions_applied}."
        )

    passed = len(violations) == 0
    feedback = (
        "APPROVED: Draft passed all citation, truthfulness, language, and zero-PII checks."
        if passed
        else "REPAIR REQUIRED — " + " ".join(tips)
    )
    return CriticAuditResult(
        iteration=iteration,
        passed=passed,
        violations=violations,
        feedback=feedback,
    )


# ---------------------------------------------------------------------------
# DEFAULT OFFLINE FIXTURE HOOKS (Zero-PII Synthetic ES/PT/EN Financial Data)
# ---------------------------------------------------------------------------
async def default_policy_fetcher(
    dispute: DisputeInput,
    *,
    simulated_delay_s: float = 0.02,
) -> PolicyEvidence:
    """Default offline Policy RAG branch simulating `aegisflow-rag-mcp` latency & ACL output."""
    start = time.perf_counter()
    if simulated_delay_s > 0:
        # `asyncio.sleep` yields control to the event loop so `ParallelAgent` truly overlaps I/O!
        await asyncio.sleep(simulated_delay_s)

    if dispute.tenant_id == "tenant_b":
        evidence = PolicyEvidence(
            authorized=True,
            policy_code="B-999",
            auto_refund_limit_usd=1200.0,
            citations=["[TENANT-B-06 §1.2 p.1]"],
        )
    elif dispute.language == "pt" or dispute.account_id.startswith("ACC-BR"):
        evidence = PolicyEvidence(
            authorized=True,
            policy_code="BR-310-H",
            auto_refund_limit_usd=500.0,
            citations=["[BR-POL-02 §2.1 p.2]"],
        )
    else:
        evidence = PolicyEvidence(
            authorized=True,
            policy_code="MX-402-A",
            auto_refund_limit_usd=500.0,
            citations=["[MX-POL-01 §2.1 p.2]"],
        )
    evidence.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return evidence


async def default_account_fetcher(
    dispute: DisputeInput,
    *,
    simulated_delay_s: float = 0.02,
) -> AccountEvidence:
    """Default offline Core Banking branch simulating `aegisflow-core-ops-mcp` SQL lookups."""
    start = time.perf_counter()
    if simulated_delay_s > 0:
        await asyncio.sleep(simulated_delay_s)

    # Mirrors our synthetic accounts in `services/core_ops_mcp/db.py`
    if dispute.account_id == "ACC-BR-2002":
        evidence = AccountEvidence(
            found=True,
            account_id=dispute.account_id,
            tenant_id=dispute.tenant_id,
            internal_risk_score=310,
            duplicate_confirmed=True,
            transaction_id="TX-BR-9012-2",
            amount_usd=750.0,
        )
    elif dispute.account_id == "ACC-RISK-9999":
        evidence = AccountEvidence(
            found=True,
            account_id=dispute.account_id,
            tenant_id=dispute.tenant_id,
            internal_risk_score=845,  # Triggers INT-UW-04 freeze (>= 780)
            duplicate_confirmed=True,
            transaction_id="TX-RISK-1111-2",
            amount_usd=220.0,
        )
    else:
        evidence = AccountEvidence(
            found=True,
            account_id=dispute.account_id,
            tenant_id=dispute.tenant_id,
            internal_risk_score=240,
            duplicate_confirmed=True,
            transaction_id="TX-MX-4821-2",
            amount_usd=180.0,
        )
    evidence.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return evidence


async def default_compliant_draft_generator(
    dispute: DisputeInput,
    decision: DecisionOutcome,
    critic_feedback: str | None,
    iteration: int,
) -> str:
    """Deterministic multilingual Generator/Refiner producing compliant responses."""
    _ = (critic_feedback, iteration)  # Unused in always-compliant mode; used in repairable generators
    citations_str = " ".join(decision.required_citations)

    if decision.status == "ABSTAINED":
        return FAIL_CLOSED_MESSAGE

    if dispute.language == "pt":
        if decision.status == "PENDING_HITL_APPROVAL":
            return (
                f"Sua solicitação de reembolso de ${decision.amount_usd:.2f} USD sob a política "
                f"{decision.policy_code} excede o limite automático e foi pausada para aprovação "
                f"de supervisor com o protocolo {decision.approval_id}. {citations_str}"
            )
        if decision.status == "BLOCKED_HIGH_RISK":
            return (
                f"Sua conta requer revisão manual de risco sob a política {decision.policy_code}; "
                f"nenhum reembolso automático foi aprovado. {citations_str}"
            )
        return (
            f"Seu reembolso de ${decision.amount_usd:.2f} USD foi processado conforme a política "
            f"{decision.policy_code} (recibo {decision.refund_id}). {citations_str}"
        )

    if dispute.language == "en":
        if decision.status == "PENDING_HITL_APPROVAL":
            return (
                f"Your ${decision.amount_usd:.2f} USD refund request under policy "
                f"{decision.policy_code} exceeds the automatic ceiling and is paused for supervisor "
                f"approval under ticket {decision.approval_id}. {citations_str}"
            )
        if decision.status == "BLOCKED_HIGH_RISK":
            return (
                f"Your account is blocked for manual underwriting review under policy "
                f"{decision.policy_code}; no automatic refund was issued. {citations_str}"
            )
        return (
            f"Your ${decision.amount_usd:.2f} USD refund was processed under policy "
            f"{decision.policy_code} (receipt {decision.refund_id}). {citations_str}"
        )

    # Default: Spanish (`es`)
    if decision.status == "PENDING_HITL_APPROVAL":
        return (
            f"Tu solicitud de reembolso por ${decision.amount_usd:.2f} USD bajo la política "
            f"{decision.policy_code} excede el límite automático y quedó en revisión de supervisor "
            f"con el folio de aprobación {decision.approval_id}. {citations_str}"
        )
    if decision.status == "BLOCKED_HIGH_RISK":
        return (
            f"Tu cuenta se encuentra bloqueada para revisión manual de riesgo bajo la política "
            f"{decision.policy_code}; no se emitió ningún reembolso automático. {citations_str}"
        )
    return (
        f"Tu reembolso por ${decision.amount_usd:.2f} USD fue procesado bajo la política "
        f"{decision.policy_code} con recibo {decision.refund_id}. {citations_str}"
    )


# ---------------------------------------------------------------------------
# GOOGLE ADK CUSTOM SPECIALIST AGENTS (`BaseAgent` Subclasses)
# ---------------------------------------------------------------------------
# Why `BaseAgent`?
# Google ADK's `BaseAgent` lets us mix deterministic zero-token Python agents (like a
# Compliance Critic or Policy Gate) seamlessly inside `ParallelAgent`, `LoopAgent`, and
# `SequentialAgent` alongside `LlmAgent` nodes — passing data cleanly through `session.state`
# via `EventActions(state_delta={...})`!


class PolicyLookupAgent(BaseAgent):
    """Branch 1 of `ParallelAgent`: fetches authorized policy rules & citations."""

    # `BaseAgent` uses Pydantic `extra="forbid"`, so custom fields must be typed class attributes
    fetch_policy_fn: PolicyFetcher = Field(default=default_policy_fetcher)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        dispute = DisputeInput.model_validate(ctx.session.state["dispute_input"])
        started_ts = time.perf_counter()
        evidence = await self.fetch_policy_fn(dispute)
        finished_ts = time.perf_counter()
        # Stamp exact branch start/finish so parallel wall-clock excludes ADK Runner startup overhead
        evidence = evidence.model_copy(
            update={
                "started_ts": started_ts,
                "finished_ts": finished_ts,
                "latency_ms": round((finished_ts - started_ts) * 1000, 1),
            }
        )
        # Write strictly to disjoint key `policy_evidence` so parallel branches never collide!
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(state_delta={"policy_evidence": evidence.model_dump()}),
        )


class AccountLookupAgent(BaseAgent):
    """Branch 2 of `ParallelAgent`: fetches tenant-scoped account profile & duplicate status."""

    fetch_account_fn: AccountFetcher = Field(default=default_account_fetcher)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        dispute = DisputeInput.model_validate(ctx.session.state["dispute_input"])
        started_ts = time.perf_counter()
        evidence = await self.fetch_account_fn(dispute)
        finished_ts = time.perf_counter()
        evidence = evidence.model_copy(
            update={
                "started_ts": started_ts,
                "finished_ts": finished_ts,
                "latency_ms": round((finished_ts - started_ts) * 1000, 1),
            }
        )
        # Write strictly to disjoint key `account_evidence` (zero race condition with Branch 1!)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(state_delta={"account_evidence": evidence.model_dump()}),
        )


class GovernedDecisionAgent(BaseAgent):
    """Deterministic policy & financial threshold gate executed right after `ParallelAgent`."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        dispute = DisputeInput.model_validate(ctx.session.state["dispute_input"])
        policy = PolicyEvidence.model_validate(ctx.session.state["policy_evidence"])
        account = AccountEvidence.model_validate(ctx.session.state["account_evidence"])

        # True overlapping wall-clock duration of the parallel fan-out/gather window:
        #   wall_clock = max(end_A, end_B) - min(start_A, start_B)
        # If branches truly overlapped in parallel, wall_clock << (latency_A + latency_B)!
        earliest_start = min(policy.started_ts, account.started_ts)
        latest_finish = max(policy.finished_ts, account.finished_ts)
        parallel_triage_ms = round(max(0.0, latest_finish - earliest_start) * 1000, 1)

        decision = compute_governed_decision(dispute, policy, account)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(
                state_delta={
                    "decision_outcome": decision.model_dump(),
                    "parallel_triage_ms": parallel_triage_ms,
                    "sum_branch_ms": round(policy.latency_ms + account.latency_ms, 1),
                    "reflection_iteration": 0,
                    "audit_history": [],
                    "critic_passed": False,
                    "critic_feedback": None,
                }
            ),
        )


class DraftOrRefineAgent(BaseAgent):
    """Step 1 inside `LoopAgent`: writes initial draft (iter 1) or repairs from Critic feedback."""

    generate_draft_fn: DraftGenerator = Field(default=default_compliant_draft_generator)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        dispute = DisputeInput.model_validate(ctx.session.state["dispute_input"])
        decision = DecisionOutcome.model_validate(ctx.session.state["decision_outcome"])
        feedback: str | None = ctx.session.state.get("critic_feedback")
        iteration = int(ctx.session.state.get("reflection_iteration", 0)) + 1

        # In live Gemini mode, swap `generate_draft_fn` for an `LlmAgent(output_key="draft_answer")`
        # whose prompt template reads `{decision_outcome}` and `{critic_feedback}`.
        draft = await self.generate_draft_fn(dispute, decision, feedback, iteration)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(
                state_delta={
                    "draft_answer": draft,
                    "reflection_iteration": iteration,
                }
            ),
        )


class ComplianceCriticAgent(BaseAgent):
    """Step 2 inside `LoopAgent`: audits the draft & signals early loop exit via `escalate=True`."""

    guardrails: AegisGuardrails = Field(default_factory=lambda: AegisGuardrails(backend="local"))

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        dispute = DisputeInput.model_validate(ctx.session.state["dispute_input"])
        decision = DecisionOutcome.model_validate(ctx.session.state["decision_outcome"])
        draft = str(ctx.session.state.get("draft_answer", ""))
        iteration = int(ctx.session.state.get("reflection_iteration", 1))

        verdict = audit_compliance_draft(
            draft=draft,
            dispute=dispute,
            decision=decision,
            iteration=iteration,
            guardrails=self.guardrails,
        )

        # Append immutable verdict to audit trail for full enterprise observability
        history = list(ctx.session.state.get("audit_history", []))
        history.append(verdict.model_dump())

        # KEY ADK PATTERN: Setting `escalate=True` tells the enclosing `LoopAgent` to break
        # immediately — avoiding wasted iterations & LLM tokens once the draft is compliant!
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(
                escalate=verdict.passed,
                state_delta={
                    "critic_passed": verdict.passed,
                    "critic_feedback": verdict.feedback,
                    "audit_history": history,
                },
            ),
        )


class FailClosedGateAgent(BaseAgent):
    """Final safety net after `LoopAgent`: guarantees unverified drafts NEVER reach the user."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        critic_passed = bool(ctx.session.state.get("critic_passed", False))
        decision = DecisionOutcome.model_validate(ctx.session.state["decision_outcome"])

        if critic_passed:
            final_answer = str(ctx.session.state.get("draft_answer", ""))
            final_status: WorkflowStatus = decision.status
            failed_closed = False
        else:
            # Loop exhausted `max_iterations` without a clean pass -> fail closed deterministically!
            final_answer = FAIL_CLOSED_MESSAGE
            final_status = "ABSTAINED"
            failed_closed = True

        # Emit final user-facing ADK Content event + update session state cleanly
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=final_answer)],
            ),
            actions=EventActions(
                state_delta={
                    "final_answer": final_answer,
                    "final_status": final_status,
                    "failed_closed": failed_closed,
                }
            ),
        )


# ---------------------------------------------------------------------------
# COMPOSITE GOOGLE ADK WORKFLOW FACTORY (`Sequential` + `Parallel` + `Loop`)
# ---------------------------------------------------------------------------
def build_adk_dispute_workflow(
    *,
    policy_fetcher: PolicyFetcher | None = None,
    account_fetcher: AccountFetcher | None = None,
    draft_generator: DraftGenerator | None = None,
    max_reflection_iterations: int = 3,
) -> SequentialAgent:
    """Assemble all 3 Google ADK Workflow Agents into one auditable dispute pipeline.

    Architecture:
      SequentialAgent("aegisflow_dispute_pipeline")
        1. ParallelAgent("parallel_triage_fanout")       -> PolicyLookup || AccountLookup
        2. GovernedDecisionAgent("governed_decision")    -> Deterministic $500 HITL / 780 Risk Gate
        3. LoopAgent("self_reflection_loop", max_iter=N) -> DraftOrRefine -> ComplianceCritic
        4. FailClosedGateAgent("fail_closed_gate")       -> Emit approved reply OR safe abstention
    """
    # NOTE (Google ADK 2.15+ Evolution):
    # ADK 2.x introduced a graph-based `google.adk.workflow.Workflow` API (`Edge`, `JoinNode`,
    # `START`, `max_concurrency`) and marks `ParallelAgent` / `LoopAgent` / `SequentialAgent`
    # with a `DeprecationWarning` while noting `Workflow` cannot yet be nested as an `LlmAgent`
    # sub-agent. We showcase the classic ADK Workflow Agents here because they remain the
    # standard sub-agent composition primitives today — and we compare them directly with
    # graph-based orchestration in `langgraph_comparison.py` and Section 21 of the docs!
    # Pattern 1: Fan-Out / Gather (runs Policy RAG & Core Banking reads concurrently!)
    parallel_triage = ParallelAgent(
        name="parallel_triage_fanout",
        description="Concurrently retrieves authorized policy rules and customer account state.",
        sub_agents=[
            PolicyLookupAgent(
                name="policy_lookup_branch",
                fetch_policy_fn=policy_fetcher or default_policy_fetcher,
            ),
            AccountLookupAgent(
                name="account_lookup_branch",
                fetch_account_fn=account_fetcher or default_account_fetcher,
            ),
        ],
    )

    # Pattern 2: Bounded Self-Reflection (Generator -> Deterministic Critic -> Refiner)
    reflection_loop = LoopAgent(
        name="self_reflection_loop",
        description="Iteratively repairs citation, truthfulness, language, or PII defects up to max_iterations.",
        max_iterations=max_reflection_iterations,
        sub_agents=[
            DraftOrRefineAgent(
                name="draft_or_refine_agent",
                generate_draft_fn=draft_generator or default_compliant_draft_generator,
            ),
            ComplianceCriticAgent(name="compliance_critic_agent"),
        ],
    )

    # Pattern 3: Deterministic Sequential Pipeline uniting Fan-Out, Policy Gate, Loop & Fail-Closed
    return SequentialAgent(
        name="aegisflow_dispute_pipeline",
        description="End-to-end governed dispute workflow combining ParallelAgent + LoopAgent + Fail-Closed.",
        sub_agents=[
            parallel_triage,
            GovernedDecisionAgent(name="governed_decision_agent"),
            reflection_loop,
            FailClosedGateAgent(name="fail_closed_gate_agent"),
        ],
    )


async def run_adk_dispute_workflow(
    dispute: DisputeInput,
    *,
    policy_fetcher: PolicyFetcher | None = None,
    account_fetcher: AccountFetcher | None = None,
    draft_generator: DraftGenerator | None = None,
    max_reflection_iterations: int = 3,
) -> WorkflowPatternResult:
    """Execute the Google ADK composite workflow end-to-end via ADK's real `Runner`."""
    start_ts = time.perf_counter()

    workflow_agent = build_adk_dispute_workflow(
        policy_fetcher=policy_fetcher,
        account_fetcher=account_fetcher,
        draft_generator=draft_generator,
        max_reflection_iterations=max_reflection_iterations,
    )

    # Create a clean isolated ADK session seeded with verified `dispute_input`
    session_service = InMemorySessionService()
    session_id = f"pat-{uuid.uuid4().hex[:10]}"
    await session_service.create_session(
        app_name="aegisflow_patterns",
        user_id=f"{dispute.tenant_id}:{dispute.role}",
        session_id=session_id,
        state={"dispute_input": dispute.model_dump()},
    )

    runner = Runner(
        app_name="aegisflow_patterns",
        agent=workflow_agent,
        session_service=session_service,
    )

    # Drive the real ADK async event loop to completion
    user_msg = types.Content(role="user", parts=[types.Part.from_text(text=dispute.query)])
    async for _event in runner.run_async(
        user_id=f"{dispute.tenant_id}:{dispute.role}",
        session_id=session_id,
        new_message=user_msg,
    ):
        pass

    # Inspect the finalized session state committed by ADK's `EventActions.state_delta`
    final_session = await session_service.get_session(
        app_name="aegisflow_patterns",
        user_id=f"{dispute.tenant_id}:{dispute.role}",
        session_id=session_id,
    )
    assert final_session is not None
    state: dict[str, Any] = final_session.state

    decision = DecisionOutcome.model_validate(state["decision_outcome"])
    audit_history = [CriticAuditResult.model_validate(item) for item in state.get("audit_history", [])]
    total_ms = round((time.perf_counter() - start_ts) * 1000, 1)

    return WorkflowPatternResult(
        framework="google_adk",
        final_answer=str(state["final_answer"]),
        status=state["final_status"],
        critic_passed=bool(state["critic_passed"]),
        failed_closed=bool(state["failed_closed"]),
        reflection_iterations=len(audit_history),
        parallel_triage_ms=float(state["parallel_triage_ms"]),
        sum_branch_ms=float(state["sum_branch_ms"]),
        total_ms=total_ms,
        citations=list(decision.required_citations) if not state["failed_closed"] else [],
        audit_history=audit_history,
        decision=decision,
    )


# ---------------------------------------------------------------------------
# CLI SELF-TEST: Proves Parallel Speedup + Critic-Refiner Repair + Fail-Closed
# ---------------------------------------------------------------------------
async def _run_self_test() -> None:
    print("=" * 84)
    print("AEGISFLOW — GOOGLE ADK WORKFLOW PATTERNS SELF-TEST (Parallel + Loop + Sequential)")
    print("=" * 84)

    # Scenario 1: ParallelAgent Fan-Out / Gather speedup (100ms policy + 100ms account)
    async def slow_policy(d: DisputeInput) -> PolicyEvidence:
        return await default_policy_fetcher(d, simulated_delay_s=0.10)

    async def slow_account(d: DisputeInput) -> AccountEvidence:
        return await default_account_fetcher(d, simulated_delay_s=0.10)

    mx_dispute = DisputeInput(
        query="Me cobraron doble la factura INV-4821 por $180 USD en mi cuenta ACC-MX-1001.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-MX-1001",
        invoice_number="INV-4821",
        language="es",
    )
    r1 = await run_adk_dispute_workflow(
        mx_dispute,
        policy_fetcher=slow_policy,
        account_fetcher=slow_account,
    )
    print(
        f"\n[1] ParallelAgent Fan-Out (MX $180 Auto-Refund):"
        f"\n    Status={r1.status} | Iterations={r1.reflection_iterations} | CriticPassed={r1.critic_passed}"
        f"\n    Sum of sequential branches={r1.sum_branch_ms:.1f} ms vs. Parallel wall-clock={r1.parallel_triage_ms:.1f} ms"
        f"\n    Answer: {r1.final_answer}"
    )

    # Scenario 2: LoopAgent Self-Reflection catching & repairing a defective BR $750 HITL draft!
    async def sloppy_then_fixed_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        if iteration == 1:
            # Defective Iteration 1: falsely claims refund executed + omits citation + omits APR ID!
            return "Seu reembolso foi executado com sucesso hoje!"
        # Iteration 2: Refiner reads `critic_feedback` and repairs every violation!
        return await default_compliant_draft_generator(dispute, decision, critic_feedback, iteration)

    br_dispute = DisputeInput(
        query="Fui cobrado duas vezes na fatura INV-9012 ($750 USD) na conta ACC-BR-2002.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-BR-2002",
        invoice_number="INV-9012",
        language="pt",
    )
    r2 = await run_adk_dispute_workflow(
        br_dispute,
        draft_generator=sloppy_then_fixed_generator,
        max_reflection_iterations=3,
    )
    print(
        f"\n[2] LoopAgent Self-Reflection Repair (BR $750 HITL Pause):"
        f"\n    Status={r2.status} | Iterations={r2.reflection_iterations}/3 (early exit via escalate=True!)"
        f"\n    Iter 1 violations: {r2.audit_history[0].violations}"
        f"\n    Iter 2 violations: {r2.audit_history[1].violations} -> PASSED!"
        f"\n    Answer: {r2.final_answer}"
    )

    # Scenario 3: Bounded Loop Fail-Closed when draft remains unfixable
    async def permanently_broken_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        _ = (dispute, decision, critic_feedback, iteration)
        return "Refund approved with fake tag [INVENTED-99 §9 p.9]!"

    r3 = await run_adk_dispute_workflow(
        mx_dispute,
        draft_generator=permanently_broken_generator,
        max_reflection_iterations=2,
    )
    print(
        f"\n[3] Fail-Closed Safety Net (Unfixable Draft):"
        f"\n    Status={r3.status} | FailedClosed={r3.failed_closed} | Iterations={r3.reflection_iterations}/2"
        f"\n    Answer: {r3.final_answer}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Google ADK multi-agent patterns self-test.")
    parser.add_argument("--self-test", action="store_true", help="Execute offline pattern checks.")
    cli_args = parser.parse_args()
    if cli_args.self_test:
        asyncio.run(_run_self_test())
    else:
        parser.print_help()
