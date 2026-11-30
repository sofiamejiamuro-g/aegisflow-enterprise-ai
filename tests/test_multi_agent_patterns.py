"""Offline Unit Tests for Google ADK Multi-Agent Workflow Patterns (`tests/test_multi_agent_patterns.py`).

Verifies all three Google ADK deterministic workflow primitives (`ParallelAgent`, `LoopAgent`,
`SequentialAgent`) + `BaseAgent` compliance critics with $0 LLM spend:
  1. Parallel Fan-Out / Gather (`ParallelAgent`) genuinely overlaps async I/O.
  2. Bounded Self-Reflection (`LoopAgent` + `ComplianceCriticAgent`) catches missing citations,
     false refund-execution claims on `> $500` HITL tickets, fabricated citations, and leaked PII,
     feeds structured `critic_feedback` back to the Refiner, and exits early via `escalate=True`.
  3. Bounded `FailClosedGateAgent` terminates unfixable drafts safely at `max_iterations`.
  4. Deterministic financial policy gates (`INT-UW-04` risk freeze >= 780, unauthorized abstention).
"""

import asyncio
import warnings

import pytest

from services.agent_orchestrator.patterns import (
    AccountEvidence,
    DecisionOutcome,
    DisputeInput,
    PolicyEvidence,
    default_account_fetcher,
    default_compliant_draft_generator,
    default_policy_fetcher,
    run_adk_dispute_workflow,
)
from services.rag_mcp.synthesizer import FAIL_CLOSED_MESSAGE

# Google ADK 2.15.1 emits a DeprecationWarning noting ParallelAgent/LoopAgent/SequentialAgent
# are moving toward `google.adk.workflow.Workflow` (while noting Workflow cannot yet be nested
# as an LlmAgent sub-agent). Filter strictly that known ADK notice so pytest stays warning-clean.
pytestmark = pytest.mark.filterwarnings(
    "ignore:(ParallelAgent|LoopAgent|SequentialAgent) is deprecated in favor of Workflow:DeprecationWarning"
)


def _mx_dispute() -> DisputeInput:
    return DisputeInput(
        query="Me cobraron doble la factura INV-4821 por $180 USD en ACC-MX-1001.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-MX-1001",
        invoice_number="INV-4821",
        language="es",
    )


def _br_hitl_dispute() -> DisputeInput:
    return DisputeInput(
        query="Fui cobrado duas vezes na fatura INV-9012 ($750 USD) na conta ACC-BR-2002.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-BR-2002",
        invoice_number="INV-9012",
        language="pt",
    )


def test_parallel_agent_fanout_overlaps_io() -> None:
    """Prove `ParallelAgent` overlaps two 120ms branches rather than running sequentially (~240ms)."""

    async def delayed_policy(dispute: DisputeInput) -> PolicyEvidence:
        return await default_policy_fetcher(dispute, simulated_delay_s=0.12)

    async def delayed_account(dispute: DisputeInput) -> AccountEvidence:
        return await default_account_fetcher(dispute, simulated_delay_s=0.12)

    result = asyncio.run(
        run_adk_dispute_workflow(
            _mx_dispute(),
            policy_fetcher=delayed_policy,
            account_fetcher=delayed_account,
        )
    )

    assert result.framework == "google_adk"
    assert result.status == "EXECUTED"
    assert result.critic_passed is True
    assert result.failed_closed is False
    assert result.reflection_iterations == 1
    assert "[MX-POL-01 §2.1 p.2]" in result.final_answer
    assert result.decision.refund_id and result.decision.refund_id in result.final_answer
    # True concurrency proof: combined sequential time (~240ms) >> parallel wall-clock (~120ms)
    assert result.sum_branch_ms >= 220.0
    assert result.parallel_triage_ms < result.sum_branch_ms * 0.75


def test_loop_agent_self_reflection_repairs_hitl_hallucination_and_exits_early() -> None:
    """Prove Critic catches FALSE_EXECUTION_CLAIM on >$500 HITL, Refiner fixes it, and loop exits early."""
    observed_feedback: list[str | None] = []

    async def repairable_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        observed_feedback.append(critic_feedback)
        if iteration == 1:
            # Sloppy Iteration 1: claims refund already executed + omits citation & APR ticket ID!
            return "Seu reembolso foi executado com sucesso hoje!"
        return await default_compliant_draft_generator(dispute, decision, critic_feedback, iteration)

    result = asyncio.run(
        run_adk_dispute_workflow(
            _br_hitl_dispute(),
            draft_generator=repairable_generator,
            max_reflection_iterations=3,
        )
    )

    assert result.status == "PENDING_HITL_APPROVAL"
    assert result.critic_passed is True
    assert result.failed_closed is False
    # Early exit via `EventActions(escalate=True)` on Iteration 2 (Iteration 3 never runs!)
    assert result.reflection_iterations == 2
    assert len(result.audit_history) == 2

    # Iteration 1 failed with exact machine-readable audit codes
    iter1 = result.audit_history[0]
    assert iter1.passed is False
    assert "MISSING_CITATION" in iter1.violations
    assert "MISSING_APPROVAL_ID" in iter1.violations
    assert "FALSE_EXECUTION_CLAIM" in iter1.violations

    # Iteration 2 received actionable feedback and passed cleanly
    assert observed_feedback[0] is None
    assert observed_feedback[1] is not None and "REPAIR REQUIRED" in observed_feedback[1]
    assert result.audit_history[1].passed is True
    assert result.decision.approval_id and result.decision.approval_id in result.final_answer
    assert "[BR-POL-02 §2.1 p.2]" in result.final_answer


def test_loop_agent_catches_pii_leak_and_fabricated_citation() -> None:
    """Prove Critic integrates AegisGuardrails to reject raw Luhn PANs & invented `[...]` tags."""

    async def leaky_then_clean_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        if iteration == 1:
            # Leaks a Luhn-valid test Visa PAN + invents an unauthorized citation tag
            return (
                f"Tu reembolso ({decision.refund_id}) a la tarjeta 4532015112830366 fue "
                "aprobado según [MX-POL-01 §2.1 p.2] y [FAKE-POL-99 §9 p.9]."
            )
        return await default_compliant_draft_generator(dispute, decision, critic_feedback, iteration)

    result = asyncio.run(
        run_adk_dispute_workflow(
            _mx_dispute(),
            draft_generator=leaky_then_clean_generator,
            max_reflection_iterations=3,
        )
    )

    assert result.critic_passed is True
    assert result.reflection_iterations == 2
    assert "PII_LEAK_DETECTED" in result.audit_history[0].violations
    assert "FABRICATED_CITATION" in result.audit_history[0].violations
    assert "4532015112830366" not in result.final_answer
    assert "[FAKE-POL-99 §9 p.9]" not in result.final_answer


def test_bounded_loop_fails_closed_after_max_iterations() -> None:
    """Prove unfixable drafts terminate cleanly at `max_iterations` and fail closed."""

    async def permanently_broken_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        _ = (dispute, decision, critic_feedback, iteration)
        return "Wrong language reply missing everything [INVENTED-01 §1 p.1]"

    result = asyncio.run(
        run_adk_dispute_workflow(
            _mx_dispute(),
            draft_generator=permanently_broken_generator,
            max_reflection_iterations=2,
        )
    )

    assert result.critic_passed is False
    assert result.failed_closed is True
    assert result.status == "ABSTAINED"
    assert result.reflection_iterations == 2
    assert result.citations == []
    assert result.final_answer == FAIL_CLOSED_MESSAGE


def test_deterministic_underwriting_freeze_overrides_small_refund() -> None:
    """Prove `INT-UW-04` risk score >= 780 blocks auto-refund even when amount <= $500."""
    risk_dispute = DisputeInput(
        query="Please refund duplicate invoice INV-1111 ($220 USD) on ACC-RISK-9999.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-RISK-9999",
        invoice_number="INV-1111",
        language="en",
    )
    result = asyncio.run(run_adk_dispute_workflow(risk_dispute))

    assert result.status == "BLOCKED_HIGH_RISK"
    assert result.decision.refund_id is None
    assert result.decision.approval_id is None
    assert result.critic_passed is True
    assert result.failed_closed is False


def test_unauthorized_policy_branch_abstains_cleanly() -> None:
    """Prove ACL-blocked policy retrieval deterministically fails closed."""

    async def blocked_policy(dispute: DisputeInput) -> PolicyEvidence:
        _ = dispute
        return PolicyEvidence(authorized=False)

    # Silence only warnings inside explicit test helper call if invoked directly
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = asyncio.run(
            run_adk_dispute_workflow(
                _mx_dispute(),
                policy_fetcher=blocked_policy,
            )
        )

    assert result.status == "ABSTAINED"
    assert result.citations == []
    assert result.final_answer == FAIL_CLOSED_MESSAGE
