"""Offline Unit Tests for Side-by-Side LangGraph `StateGraph` Comparison (`tests/test_langgraph_comparison.py`).

Verifies 1:1 behavioral parity between Google ADK (`patterns.py`) and LangGraph (`langgraph_comparison.py`)
plus LangGraph's native checkpointed `interrupt()` / `Command(resume=...)` HITL lifecycle:
  1. Apples-to-apples parity across Parallel Fan-Out, Governed Decision, and Bounded Self-Reflection.
  2. Explicit cyclic conditional edge fails closed at `max_iterations`.
  3. Native `interrupt()` + `MemorySaver` pauses on > $500 refunds and resumes on supervisor approval
     WITHOUT recomputing earlier parallel triage nodes (verified via call counters!).
  4. Native `interrupt()` supervisor rejection moves $0 and abstains cleanly.
  5. Small auto-refunds (<= $500) bypass the HITL interrupt cleanly.
"""

import asyncio

import pytest

# Gracefully skip if running inside a lean production container built strictly from `requirements.txt`
pytest.importorskip("langgraph")

from services.agent_orchestrator.langgraph_comparison import (
    build_langgraph_dispute_workflow,
    run_langgraph_dispute_workflow,
    run_langgraph_hitl_interrupt_lifecycle,
)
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


def test_langgraph_and_google_adk_produce_identical_outcomes() -> None:
    """Prove 1:1 behavioral parity across Google ADK and LangGraph on the exact same dispute."""

    async def delayed_policy(d: DisputeInput) -> PolicyEvidence:
        return await default_policy_fetcher(d, simulated_delay_s=0.10)

    async def delayed_account(d: DisputeInput) -> AccountEvidence:
        return await default_account_fetcher(d, simulated_delay_s=0.10)

    async def sloppy_then_fixed(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        if iteration == 1:
            return "Seu reembolso foi executado com sucesso hoje!"
        return await default_compliant_draft_generator(dispute, decision, critic_feedback, iteration)

    async def _run_both() -> tuple:
        adk_res = await run_adk_dispute_workflow(
            _br_hitl_dispute(),
            policy_fetcher=delayed_policy,
            account_fetcher=delayed_account,
            draft_generator=sloppy_then_fixed,
            max_reflection_iterations=3,
        )
        lg_res = await run_langgraph_dispute_workflow(
            _br_hitl_dispute(),
            policy_fetcher=delayed_policy,
            account_fetcher=delayed_account,
            draft_generator=sloppy_then_fixed,
            max_reflection_iterations=3,
        )
        return adk_res, lg_res

    adk_res, lg_res = asyncio.run(_run_both())

    # Exact functional parity across frameworks
    assert adk_res.framework == "google_adk"
    assert lg_res.framework == "langgraph"
    assert adk_res.status == lg_res.status == "PENDING_HITL_APPROVAL"
    assert adk_res.critic_passed is lg_res.critic_passed is True
    assert adk_res.reflection_iterations == lg_res.reflection_iterations == 2
    assert adk_res.audit_history[0].violations == lg_res.audit_history[0].violations
    assert adk_res.final_answer == lg_res.final_answer

    # Both frameworks achieved true parallel fan-out speedup (~100ms vs ~200ms sequential)
    assert adk_res.parallel_triage_ms < adk_res.sum_branch_ms * 0.75
    assert lg_res.parallel_triage_ms < lg_res.sum_branch_ms * 0.75


def test_langgraph_cyclic_edge_fails_closed_at_max_iterations() -> None:
    """Prove explicit cyclic conditional edge terminates cleanly at `max_iterations`."""

    async def broken_generator(
        dispute: DisputeInput,
        decision: DecisionOutcome,
        critic_feedback: str | None,
        iteration: int,
    ) -> str:
        _ = (dispute, decision, critic_feedback, iteration)
        return "Unverified reply with [FAKE-TAG-00 §0 p.0]"

    res = asyncio.run(
        run_langgraph_dispute_workflow(
            _mx_dispute(),
            draft_generator=broken_generator,
            max_reflection_iterations=2,
        )
    )

    assert res.critic_passed is False
    assert res.failed_closed is True
    assert res.status == "ABSTAINED"
    assert res.reflection_iterations == 2
    assert res.citations == []
    assert res.final_answer == FAIL_CLOSED_MESSAGE


def test_langgraph_native_hitl_interrupt_approve_resumes_without_recomputing_triage() -> None:
    """Prove `interrupt()` freezes state on >$500 and resumes via `Command(resume=...)` once."""
    counts = {"policy": 0, "account": 0}

    async def counted_policy(d: DisputeInput) -> PolicyEvidence:
        counts["policy"] += 1
        return await default_policy_fetcher(d, simulated_delay_s=0.01)

    async def counted_account(d: DisputeInput) -> AccountEvidence:
        counts["account"] += 1
        return await default_account_fetcher(d, simulated_delay_s=0.01)

    paused_ticket, resumed_res = asyncio.run(
        run_langgraph_hitl_interrupt_lifecycle(
            _br_hitl_dispute(),
            approved=True,
            supervisor_id="sup-br-99",
            policy_fetcher=counted_policy,
            account_fetcher=counted_account,
        )
    )

    # Phase 1 paused with exact ticket details
    assert paused_ticket["policy_code"] == "BR-310-H"
    assert paused_ticket["amount_usd"] == 750.0
    assert str(paused_ticket["approval_id"]).startswith("APR-")

    # Phase 2 resumed into EXECUTED without re-running parallel triage!
    assert resumed_res.status == "EXECUTED"
    assert resumed_res.critic_passed is True
    assert resumed_res.decision.refund_id and resumed_res.decision.refund_id.startswith("REF-HITL-")
    assert resumed_res.decision.refund_id in resumed_res.final_answer
    assert counts["policy"] == 1
    assert counts["account"] == 1


def test_langgraph_native_hitl_interrupt_reject_moves_zero_dollars() -> None:
    """Prove supervisor rejection via `Command(resume={'approved': False})` moves $0."""
    paused_ticket, resumed_res = asyncio.run(
        run_langgraph_hitl_interrupt_lifecycle(
            _br_hitl_dispute(),
            approved=False,
            supervisor_id="sup-br-99",
        )
    )

    assert paused_ticket["amount_usd"] == 750.0
    assert resumed_res.status == "ABSTAINED"
    assert resumed_res.decision.refund_id is None
    assert resumed_res.final_answer == FAIL_CLOSED_MESSAGE


def test_langgraph_small_refund_skips_hitl_interrupt_cleanly() -> None:
    """Prove refunds <= $500 pass straight through `hitl_supervisor_node` without pausing."""
    compiled = build_langgraph_dispute_workflow(enable_hitl_interrupt=True)
    state = asyncio.run(
        compiled.ainvoke(
            {"dispute_input": _mx_dispute().model_dump(), "audit_history": []},
            config={"configurable": {"thread_id": "lg-no-hitl-mx-180"}},
        )
    )

    assert "__interrupt__" not in state
    assert state["final_status"] == "EXECUTED"
    assert state["critic_passed"] is True
