"""Side-by-Side LangGraph `StateGraph` Comparison (`services/agent_orchestrator/langgraph_comparison.py`).

Why this module exists alongside `services/agent_orchestrator/patterns.py`:
--------------------------------------------------------------------------
Both modules execute the **EXACT SAME AegisFlow Enterprise Dispute Workflow** using the exact
same domain rules (`compute_governed_decision`) and deterministic Compliance Critic
(`audit_compliance_draft`) so reviewers can compare **Google ADK** and **LangGraph** apples to
apples on real runnable code:

  Pattern                     | Google ADK (`patterns.py`)              | LangGraph (`langgraph_comparison.py`)
  ----------------------------|-----------------------------------------|-------------------------------------------
  Shared State                | `session.state` via `state_delta`       | Typed `DisputeGraphState(TypedDict)` + reducers
  Parallel Fan-Out / Gather   | `ParallelAgent(sub_agents=[...])`       | Dual edges `START -> A, START -> B -> Join`
  Bounded Self-Reflection     | `LoopAgent` + `EventActions(escalate)`  | Explicit cyclic `add_conditional_edges(...)`
  Durable HITL (> $500)       | Explicit `HitlApprovalStore` (SQLite)   | Built-in `interrupt()` + `Checkpointer` + `Command(resume=...)`

Key FDE Architectural Note:
  - AegisFlow deploys **Google ADK** to Cloud Run (`requirements.txt`) for native Vertex AI,
    FastMCP, and synchronous A2A v1.0 integration with CX Agent Studio.
  - `langgraph` lives strictly in optional `requirements-patterns.txt` so production Docker
    images stay lean while preserving a runnable side-by-side reference for multi-framework
    enterprise co-builds.

Usage:
  # Run offline LangGraph vs. Google ADK parity + HITL interrupt/resume self-test ($0):
  python -m services.agent_orchestrator.langgraph_comparison --self-test
"""

from __future__ import annotations

import argparse
import asyncio
import operator
import time
import uuid
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from services.agent_orchestrator.guardrails import AegisGuardrails
from services.agent_orchestrator.patterns import (
    AccountEvidence,
    AccountFetcher,
    CriticAuditResult,
    DecisionOutcome,
    DisputeInput,
    DraftGenerator,
    PolicyEvidence,
    PolicyFetcher,
    WorkflowPatternResult,
    WorkflowStatus,
    audit_compliance_draft,
    compute_governed_decision,
    default_account_fetcher,
    default_compliant_draft_generator,
    default_policy_fetcher,
    run_adk_dispute_workflow,
)
from services.rag_mcp.synthesizer import FAIL_CLOSED_MESSAGE


# ---------------------------------------------------------------------------
# TYPED LANGGRAPH STATE CONTRACT (Compare vs. ADK `session.state`)
# ---------------------------------------------------------------------------
class DisputeGraphState(TypedDict, total=False):
    """Explicit graph state schema managed by LangGraph's Pregel superstep engine.

    Notice `Annotated[list[dict[str, Any]], operator.add]` on `audit_history`:
    Instead of manually reading `list(state["audit_history"])` and appending (as in ADK's
    `session.state`), LangGraph applies the `operator.add` **reducer** automatically whenever
    a node returns `{"audit_history": [new_verdict]}`.
    """

    dispute_input: dict[str, Any]
    policy_evidence: dict[str, Any]
    account_evidence: dict[str, Any]
    decision_outcome: dict[str, Any]
    parallel_triage_ms: float
    sum_branch_ms: float
    draft_answer: str
    reflection_iteration: int
    critic_passed: bool
    critic_feedback: str | None
    audit_history: Annotated[list[dict[str, Any]], operator.add]
    supervisor_decision: dict[str, Any] | None
    final_answer: str
    final_status: WorkflowStatus
    failed_closed: bool


# ---------------------------------------------------------------------------
# LANGGRAPH `StateGraph` FACTORY (Fan-Out -> Gate -> Optional HITL -> Cyclic Loop)
# ---------------------------------------------------------------------------
def build_langgraph_dispute_workflow(
    *,
    policy_fetcher: PolicyFetcher | None = None,
    account_fetcher: AccountFetcher | None = None,
    draft_generator: DraftGenerator | None = None,
    max_reflection_iterations: int = 3,
    enable_hitl_interrupt: bool = False,
    checkpointer: Any | None = None,
) -> Any:
    """Compile a LangGraph `StateGraph` mirroring AegisFlow's ADK workflow 1-to-1.

    Graph topology:
      START ──┬──> policy_lookup  ──┐
              └──> account_lookup ──┴──> governed_decision
                                               │
                         (optional HITL pause) ├──> hitl_supervisor_interrupt (if > $500)
                                               ▼
                                        draft_or_refine <──────┐ ("retry" if failed & iter < max)
                                               │               │
                                               ▼               │
                                       compliance_critic ──────┘
                                          │         │
                                  ("pass")│         │("fail_closed" at max_iterations)
                                          ▼         ▼
                                finalize_approved  fail_closed_gate
                                          │         │
                                          └────┬────┘
                                               ▼
                                              END
    """
    resolved_policy_fn = policy_fetcher or default_policy_fetcher
    resolved_account_fn = account_fetcher or default_account_fetcher
    resolved_draft_fn = draft_generator or default_compliant_draft_generator
    guardrails = AegisGuardrails(backend="local")

    # -- NODE 1A: Policy RAG Branch (runs concurrently with Node 1B in Superstep 1!) --
    async def policy_lookup_node(state: DisputeGraphState) -> dict[str, Any]:
        dispute = DisputeInput.model_validate(state["dispute_input"])
        started_ts = time.perf_counter()
        evidence = await resolved_policy_fn(dispute)
        finished_ts = time.perf_counter()
        stamped = evidence.model_copy(
            update={
                "started_ts": started_ts,
                "finished_ts": finished_ts,
                "latency_ms": round((finished_ts - started_ts) * 1000, 1),
            }
        )
        return {"policy_evidence": stamped.model_dump()}

    # -- NODE 1B: Core Banking Branch (runs concurrently with Node 1A in Superstep 1!) --
    async def account_lookup_node(state: DisputeGraphState) -> dict[str, Any]:
        dispute = DisputeInput.model_validate(state["dispute_input"])
        started_ts = time.perf_counter()
        evidence = await resolved_account_fn(dispute)
        finished_ts = time.perf_counter()
        stamped = evidence.model_copy(
            update={
                "started_ts": started_ts,
                "finished_ts": finished_ts,
                "latency_ms": round((finished_ts - started_ts) * 1000, 1),
            }
        )
        return {"account_evidence": stamped.model_dump()}

    # -- NODE 2: Join / Gather + Deterministic Policy & Financial Threshold Gate --
    async def governed_decision_node(state: DisputeGraphState) -> dict[str, Any]:
        dispute = DisputeInput.model_validate(state["dispute_input"])
        policy = PolicyEvidence.model_validate(state["policy_evidence"])
        account = AccountEvidence.model_validate(state["account_evidence"])

        # Same exact overlapping wall-clock math used in `patterns.py` for 1:1 benchmarking
        earliest_start = min(policy.started_ts, account.started_ts)
        latest_finish = max(policy.finished_ts, account.finished_ts)
        parallel_triage_ms = round(max(0.0, latest_finish - earliest_start) * 1000, 1)

        decision = compute_governed_decision(dispute, policy, account)
        return {
            "decision_outcome": decision.model_dump(),
            "parallel_triage_ms": parallel_triage_ms,
            "sum_branch_ms": round(policy.latency_ms + account.latency_ms, 1),
            "reflection_iteration": 0,
            "critic_passed": False,
            "critic_feedback": None,
        }

    # -- OPTIONAL NODE 2B: Native LangGraph `interrupt()` HITL Breakpoint --
    # Compare with AegisFlow's production ADK `HitlApprovalStore`:
    #   - In ADK (`hitl_store.py`), we explicitly persist `ApprovalCheckpoint` in SQLite/Cloud SQL.
    #   - In LangGraph, calling `interrupt(payload)` freezes graph execution right here, persists
    #     full state to the `Checkpointer` (MemorySaver locally / PostgresSaver in prod), and
    #     later resumes THIS EXACT LINE when the supervisor calls `graph.ainvoke(Command(resume=...))`!
    async def hitl_supervisor_node(state: DisputeGraphState) -> dict[str, Any]:
        decision = DecisionOutcome.model_validate(state["decision_outcome"])
        if not enable_hitl_interrupt or decision.status != "PENDING_HITL_APPROVAL":
            return {}

        # Freeze graph and surface structured ticket payload to the Supervisor Ops Console
        supervisor_reply: dict[str, Any] = interrupt(
            {
                "approval_id": decision.approval_id,
                "policy_code": decision.policy_code,
                "amount_usd": decision.amount_usd,
                "rationale": decision.rationale,
            }
        )

        # Graph resumed! Transition decision based on supervisor's signed verdict
        approved = bool(supervisor_reply.get("approved", False))
        supervisor_id = str(supervisor_reply.get("supervisor_id", "unknown-supervisor"))
        if approved:
            refund_id = f"REF-HITL-{decision.approval_id[-6:] if decision.approval_id else 'OK'}"
            updated = decision.model_copy(
                update={
                    "status": "EXECUTED",
                    "refund_id": refund_id,
                    "rationale": f"Supervisor {supervisor_id} approved {decision.approval_id} -> {refund_id}.",
                }
            )
        else:
            updated = decision.model_copy(
                update={
                    "status": "ABSTAINED",
                    "required_citations": [],
                    "rationale": f"Supervisor {supervisor_id} rejected {decision.approval_id} ($0 moved).",
                }
            )
        return {
            "decision_outcome": updated.model_dump(),
            "supervisor_decision": supervisor_reply,
        }

    # -- NODE 3: Generator / Refiner Node (Inside Explicit Reflection Cycle) --
    async def draft_or_refine_node(state: DisputeGraphState) -> dict[str, Any]:
        dispute = DisputeInput.model_validate(state["dispute_input"])
        decision = DecisionOutcome.model_validate(state["decision_outcome"])
        feedback = state.get("critic_feedback")
        iteration = int(state.get("reflection_iteration", 0)) + 1

        draft = await resolved_draft_fn(dispute, decision, feedback, iteration)
        return {
            "draft_answer": draft,
            "reflection_iteration": iteration,
        }

    # -- NODE 4: Deterministic Compliance Critic Node --
    async def compliance_critic_node(state: DisputeGraphState) -> dict[str, Any]:
        dispute = DisputeInput.model_validate(state["dispute_input"])
        decision = DecisionOutcome.model_validate(state["decision_outcome"])
        draft = str(state.get("draft_answer", ""))
        iteration = int(state.get("reflection_iteration", 1))

        verdict = audit_compliance_draft(
            draft=draft,
            dispute=dispute,
            decision=decision,
            iteration=iteration,
            guardrails=guardrails,
        )
        # Note: returning a 1-element list appends via `operator.add` reducer automatically!
        return {
            "critic_passed": verdict.passed,
            "critic_feedback": verdict.feedback,
            "audit_history": [verdict.model_dump()],
        }

    # -- CONDITIONAL EDGE ROUTER (Replaces ADK's `LoopAgent` + `EventActions(escalate=True)`) --
    def route_after_critic(state: DisputeGraphState) -> Literal["pass", "retry", "fail_closed"]:
        if state.get("critic_passed"):
            return "pass"
        if int(state.get("reflection_iteration", 0)) < max_reflection_iterations:
            return "retry"
        return "fail_closed"

    # -- NODE 5A: Emit Approved Draft --
    async def finalize_approved_node(state: DisputeGraphState) -> dict[str, Any]:
        decision = DecisionOutcome.model_validate(state["decision_outcome"])
        return {
            "final_answer": str(state.get("draft_answer", "")),
            "final_status": decision.status,
            "failed_closed": False,
        }

    # -- NODE 5B: Fail-Closed Safety Net after `max_reflection_iterations` --
    async def fail_closed_gate_node(state: DisputeGraphState) -> dict[str, Any]:
        _ = state
        return {
            "final_answer": FAIL_CLOSED_MESSAGE,
            "final_status": "ABSTAINED",
            "failed_closed": True,
        }

    # -- WIRE THE EXPLICIT STATE GRAPH --
    graph = StateGraph(DisputeGraphState)
    graph.add_node("policy_lookup", policy_lookup_node)
    graph.add_node("account_lookup", account_lookup_node)
    graph.add_node("governed_decision", governed_decision_node)
    graph.add_node("hitl_supervisor", hitl_supervisor_node)
    graph.add_node("draft_or_refine", draft_or_refine_node)
    graph.add_node("compliance_critic", compliance_critic_node)
    graph.add_node("finalize_approved", finalize_approved_node)
    graph.add_node("fail_closed_gate", fail_closed_gate_node)

    # Parallel Fan-Out from START -> both read-only branches execute concurrently!
    graph.add_edge(START, "policy_lookup")
    graph.add_edge(START, "account_lookup")

    # Fan-In / Gather into the deterministic decision gate
    graph.add_edge("policy_lookup", "governed_decision")
    graph.add_edge("account_lookup", "governed_decision")

    # Optional HITL interrupt node -> enters bounded reflection loop
    graph.add_edge("governed_decision", "hitl_supervisor")
    graph.add_edge("hitl_supervisor", "draft_or_refine")
    graph.add_edge("draft_or_refine", "compliance_critic")

    # Explicit cyclic conditional edge (Pass -> finalize, Retry -> loop back, Maxed -> fail closed)
    graph.add_conditional_edges(
        "compliance_critic",
        route_after_critic,
        {
            "pass": "finalize_approved",
            "retry": "draft_or_refine",
            "fail_closed": "fail_closed_gate",
        },
    )

    graph.add_edge("finalize_approved", END)
    graph.add_edge("fail_closed_gate", END)

    # Checkpointer is mandatory when using `interrupt()`; MemorySaver works cleanly offline ($0)
    resolved_checkpointer = checkpointer or (MemorySaver() if enable_hitl_interrupt else None)
    return graph.compile(checkpointer=resolved_checkpointer)


def _state_to_result(state: dict[str, Any], total_ms: float) -> WorkflowPatternResult:
    """Convert finalized LangGraph state into the universal `WorkflowPatternResult` contract."""
    decision = DecisionOutcome.model_validate(state["decision_outcome"])
    audit_history = [CriticAuditResult.model_validate(item) for item in state.get("audit_history", [])]
    failed_closed = bool(state.get("failed_closed", False))

    return WorkflowPatternResult(
        framework="langgraph",
        final_answer=str(state["final_answer"]),
        status=state["final_status"],
        critic_passed=bool(state.get("critic_passed", False)),
        failed_closed=failed_closed,
        reflection_iterations=len(audit_history),
        parallel_triage_ms=float(state["parallel_triage_ms"]),
        sum_branch_ms=float(state["sum_branch_ms"]),
        total_ms=round(total_ms, 1),
        citations=list(decision.required_citations) if not failed_closed else [],
        audit_history=audit_history,
        decision=decision,
    )


async def run_langgraph_dispute_workflow(
    dispute: DisputeInput,
    *,
    policy_fetcher: PolicyFetcher | None = None,
    account_fetcher: AccountFetcher | None = None,
    draft_generator: DraftGenerator | None = None,
    max_reflection_iterations: int = 3,
) -> WorkflowPatternResult:
    """Run the non-blocking LangGraph workflow (1:1 parity with `run_adk_dispute_workflow`)."""
    start_ts = time.perf_counter()
    compiled = build_langgraph_dispute_workflow(
        policy_fetcher=policy_fetcher,
        account_fetcher=account_fetcher,
        draft_generator=draft_generator,
        max_reflection_iterations=max_reflection_iterations,
        enable_hitl_interrupt=False,
    )
    final_state = await compiled.ainvoke(
        {
            "dispute_input": dispute.model_dump(),
            "audit_history": [],
        }
    )
    elapsed_ms = (time.perf_counter() - start_ts) * 1000
    return _state_to_result(final_state, elapsed_ms)


async def run_langgraph_hitl_interrupt_lifecycle(
    dispute: DisputeInput,
    *,
    approved: bool,
    supervisor_id: str = "supervisor-latam-01",
    policy_fetcher: PolicyFetcher | None = None,
    account_fetcher: AccountFetcher | None = None,
    draft_generator: DraftGenerator | None = None,
) -> tuple[dict[str, Any], WorkflowPatternResult]:
    """Demonstrate LangGraph's native `interrupt()` + `MemorySaver` + `Command(resume=...)` HITL.

    Returns:
      `(interrupt_payload, final_result)` proving the graph truly paused mid-execution on a
      `> $500` refund, persisted its state under `thread_id`, and resumed cleanly after
      supervisor sign-off without recomputing Parallel Triage!
    """
    start_ts = time.perf_counter()
    checkpointer = MemorySaver()
    compiled = build_langgraph_dispute_workflow(
        policy_fetcher=policy_fetcher,
        account_fetcher=account_fetcher,
        draft_generator=draft_generator,
        enable_hitl_interrupt=True,
        checkpointer=checkpointer,
    )
    config = {"configurable": {"thread_id": f"lg-hitl-{uuid.uuid4().hex[:8]}"}}

    # Phase 1: Invoke until LangGraph hits `interrupt(...)` inside `hitl_supervisor_node`
    paused_state = await compiled.ainvoke(
        {
            "dispute_input": dispute.model_dump(),
            "audit_history": [],
        },
        config=config,
    )
    interrupts = paused_state.get("__interrupt__", [])
    interrupt_payload = dict(interrupts[0].value) if interrupts else {}

    # Phase 2: Hours later, Supervisor signs off -> resume the exact frozen checkpoint!
    resumed_state = await compiled.ainvoke(
        Command(resume={"approved": approved, "supervisor_id": supervisor_id}),
        config=config,
    )
    elapsed_ms = (time.perf_counter() - start_ts) * 1000
    return interrupt_payload, _state_to_result(resumed_state, elapsed_ms)


# ---------------------------------------------------------------------------
# CLI SELF-TEST: Apples-to-Apples Parity (Google ADK vs. LangGraph) + HITL Resume
# ---------------------------------------------------------------------------
async def _run_self_test() -> None:
    print("=" * 84)
    print("AEGISFLOW — GOOGLE ADK vs. LANGGRAPH `StateGraph` SIDE-BY-SIDE COMPARISON")
    print("=" * 84)

    async def slow_policy(d: DisputeInput) -> PolicyEvidence:
        return await default_policy_fetcher(d, simulated_delay_s=0.10)

    async def slow_account(d: DisputeInput) -> AccountEvidence:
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

    br_dispute = DisputeInput(
        query="Fui cobrado duas vezes na fatura INV-9012 ($750 USD) na conta ACC-BR-2002.",
        tenant_id="tenant_a",
        role="customer",
        account_id="ACC-BR-2002",
        invoice_number="INV-9012",
        language="pt",
    )

    adk_res = await run_adk_dispute_workflow(
        br_dispute,
        policy_fetcher=slow_policy,
        account_fetcher=slow_account,
        draft_generator=sloppy_then_fixed,
    )
    lg_res = await run_langgraph_dispute_workflow(
        br_dispute,
        policy_fetcher=slow_policy,
        account_fetcher=slow_account,
        draft_generator=sloppy_then_fixed,
    )

    print(
        f"\n[1] 1:1 Parity Check (BR $750 HITL + Parallel Fan-Out + Self-Reflection Repair):"
        f"\n    Google ADK : status={adk_res.status} | iters={adk_res.reflection_iterations} "
        f"| parallel={adk_res.parallel_triage_ms:.1f}ms (seq sum={adk_res.sum_branch_ms:.1f}ms)"
        f"\n    LangGraph  : status={lg_res.status} | iters={lg_res.reflection_iterations} "
        f"| parallel={lg_res.parallel_triage_ms:.1f}ms (seq sum={lg_res.sum_branch_ms:.1f}ms)"
        f"\n    Identical final answers? {adk_res.final_answer == lg_res.final_answer}"
    )

    # Native LangGraph HITL interrupt() -> Supervisor Approval -> Command(resume=...)
    paused_ticket, resumed_res = await run_langgraph_hitl_interrupt_lifecycle(
        br_dispute,
        approved=True,
        supervisor_id="sup-br-01",
    )
    print(
        f"\n[2] LangGraph Native `interrupt()` + `MemorySaver` HITL Pause/Resume:"
        f"\n    Paused Ticket : {paused_ticket}"
        f"\n    After Resume  : status={resumed_res.status} | refund_id={resumed_res.decision.refund_id}"
        f"\n    Final Answer  : {resumed_res.final_answer}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LangGraph vs. Google ADK self-test.")
    parser.add_argument("--self-test", action="store_true", help="Execute offline parity checks.")
    cli_args = parser.parse_args()
    if cli_args.self_test:
        asyncio.run(_run_self_test())
    else:
        parser.print_help()
