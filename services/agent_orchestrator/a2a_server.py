"""Synchronous Agent-to-Agent (A2A SDK v1.x) Server for CX Agent Studio (CXAS) Interop.

Exposes the AegisFlow Google ADK Multi-Agent Orchestrator over the open A2A Protocol
(`/.well-known/agent-card.json` + JSON-RPC endpoint) for Pattern A deployments where
**CX Agent Studio (CXAS)** handles omnichannel Web / WhatsApp / Voice front-door UX
and delegates governed financial disputes via `RemoteAgentTool`:

  - **Critical 2026 CXAS Constraint:** CXAS's A2A `RemoteAgentTool` runs synchronously
    (no background polling loops on `TASK_STATE_SUBMITTED`). Therefore, this server
    uses **A2A SDK v1.x (`Task mode + blocking=True`)**, completing the full governed
    turn (`start_work` -> `add_artifact` -> `complete`) before returning.
  - **Unified Governance:** `AegisFlowA2aExecutor` delegates every A2A request into
    `AegisFlowOrchestrator.handle_turn(...)` so CXAS traffic inherits the EXACT SAME
    Ingress/Egress Guardrails, Zero-Trust identity claims, SQLite HITL > $500 pauses,
    and OpenTelemetry FinOps spans as direct FastAPI traffic.

Usage:
  # Verify AgentCard discovery & A2A routes offline ($0):
  python -m services.agent_orchestrator.a2a_server --self-test

  # Start Cloud Run-ready A2A server (binds 0.0.0.0:$PORT):
  python -m services.agent_orchestrator.a2a_server
"""

import argparse
import os
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from starlette.applications import Starlette

from services.agent_orchestrator.agent import AegisFlowOrchestrator
from services.rag_mcp.models import CallerClaims, Role

_VALID_ROLES: set[str] = {"customer", "analyst", "underwriter", "auditor"}


def _claims_from_a2a_context(context: RequestContext) -> CallerClaims:
    """Extract verified identity claims from A2A call metadata (never from chat text).

    In production CXAS deployments, verified session parameters / signed JWT headers
    (`tenant_id`, `role`, `user_id`) are propagated by the CXAS channel gateway.
    """
    meta: dict[str, Any] = dict(context.metadata or {})
    raw_role = str(meta.get("role", "customer")).lower()
    safe_role: Role = raw_role if raw_role in _VALID_ROLES else "customer"  # type: ignore[assignment]

    return CallerClaims(
        user_id=str(meta.get("user_id") or context.context_id or "cxas-session-user"),
        tenant_id=str(meta.get("tenant_id") or context.tenant or "tenant_a"),
        role=safe_role,
    )


class AegisFlowA2aExecutor(AgentExecutor):
    """A2A SDK v1.x executor running `AegisFlowOrchestrator` synchronously (`blocking=True`)."""

    def __init__(self, orchestrator: AegisFlowOrchestrator) -> None:
        self._orchestrator = orchestrator

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Execute one governed multilingual turn and complete the A2A Task synchronously."""
        task_id = context.task_id or "aegisflow-task"
        context_id = context.context_id or "aegisflow-ctx"
        updater = TaskUpdater(event_queue, task_id=task_id, context_id=context_id)

        await updater.start_work()
        user_text = (context.get_user_input() or "").strip()
        if not user_text:
            await updater.complete(
                message=updater.new_agent_message(
                    parts=[Part(text="No user query was provided in the A2A request.")]
                )
            )
            return

        claims = _claims_from_a2a_context(context)
        result = await self._orchestrator.handle_turn(
            query=user_text,
            claims=claims,
            session_id=context_id,
        )

        # Attach full structured JSON artifact (citations, approval_id, receipt, OTel trace)
        await updater.add_artifact(
            parts=[Part(text=result.model_dump_json())],
            name="aegisflow_turn_response",
        )
        # Complete synchronously with the egress-sanitized multilingual text response
        await updater.complete(
            message=updater.new_agent_message(parts=[Part(text=result.answer)])
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel an in-flight A2A task cleanly."""
        updater = TaskUpdater(
            event_queue,
            task_id=context.task_id or "aegisflow-task",
            context_id=context.context_id or "aegisflow-ctx",
        )
        await updater.cancel()


def create_a2a_app(
    *,
    host: str = "0.0.0.0",
    port: int = 8082,
    protocol: str = "http",
    orchestrator: AegisFlowOrchestrator | None = None,
) -> Starlette:
    """Build the Cloud Run-ready A2A Starlette application via Google ADK `to_a2a`."""
    orch = orchestrator or AegisFlowOrchestrator()
    return to_a2a(
        orch.root_agent,
        host=host,
        port=port,
        protocol=protocol,
        agent_executor_factory=lambda _runner: AegisFlowA2aExecutor(orch),
    )


def _run_self_test() -> None:
    """Verify A2A AgentCard auto-discovery (`/.well-known/agent-card.json`) offline ($0)."""
    from starlette.testclient import TestClient

    a2a_app = create_a2a_app(host="localhost", port=8082, protocol="http")
    with TestClient(a2a_app) as client:
        resp = client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
        card = resp.json()
        print("1) A2A AgentCard discovered at `/.well-known/agent-card.json` ✅")
        print(f"   Name        : {card.get('name')}")
        print(f"   Description : {card.get('description')}")
        skills = [s.get("name") or s.get("id") for s in card.get("skills", [])]
        print(f"   Skills ({len(skills)})  : {skills}")
        print(f"   Interfaces  : {card.get('supportedInterfaces') or card.get('supported_interfaces')}")

    print("\n✅ Synchronous A2A SDK v1.x server ready for CX Agent Studio (`RemoteAgentTool`)!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AegisFlow Synchronous A2A Server (CXAS Interop)")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify A2A AgentCard discovery offline and exit",
    )
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
    else:
        import uvicorn

        bind_port = int(os.environ.get("PORT", "8082"))
        public_host = os.environ.get("A2A_PUBLIC_HOST", "localhost")
        public_proto = os.environ.get("A2A_PUBLIC_PROTOCOL", "http")
        # On Cloud Run, the container binds internally to `$PORT` (8080), while external
        # HTTPS callers (such as CX Agent Studio) connect over standard HTTPS port 443.
        default_public_port = 443 if public_proto.lower() == "https" else bind_port
        public_port = int(os.environ.get("A2A_PUBLIC_PORT", str(default_public_port)))
        app = create_a2a_app(host=public_host, port=public_port, protocol=public_proto)
        uvicorn.run(app, host="0.0.0.0", port=bind_port)
