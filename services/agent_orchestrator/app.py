"""FastAPI HTTP Gateway for the AegisFlow Governed Multi-Agent Orchestrator.

Exposes AegisFlow for direct web/mobile portals, custom messaging webhooks, and
Cloud Run deployment (`--no-allow-unauthenticated` behind IAM/OIDC or Apigee X):

  - `GET /`                            -> Serves the interactive AegisFlow Ops Copilot Web UI
  - `POST /chat`                       -> Runs one governed multilingual ES/PT/EN turn
  - `GET /approvals`                   -> Lists tenant-scoped HITL (> $500) checkpoints
  - `POST /approvals/{id}/approve`     -> Supervisor approval resuming frozen RefundRequest
  - `POST /approvals/{id}/reject`      -> Supervisor rejection closing checkpoint ($0 moved)
  - `GET /ledger/refunds`              -> Read-only audit trail of executed refunds for tenant
  - `GET /healthz`                     -> Cloud Run liveness/readiness probe

Usage:
  uvicorn services.agent_orchestrator.app:app --host 0.0.0.0 --port 8080 --reload
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from services.agent_orchestrator.agent import AegisFlowOrchestrator, AgentTurnResponse
from services.agent_orchestrator.hitl_store import ApprovalCheckpoint, ApprovalStatus
from services.core_ops_mcp.server import _get_db as get_core_ops_db
from services.rag_mcp.models import CallerClaims, Role

STATIC_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(
    title="AegisFlow Enterprise AI Copilot",
    description=(
        "Governed multilingual (ES/PT/EN) financial operations multi-agent backend "
        "(Google ADK + FastMCP + Zero-Trust Hybrid RAG + SQLite HITL + Model Armor + OTel)."
    ),
    version="1.0.0",
)

# Configurable CORS so external web portals / portfolios can embed or call `/chat`.
# Defaults to "*" for sandbox demos; set `CORS_ALLOW_ORIGINS=https://your-site.com` in prod.
_raw_cors_origins = os.environ.get("CORS_ALLOW_ORIGINS", "*").strip()
_cors_origins = (
    ["*"]
    if _raw_cors_origins == "*"
    else [o.strip() for o in _raw_cors_origins.split(",") if o.strip()]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_orchestrator() -> AegisFlowOrchestrator:
    """Lazy singleton orchestrator initialized once per Cloud Run container lifecycle."""
    return AegisFlowOrchestrator()


OrchestratorDep = Annotated[AegisFlowOrchestrator, Depends(get_orchestrator)]


# ---------------------------------------------------------------------------
# REQUEST CONTRACTS
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """Incoming chat payload (in production, tenant_id & role come from verified JWT headers)."""

    query: str = Field(..., min_length=1, description="User message in ES, PT, or EN")
    user_id: str = Field(default="demo-user-01", min_length=1)
    tenant_id: str = Field(default="tenant_a", min_length=1)
    role: Role = Field(default="customer")
    session_id: str | None = Field(default=None)


class ApprovalDecisionRequest(BaseModel):
    """Supervisor approve/reject payload for resuming or closing a HITL checkpoint."""

    tenant_id: str = Field(..., min_length=1)
    reviewer_id: str = Field(..., min_length=1)
    note: str = Field(default="")


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_demo_ui() -> Any:
    """Serve the interactive AegisFlow Ops Copilot Web UI when available."""
    if STATIC_INDEX_HTML.exists():
        return FileResponse(STATIC_INDEX_HTML)
    return JSONResponse(
        {
            "service": "aegisflow-agent-orchestrator",
            "docs_url": "/docs",
            "health_url": "/healthz",
        }
    )


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Standard Cloud Run health check."""
    return {"status": "ok", "service": "aegisflow-agent-orchestrator"}


@app.post("/chat", response_model=AgentTurnResponse)
async def chat_turn(
    payload: ChatRequest,
    orchestrator: OrchestratorDep,
) -> AgentTurnResponse:
    """Execute one governed multilingual multi-agent turn with OTel FinOps trace."""
    claims = CallerClaims(
        user_id=payload.user_id,
        tenant_id=payload.tenant_id,
        role=payload.role,
    )
    return await orchestrator.handle_turn(
        query=payload.query,
        claims=claims,
        session_id=payload.session_id,
    )


@app.get("/approvals", response_model=list[ApprovalCheckpoint])
def list_approvals(
    tenant_id: Annotated[str, Query(min_length=1)],
    orchestrator: OrchestratorDep,
    status: Annotated[ApprovalStatus | None, Query()] = None,
) -> list[ApprovalCheckpoint]:
    """List tenant-scoped HITL approval checkpoints for the supervisor queue."""
    return orchestrator.hitl_store.list_checkpoints(tenant_id=tenant_id, status=status)


@app.post("/approvals/{approval_id}/approve", response_model=ApprovalCheckpoint)
async def approve_hitl(
    approval_id: str,
    decision: ApprovalDecisionRequest,
    orchestrator: OrchestratorDep,
) -> ApprovalCheckpoint:
    """Approve a PENDING > $500 checkpoint and resume idempotent refund execution."""
    try:
        return await orchestrator.approve_checkpoint(
            approval_id=approval_id,
            tenant_id=decision.tenant_id,
            reviewer_id=decision.reviewer_id,
            note=decision.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/approvals/{approval_id}/reject", response_model=ApprovalCheckpoint)
def reject_hitl(
    approval_id: str,
    decision: ApprovalDecisionRequest,
    orchestrator: OrchestratorDep,
) -> ApprovalCheckpoint:
    """Reject a PENDING > $500 checkpoint (zero money moves in the banking ledger)."""
    try:
        return orchestrator.reject_checkpoint(
            approval_id=approval_id,
            tenant_id=decision.tenant_id,
            reviewer_id=decision.reviewer_id,
            note=decision.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/ledger/refunds")
def list_ledger_refunds(
    tenant_id: Annotated[str, Query(min_length=1)],
) -> dict[str, Any]:
    """Return executed banking ledger refunds strictly scoped to `tenant_id`."""
    receipts = get_core_ops_db().list_refunds(tenant_id=tenant_id)
    return {
        "tenant_id": tenant_id,
        "count": len(receipts),
        "refunds": [r.model_dump() for r in receipts],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("services.agent_orchestrator.app:app", host="0.0.0.0", port=port)
