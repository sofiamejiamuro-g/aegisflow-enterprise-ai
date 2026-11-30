"""FastMCP Server for Module 2: Legacy Banking Core Operations (`aegisflow-core-ops-mcp`).

Exposes our SQLite-backed, tenant-isolated, idempotent banking ledger over the Model
Context Protocol (MCP) so BOTH Google ADK sub-agents and CX Agent Studio (CXAS) can
invoke identical read and governed-write banking tools as a decoupled Cloud Run service.

Architecture Tradeoff (Why MCP Here — and When a Plain REST API Is Also Valid):
- Why MCP in AegisFlow: Allows multiple AI runtimes (Google ADK + CX Agent Studio) to
  auto-discover schemas (`list_tools`) and share one tenant-isolated, idempotent governance
  boundary with zero duplicated wrapper code — and seamlessly switches between $0 in-process
  local tests and remote Cloud Run HTTPS (`CORE_OPS_MCP_URL`).
- When a standard REST API is the right choice: A plain REST/OpenAPI service is equally
  valid for single-runtime agents, traditional web/mobile frontends (see `app.py`), or
  organizations standardizing on Apigee-managed REST gateways without an MCP layer. In a
  real enterprise bank, this MCP server does NOT replace the legacy banking REST/mainframe
  API — it acts as a thin, governed AI-facing MCP adapter in front of it.

Exposed MCP Tools:
  1. `get_account`              -> Tenant-scoped account profile & Internal Risk Score.
  2. `list_transactions`        -> Tenant-scoped invoice/statement charges.
  3. `verify_duplicate_charge`  -> Deterministic SQL duplicate-billing check.
  4. `issue_refund`             -> Idempotent, policy-guarded refund execution.

Usage:
  # Run built-in end-to-end MCP protocol self-test (in-memory SQLite, $0):
  python -m services.core_ops_mcp.server --self-test

  # Start Cloud Run-ready Streamable HTTP MCP server (binds 0.0.0.0:$PORT):
  python -m services.core_ops_mcp.server

  # Start local stdio MCP server (for CLI / desktop MCP clients):
  python -m services.core_ops_mcp.server --transport stdio
"""

import argparse
import asyncio
import json
import os
from functools import lru_cache

from dotenv import load_dotenv
from fastmcp import FastMCP

from services.core_ops_mcp.db import DEFAULT_DB_PATH, CoreOpsDatabase
from services.core_ops_mcp.models import RefundRequest

mcp = FastMCP(
    name="aegisflow-core-ops-mcp",
    instructions=(
        "Zero-Trust multi-tenant enterprise banking ledger server. Every read and write "
        "tool requires a verified `tenant_id`. All refunds require a unique `idempotency_key` "
        "and enforce deterministic HITL (> $500) and INT-UW-04 (IRS >= 780) controls."
    ),
)


# ---------------------------------------------------------------------------
# LAZY SINGLETON DATABASE HANDLE (Initialized once per container process)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_db() -> CoreOpsDatabase:
    """Initialize and cache the CoreOpsDatabase instance for this process."""
    load_dotenv()
    db_path = os.environ.get("CORE_OPS_DB_PATH", str(DEFAULT_DB_PATH))
    return CoreOpsDatabase(db_path=db_path)


# ---------------------------------------------------------------------------
# MCP TOOL 1: Tenant-Scoped Account Lookup (Read)
# ---------------------------------------------------------------------------
@mcp.tool
def get_account(account_id: str, tenant_id: str) -> dict[str, object]:
    """Fetch a customer's bank account profile and Internal Risk Score within `tenant_id`.

    Returns a uniform `{"found": false}` for both nonexistent and cross-tenant account IDs
    to prevent existence leakage across tenants.
    """
    account = _get_db().get_account(account_id=account_id, tenant_id=tenant_id)
    if account is None:
        return {
            "found": False,
            "error": "Authorized account not found for caller tenant scope.",
        }
    data = account.model_dump()
    data["found"] = True
    data["high_risk_freeze"] = account.is_high_risk()
    return data


# ---------------------------------------------------------------------------
# MCP TOOL 2: Statement Transaction Listing (Read)
# ---------------------------------------------------------------------------
@mcp.tool
def list_transactions(account_id: str, tenant_id: str) -> dict[str, object]:
    """List all posted, disputed, and refunded ledger entries for `(account_id, tenant_id)`."""
    txs = _get_db().list_transactions(account_id=account_id, tenant_id=tenant_id)
    return {
        "account_id": account_id,
        "tenant_id": tenant_id,
        "count": len(txs),
        "transactions": [t.model_dump() for t in txs],
    }


# ---------------------------------------------------------------------------
# MCP TOOL 3: Deterministic Duplicate-Charge Verification (Read)
# ---------------------------------------------------------------------------
@mcp.tool
def verify_duplicate_charge(
    account_id: str,
    tenant_id: str,
    invoice_number: str,
) -> dict[str, object]:
    """Verify deterministically in SQL whether an invoice has 2+ identical POSTED charges."""
    result = _get_db().verify_duplicate_charge(
        account_id=account_id,
        tenant_id=tenant_id,
        invoice_number=invoice_number,
    )
    return result.model_dump()


# ---------------------------------------------------------------------------
# MCP TOOL 4: Idempotent, Policy-Guarded Refund Execution (Write)
# ---------------------------------------------------------------------------
@mcp.tool
def issue_refund(
    tenant_id: str,
    account_id: str,
    transaction_id: str,
    amount_usd: float,
    policy_code: str,
    reason: str,
    idempotency_key: str,
    approved_by: str | None = None,
) -> dict[str, object]:
    """Execute a governed, idempotent refund against the banking ledger.

    Args:
        tenant_id: Verified caller tenant boundary (e.g., 'tenant_a', 'tenant_b').
        account_id: Target bank account ID.
        transaction_id: Specific posted/disputed transaction ID to refund.
        amount_usd: Strictly positive refund amount in USD.
        policy_code: Cited policy code justifying the refund (e.g., 'MX-402-A').
        reason: Audit-trail explanation of why the refund is issued.
        idempotency_key: Unique caller-supplied key preventing double payouts on retries.
        approved_by: Optional human supervisor ID required for refunds > $500 USD.
    """
    req = RefundRequest(
        tenant_id=tenant_id,
        account_id=account_id,
        transaction_id=transaction_id,
        amount_usd=amount_usd,
        policy_code=policy_code,
        reason=reason,
        idempotency_key=idempotency_key,
        approved_by=approved_by,
    )
    receipt = _get_db().issue_refund(req)
    return receipt.model_dump()


# ---------------------------------------------------------------------------
# BUILT-IN END-TO-END MCP PROTOCOL SELF-TEST (In-Memory SQLite, $0)
# ---------------------------------------------------------------------------
async def _run_self_test() -> None:
    """Connect over the real MCP protocol to verify discovery, idempotency, HITL & ACLs."""
    from fastmcp import Client

    # Isolate self-test to an in-memory SQLite ledger so local disk DB stays untouched
    os.environ["CORE_OPS_DB_PATH"] = ":memory:"
    _get_db.cache_clear()

    print("1) Connecting to FastMCP server (`aegisflow-core-ops-mcp`) over MCP protocol...")
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print(f"   Discovered {len(tools)} MCP tools: {[t.name for t in tools]}")

        # 2. Mexico duplicate check + auto-refund + idempotent replay
        print("\n2) Mexico Duplicate Verification & Idempotent Auto-Refund (INV-4821, $180)...")
        dup_res = await client.call_tool(
            "verify_duplicate_charge",
            {"account_id": "ACC-MX-1001", "tenant_id": "tenant_a", "invoice_number": "INV-4821"},
        )
        dup_data = json.loads(dup_res.content[0].text)
        print(f"   is_duplicate={dup_data['is_duplicate']} | amount=${dup_data['duplicate_amount_usd']:.2f}")

        refund_args = {
            "tenant_id": "tenant_a",
            "account_id": "ACC-MX-1001",
            "transaction_id": "TX-MX-4821-2",
            "amount_usd": 180.0,
            "policy_code": "MX-402-A",
            "reason": "Confirmed duplicate charge on INV-4821",
            "idempotency_key": "mcp-selftest-mx-4821",
        }
        r1 = json.loads((await client.call_tool("issue_refund", refund_args)).content[0].text)
        r2 = json.loads((await client.call_tool("issue_refund", refund_args)).content[0].text)
        assert r1["status"] == "EXECUTED" and r1["replayed"] is False
        assert r2["status"] == "EXECUTED" and r2["replayed"] is True and r2["refund_id"] == r1["refund_id"]
        print(f"   1st call: status={r1['status']} | refund_id={r1['refund_id']} | replayed={r1['replayed']}")
        print(f"   2nd call: status={r2['status']} | refund_id={r2['refund_id']} | replayed={r2['replayed']}")

        # 3. Brazil > $500 HITL pause check
        print("\n3) Brazil High-Value Dispute (> $500 HITL Gate on INV-9012, $750)...")
        br_res = json.loads(
            (
                await client.call_tool(
                    "issue_refund",
                    {
                        "tenant_id": "tenant_a",
                        "account_id": "ACC-BR-2001",
                        "transaction_id": "TX-BR-9012-1",
                        "amount_usd": 750.0,
                        "policy_code": "BR-310-H",
                        "reason": "Cross-border fee dispute over auto cap",
                        "idempotency_key": "mcp-selftest-br-9012",
                    },
                )
            ).content[0].text
        )
        assert br_res["status"] == "PENDING_HITL_APPROVAL"
        print(f"   status={br_res['status']} | message={br_res['message']}")

        # 4. High-Risk IRS >= 780 Freeze + Cross-Tenant Isolation
        print("\n4) Underwriting Freeze (IRS 820) & Cross-Tenant Isolation Check...")
        hr_res = json.loads(
            (
                await client.call_tool(
                    "issue_refund",
                    {
                        "tenant_id": "tenant_a",
                        "account_id": "ACC-MX-9999",
                        "transaction_id": "TX-MX-7700-1",
                        "amount_usd": 250.0,
                        "policy_code": "MX-402-A",
                        "reason": "Refund on high-risk account",
                        "idempotency_key": "mcp-selftest-hr-7700",
                    },
                )
            ).content[0].text
        )
        assert hr_res["status"] == "BLOCKED_HIGH_RISK"
        print(f"   High-Risk IRS=820  : status={hr_res['status']}")

        cross_res = json.loads(
            (
                await client.call_tool(
                    "get_account",
                    {"account_id": "ACC-TB-5001", "tenant_id": "tenant_a"},
                )
            ).content[0].text
        )
        assert cross_res["found"] is False
        print(f"   Cross-Tenant Probe : {json.dumps(cross_res)}")

    print("\n✅ `aegisflow-core-ops-mcp` FastMCP discovery, idempotency, HITL & Zero-Trust verified!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AegisFlow Core Operations FastMCP Server")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "stdio"],
        default="streamable-http",
        help="MCP transport mode (default: streamable-http for Cloud Run)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in end-to-end MCP protocol verification and exit",
    )
    args = parser.parse_args()

    if args.self_test:
        asyncio.run(_run_self_test())
    elif args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        port = int(os.environ.get("PORT", "8081"))
        mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
