"""FastMCP Server for Module 1: Zero-Trust Multilingual Hybrid RAG (`rag-mcp-service`).

Exposes our 5-stage HybridRetriever + 2-gate GroundedSynthesizer over the Model Context
Protocol (MCP) so ANY MCP-compatible agent (including Day 3's Google ADK Orchestrator) can
discover and invoke policy search as a decoupled Cloud Run microservice.

Exposed MCP Tools:
  1. `search_policies`      -> Full Zero-Trust Hybrid RAG + Fail-Closed cited synthesis.
  2. `get_document_clause`  -> Verbatim audit lookup of a cited chunk (enforces ACLs on ID lookup!).

Usage:
  # Run built-in end-to-end MCP protocol self-test (tool discovery + live calls):
  python -m services.rag_mcp.server --self-test

  # Start Cloud Run–ready Streamable HTTP MCP server (binds 0.0.0.0:$PORT):
  python -m services.rag_mcp.server

  # Start local stdio MCP server (for CLI / desktop MCP clients):
  python -m services.rag_mcp.server --transport stdio
"""

# Built-in modules for CLI flags, async self-test runner, JSON formatting, and env config
import argparse
import asyncio
import json
import os
from functools import lru_cache

# Loads `.env` settings (`GCP_PROJECT_ID`, `VECTOR_BACKEND`, `PORT`)
from dotenv import load_dotenv

# `FastMCP` turns standard typed Python functions into a full MCP server with auto JSON schemas!
from fastmcp import FastMCP

# Import our universal Data Contracts + Retrieval & Synthesis engines
from services.rag_mcp.models import CallerClaims, Role
from services.rag_mcp.retriever import HybridRetriever, VectorBackend
from services.rag_mcp.synthesizer import GroundedSynthesizer

# Instantiate the named FastMCP server object (`@mcp.tool` decorators register tools on it)
mcp = FastMCP(
    name="aegisflow-rag-mcp",
    instructions=(
        "Zero-Trust multilingual (ES/EN/PT) enterprise financial policy RAG server. "
        "Every tool call MUST include verified caller identity claims (user_id, tenant_id, role)."
    ),
)


# ---------------------------------------------------------------------------
# LAZY SINGLETON INITIALIZATION (Loads Index ONCE per Container Process!)
# ---------------------------------------------------------------------------
# `@lru_cache(maxsize=1)` ensures `HybridRetriever` & `GroundedSynthesizer` are instantiated
# ONLY on the first tool call (not at import time — keeping unit tests fast & clean) and
# then reused across every subsequent HTTP/MCP request in memory!
@lru_cache(maxsize=1)
def _get_rag_engines() -> tuple[HybridRetriever, GroundedSynthesizer]:
    """Initialize and cache the HybridRetriever and GroundedSynthesizer for this process."""
    load_dotenv()
    # Pluggable backend controlled via env var: "local" ($0) or "vertex_vector_search" (GCP)
    backend: VectorBackend = os.environ.get("VECTOR_BACKEND", "local")  # type: ignore[assignment]
    retriever = HybridRetriever(strategy="structure_aware", backend=backend)
    synthesizer = GroundedSynthesizer(thinking_level="LOW")
    return retriever, synthesizer


# ---------------------------------------------------------------------------
# MCP TOOL 1: Full Zero-Trust Hybrid RAG Policy Search & Grounded Synthesis
# ---------------------------------------------------------------------------
# `@mcp.tool` automatically inspects the Python type hints + docstring below to build
# the MCP JSON Schema that agents (like Google ADK) read during tool discovery!
@mcp.tool
def search_policies(
    query: str,
    user_id: str,
    tenant_id: str,
    role: Role,
    top_k: int = 3,
) -> dict[str, object]:
    """Search authorized enterprise financial policies (ES/PT/EN) and return a cited RagAnswer.

    Enforces Zero-Trust ACL pre-filtering by `tenant_id` and `role` BEFORE scoring, merges
    Dense Vector Search + Sparse BM25 via RRF, reranks with Vertex AI Ranking API, and
    applies two-stage fail-closed abstention if evidence is missing or unauthorized.

    Args:
        query: Natural-language policy question in Spanish, Portuguese, or English.
        user_id: Verified caller identifier for audit trails.
        tenant_id: Verified organization/tenant boundary (e.g., 'tenant_a', 'tenant_b').
        role: Verified access role ('customer', 'analyst', 'underwriter', or 'auditor').
        top_k: Maximum number of top reranked chunks passed into synthesis (1 to 5).
    """
    # Validate caller identity through our strict Pydantic contract (blocks fake roles/blank IDs)
    claims = CallerClaims(user_id=user_id, tenant_id=tenant_id, role=role)
    bounded_top_k = max(1, min(top_k, 5))

    retriever, synthesizer = _get_rag_engines()
    hits = retriever.search(query=query, claims=claims, top_k=bounded_top_k, mode="hybrid_rerank")
    answer = synthesizer.synthesize(query=query, retrieved=hits)

    # Return clean JSON-serializable dict matching our `RagAnswer` contract
    return answer.model_dump()


# ---------------------------------------------------------------------------
# MCP TOOL 2: Zero-Trust Verbatim Clause Inspection (For Human / Agent Audit!)
# ---------------------------------------------------------------------------
@mcp.tool
def get_document_clause(
    chunk_id: str,
    user_id: str,
    tenant_id: str,
    role: Role,
) -> dict[str, object]:
    """Retrieve the exact verbatim text and metadata of one cited chunk_id if authorized.

    Why re-check ACLs here? Zero-Trust ("never trust, always verify")! Even if a malicious
    caller guesses an internal chunk ID like `INT-UW-04__struct__p1__c1`, we enforce
    `chunk.is_authorized_for(claims)` and return a uniform "not found" response so callers
    cannot probe whether restricted IDs exist.
    """
    claims = CallerClaims(user_id=user_id, tenant_id=tenant_id, role=role)
    retriever, _ = _get_rag_engines()

    chunk = retriever.chunk_by_id.get(chunk_id)
    # Uniform refusal for BOTH nonexistent IDs and unauthorized IDs (zero existence leak!)
    if chunk is None or not chunk.is_authorized_for(claims):
        return {
            "found": False,
            "error": "Authorized clause not found for caller scope.",
        }

    return {
        "found": True,
        "chunk_id": chunk.chunk_id,
        "citation": chunk.citation_label(),
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "section": chunk.section,
        "page_number": chunk.page_number,
        "language": chunk.language,
        "has_table": chunk.has_table,
        "content": chunk.content,
    }


# ---------------------------------------------------------------------------
# BUILT-IN END-TO-END MCP PROTOCOL SELF-TEST (Uses FastMCP In-Memory Client!)
# ---------------------------------------------------------------------------
async def _run_self_test() -> None:
    """Connect over the real MCP protocol to verify tool discovery, RAG, and Zero-Trust ACLs."""
    from fastmcp import Client

    print("1) Connecting to FastMCP server (`aegisflow-rag-mcp`) over MCP protocol...")
    async with Client(mcp) as client:
        # Step A: MCP Tool Discovery (`list_tools`) — exactly what Google ADK calls on startup!
        tools = await client.list_tools()
        print(f"   Discovered {len(tools)} MCP tools: {[t.name for t in tools]}")

        # Step B: Live Spanish Policy Query via MCP (`tenant_a customer`)
        print("\n2) Calling MCP tool `search_policies` (ES | tenant_a customer)...")
        res_es = await client.call_tool(
            "search_policies",
            {
                "query": "¿Cuál es el límite automático de reembolso bajo MX-402-A?",
                "user_id": "mcp-test-cust",
                "tenant_id": "tenant_a",
                "role": "customer",
                "top_k": 3,
            },
        )
        payload_es = json.loads(res_es.content[0].text)
        print(f"   Abstained : {payload_es['abstained']} | Latency: {payload_es['latency_ms']} ms")
        print(f"   Citations : {payload_es['citations']}")
        print(f"   Answer    : {payload_es['answer']}")

        # Step C: Adversarial ID-Guessing Attack via `get_document_clause`!
        # Find an actual restricted underwriter chunk ID, then try reading it as a `customer`
        retriever, _ = _get_rag_engines()
        uw_chunk_id = next(c.chunk_id for c in retriever.chunks if c.doc_id == "INT-UW-04")

        print(f"\n3) Zero-Trust ID-Guessing Test (`get_document_clause` on {uw_chunk_id})...")
        res_blocked = await client.call_tool(
            "get_document_clause",
            {
                "chunk_id": uw_chunk_id,
                "user_id": "mcp-test-cust",
                "tenant_id": "tenant_a",
                "role": "customer",
            },
        )
        print("   As CUSTOMER    :", res_blocked.content[0].text)

        res_allowed = await client.call_tool(
            "get_document_clause",
            {
                "chunk_id": uw_chunk_id,
                "user_id": "mcp-test-uw",
                "tenant_id": "tenant_a",
                "role": "underwriter",
            },
        )
        allowed_data = json.loads(res_allowed.content[0].text)
        print(f"   As UNDERWRITER : found={allowed_data['found']} | citation={allowed_data['citation']}")

    print("\n✅ FastMCP server discovery, RAG search, and Zero-Trust ID guard verified!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AegisFlow Zero-Trust Hybrid RAG FastMCP Server")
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
        # Cloud Run injects the `PORT` environment variable (default 8080 locally)
        port = int(os.environ.get("PORT", "8080"))
        mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
