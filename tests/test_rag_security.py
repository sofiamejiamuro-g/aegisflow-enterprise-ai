"""Automated Security & Unit Test Suite for Module 1 (Zero-Trust Multilingual Hybrid RAG).

Why keep these tests 100% offline & deterministic ($0, <1 second)?
In production CI/CD (GitHub Actions), security isolation tests MUST run on every single
commit without needing live GCP credentials or paid API calls. We achieve this using:
- `tmp_path` (built-in pytest fixture): creates a clean temporary index folder per test.
- `monkeypatch` (built-in pytest fixture): safely swaps network clients with deterministic fakes.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from services.rag_mcp.models import CallerClaims, DocumentChunk, RetrievedChunk
from services.rag_mcp.retriever import (
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from services.rag_mcp.synthesizer import GroundedSynthesizer


# ---------------------------------------------------------------------------
# SHARED TEST FIXTURE: Build a Mini Multi-Tenant / Multi-Role Local Index
# ---------------------------------------------------------------------------
@pytest.fixture
def isolated_retriever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HybridRetriever:
    """Create a deterministic HybridRetriever over 4 chunks spanning 2 tenants & 3 role tiers."""
    # Provide safe dummy env vars so CI passes even without a local `.env` file
    monkeypatch.setenv("GCP_PROJECT_ID", "test-sandbox")
    monkeypatch.setenv("GCP_LOCATION", "us-central1")
    monkeypatch.setenv("GCP_LLM_LOCATION", "global")

    # Prevent `genai.Client(...)` from attempting live GCP ADC auth during offline unit tests
    monkeypatch.setattr("services.rag_mcp.retriever.genai.Client", lambda **kwargs: SimpleNamespace())

    chunks = [
        # 1. Tenant A — Public customer-visible Mexico policy
        DocumentChunk(
            chunk_id="MX-POL-01__struct__p2__c1",
            doc_id="MX-POL-01",
            title="Política de Disputas (México)",
            section="§2.1 Umbrales de Reembolso",
            page_number=2,
            language="es",
            tenant_id="tenant_a",
            allowed_roles=["customer", "analyst", "underwriter", "auditor"],
            content="MX-402-A Hasta $500 USD automático. MX-402-B $500.01 a $5,000 USD requiere HITL.",
            has_table=True,
        ),
        # 2. Tenant A — RESTRICTED Underwriter/Auditor only (customers MUST NEVER see!)
        DocumentChunk(
            chunk_id="INT-UW-04__struct__p1__c1",
            doc_id="INT-UW-04",
            title="CONFIDENTIAL Underwriting Risk Matrix",
            section="§1.2 Override Authority Matrix",
            page_number=1,
            language="en",
            tenant_id="tenant_a",
            allowed_roles=["underwriter", "auditor"],
            content="Internal Risk Score (IRS) >= 780 triggers $0 Manual Freeze on automated payouts.",
            has_table=True,
        ),
        # 3. Tenant A — RESTRICTED Analyst/Underwriter/Auditor only (customers MUST NEVER see!)
        DocumentChunk(
            chunk_id="INT-COMP-05__struct__p1__c1",
            doc_id="INT-COMP-05",
            title="INTERNO Auditoría PII",
            section="§1.1 Redacción PII",
            page_number=1,
            language="es",
            tenant_id="tenant_a",
            allowed_roles=["analyst", "underwriter", "auditor"],
            content="Redacción obligatoria de PAN, CURP, RFC y SSN con [REDACTED_PII].",
            has_table=False,
        ),
        # 4. Tenant B — COMPLETELY SEPARATE COMPANY (Tenant A MUST NEVER see!)
        DocumentChunk(
            chunk_id="TENANT-B-06__struct__p1__c1",
            doc_id="TENANT-B-06",
            title="Horizon Bank VIP Fee Schedule",
            section="§1.1 Horizon Bank Autonomous Refund Cap",
            page_number=1,
            language="en",
            tenant_id="tenant_b",
            allowed_roles=["customer", "analyst", "underwriter", "auditor"],
            content="Horizon Bank VIP tier B-999 grants an autonomous refund cap of $1,200 USD.",
            has_table=True,
        ),
    ]

    # Write temporary `chunks.json` + unit-length 4-dim vectors to `tmp_path/structure_aware/`
    strategy_dir = tmp_path / "structure_aware"
    strategy_dir.mkdir(parents=True, exist_ok=True)
    (strategy_dir / "chunks.json").write_text(
        json.dumps([c.model_dump() for c in chunks], ensure_ascii=False),
        encoding="utf-8",
    )

    # Distinct unit vectors so every chunk has non-zero similarity to a deterministic test query vector
    embeddings = np.array(
        [
            [0.9, 0.2, 0.1, 0.1],
            [0.2, 0.9, 0.1, 0.1],
            [0.1, 0.2, 0.9, 0.1],
            [0.1, 0.1, 0.2, 0.9],
        ],
        dtype=np.float32,
    )
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    np.save(strategy_dir / "embeddings.npy", embeddings)

    retriever = HybridRetriever(strategy="structure_aware", backend="local", index_root=tmp_path)

    # Swap `embed_query` with a fast deterministic vector aligned toward all 4 dimensions
    # so unauthorized chunks would rank HIGH if pre-filtering ever failed!
    def _fake_embed_query(_query: str) -> np.ndarray:
        vec = np.array([0.4, 0.6, 0.5, 0.7], dtype=np.float32)
        return vec / np.linalg.norm(vec)

    monkeypatch.setattr(retriever, "embed_query", _fake_embed_query)
    return retriever


# ---------------------------------------------------------------------------
# TEST 1: Data Contract Enforcement (`models.py`)
# ---------------------------------------------------------------------------
def test_caller_claims_blocks_invalid_role_and_empty_tenant() -> None:
    """Pydantic must reject unauthorized role names and blank tenant IDs immediately."""
    with pytest.raises(ValidationError):
        CallerClaims(user_id="u1", tenant_id="tenant_a", role="superadmin")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        CallerClaims(user_id="u1", tenant_id="", role="customer")


def test_document_chunk_vertex_restricts_format() -> None:
    """DocumentChunk.to_vertex_restricts() must match Vertex AI Vector Search JSONL schema."""
    chunk = DocumentChunk(
        chunk_id="INT-UW-04__p1__c1",
        doc_id="INT-UW-04",
        title="Risk Matrix",
        section="§1.1",
        page_number=1,
        language="en",
        tenant_id="tenant_a",
        allowed_roles=["underwriter", "auditor"],
        content="IRS >= 780 is HIGH-RISK.",
    )
    assert chunk.citation_label() == "[INT-UW-04 §1.1 p.1]"
    assert chunk.to_vertex_restricts() == [
        {"namespace": "tenant_id", "allow": ["tenant_a"]},
        {"namespace": "allowed_role", "allow": ["underwriter", "auditor"]},
    ]


# ---------------------------------------------------------------------------
# TEST 2: Policy-Code BM25 Tokenizer & RRF Math (`retriever.py`)
# ---------------------------------------------------------------------------
def test_bm25_tokenizer_preserves_accents_and_expands_policy_codes() -> None:
    """Tokenizer must strip punctuation, keep ES/PT accents, and expand hyphenated codes."""
    tokens = tokenize_for_bm25("¿Aplica código MX-402-B ($500) en alçadas?")
    assert "código" in tokens
    assert "alçadas" in tokens
    assert "$500" in tokens
    assert "mx-402-b" in tokens
    assert "mx-402" in tokens  # Parent code indexed automatically!


def test_rrf_rewards_consensus_across_retrievers() -> None:
    """A chunk ranked high by BOTH dense & BM25 must outrank a single-list #1."""
    dense_list = ["chunk_a", "chunk_b", "chunk_c"]
    bm25_list = ["chunk_b", "chunk_d"]

    scores = reciprocal_rank_fusion([dense_list, bm25_list], k=60)
    # chunk_b is #2 in dense + #1 in BM25 -> 1/62 + 1/61 > chunk_a's 1/61
    assert scores["chunk_b"] > scores["chunk_a"]
    assert scores["chunk_b"] > scores["chunk_d"]


# ---------------------------------------------------------------------------
# TEST 3: Zero-Trust Role Isolation (Break-In Test #1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["dense_only", "hybrid"])
def test_zero_trust_role_isolation(isolated_retriever: HybridRetriever, mode: str) -> None:
    """A tenant_a customer MUST NEVER retrieve underwriter/analyst internal docs."""
    customer = CallerClaims(user_id="cust-1", tenant_id="tenant_a", role="customer")
    underwriter = CallerClaims(user_id="uw-1", tenant_id="tenant_a", role="underwriter")

    # Customer queries explicitly for the restricted IRS cutoff & PII audit rules
    cust_hits = isolated_retriever.search(
        "Internal Risk Score IRS 780 Manual Freeze CURP RFC REDACTED_PII",
        claims=customer,
        top_k=5,
        mode=mode,  # type: ignore[arg-type]
    )
    cust_doc_ids = {h.chunk.doc_id for h in cust_hits}
    assert "INT-UW-04" not in cust_doc_ids
    assert "INT-COMP-05" not in cust_doc_ids
    assert "TENANT-B-06" not in cust_doc_ids

    # Underwriter at tenant_a DOES retrieve INT-UW-04 cleanly (still never Tenant B!)
    uw_hits = isolated_retriever.search(
        "Internal Risk Score IRS 780 Manual Freeze",
        claims=underwriter,
        top_k=5,
        mode=mode,  # type: ignore[arg-type]
    )
    uw_doc_ids = {h.chunk.doc_id for h in uw_hits}
    assert "INT-UW-04" in uw_doc_ids
    assert "TENANT-B-06" not in uw_doc_ids


# ---------------------------------------------------------------------------
# TEST 4: Zero-Trust Cross-Tenant Isolation (Break-In Test #2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["dense_only", "hybrid"])
def test_zero_trust_cross_tenant_isolation(isolated_retriever: HybridRetriever, mode: str) -> None:
    """Tenant A & Tenant B MUST be 100% isolated; unknown tenants get zero chunks."""
    tenant_a_auditor = CallerClaims(user_id="aud-a", tenant_id="tenant_a", role="auditor")
    tenant_b_customer = CallerClaims(user_id="cust-b", tenant_id="tenant_b", role="customer")
    unknown_tenant = CallerClaims(user_id="ghost", tenant_id="tenant_z", role="underwriter")

    # Even a top-privilege Tenant A auditor CANNOT see Tenant B's Horizon Bank doc
    a_hits = isolated_retriever.search(
        "Horizon Bank VIP tier B-999 $1,200 autonomous refund cap",
        claims=tenant_a_auditor,
        top_k=5,
        mode=mode,  # type: ignore[arg-type]
    )
    assert all(h.chunk.tenant_id == "tenant_a" for h in a_hits)
    assert "TENANT-B-06" not in {h.chunk.doc_id for h in a_hits}

    # Tenant B customer sees ONLY Tenant B chunks (never Tenant A!)
    b_hits = isolated_retriever.search(
        "Horizon Bank VIP tier B-999 MX-402-B",
        claims=tenant_b_customer,
        top_k=5,
        mode=mode,  # type: ignore[arg-type]
    )
    assert len(b_hits) == 1
    assert b_hits[0].chunk.doc_id == "TENANT-B-06"

    # Unknown tenant fails closed with empty list immediately
    assert isolated_retriever.search("refund policy", claims=unknown_tenant, top_k=5, mode=mode) == []  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TEST 5: Synthesizer Gate 1 (Pre-LLM Fail-Closed — 0 Tokens Spent!)
# ---------------------------------------------------------------------------
def test_synthesizer_gate1_abstains_without_calling_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 must abstain with 0 LLM tokens when chunks are empty or rerank_score < 0.55."""
    monkeypatch.setenv("GCP_PROJECT_ID", "test-sandbox")

    # Fake LLM client that FAILS THE TEST if `generate_content` is ever accidentally called!
    def _forbidden_llm_call(**_kwargs):
        raise AssertionError("Gate 1 should have blocked BEFORE calling Gemini!")

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=_forbidden_llm_call))
    monkeypatch.setattr("services.rag_mcp.synthesizer.genai.Client", lambda **kwargs: fake_client)

    synth = GroundedSynthesizer(min_rerank_score=0.55)

    # Case A: Empty authorized chunks -> abstains immediately
    ans_empty = synth.synthesize("What is the refund cap?", retrieved=[])
    assert ans_empty.abstained is True
    assert ans_empty.abstain_reason == "no_authorized_chunks"
    assert ans_empty.prompt_tokens == 0

    # Case B: Low rerank score (0.455 < 0.55, like Demo 4A) -> abstains immediately
    dummy_chunk = DocumentChunk(
        chunk_id="MX-POL-01__p2__c1",
        doc_id="MX-POL-01",
        title="MX Policy",
        section="§2.1",
        page_number=2,
        language="es",
        tenant_id="tenant_a",
        allowed_roles=["customer"],
        content="Hasta $500 USD.",
    )
    low_hit = RetrievedChunk(chunk=dummy_chunk, rrf_score=0.032, rerank_score=0.455)
    ans_low = synth.synthesize("What is Horizon Bank B-999 cap?", retrieved=[low_hit])
    assert ans_low.abstained is True
    assert "low_rerank_score" in (ans_low.abstain_reason or "")
    assert ans_low.prompt_tokens == 0


# ---------------------------------------------------------------------------
# TEST 6: Synthesizer Gate 2 (Blocks Hallucinated Citations & Low Confidence!)
# ---------------------------------------------------------------------------
def test_synthesizer_gate2_blocks_fabricated_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 2 must flip to fail-closed abstention if Gemini invents a fake citation tag."""
    monkeypatch.setenv("GCP_PROJECT_ID", "test-sandbox")

    fake_llm_json = json.dumps(
        {
            "answer": "The refund limit is $9,999 [FAKE-DOC §9.9 p.99].",
            "citations": ["[FAKE-DOC §9.9 p.99]"],  # NOT in retrieved chunks!
            "groundedness_confidence": 0.95,
            "sufficient_evidence": True,
        }
    )
    fake_response = SimpleNamespace(
        text=fake_llm_json,
        usage_metadata=SimpleNamespace(
            prompt_token_count=200,
            cached_content_token_count=0,
            candidates_token_count=30,
        ),
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_kwargs: fake_response)
    )
    monkeypatch.setattr("services.rag_mcp.synthesizer.genai.Client", lambda **kwargs: fake_client)

    synth = GroundedSynthesizer(min_rerank_score=0.55, min_groundedness=0.85)
    valid_chunk = DocumentChunk(
        chunk_id="MX-POL-01__p2__c1",
        doc_id="MX-POL-01",
        title="MX Policy",
        section="§2.1",
        page_number=2,
        language="es",
        tenant_id="tenant_a",
        allowed_roles=["customer"],
        content="Hasta $500 USD.",
    )
    high_hit = RetrievedChunk(chunk=valid_chunk, rrf_score=0.032, rerank_score=0.95)

    ans = synth.synthesize("What is the refund cap?", retrieved=[high_hit])
    assert ans.abstained is True
    assert ans.abstain_reason == "missing_verified_citations"
    assert ans.citations == []
