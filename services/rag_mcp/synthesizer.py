"""Grounded RAG Synthesizer with Fail-Closed Abstention & Vertex AI Context Caching.

This module implements FR-1.4 (Context Caching) and FR-1.5 (Strict Grounded Attribution)
for Module 1 (Zero-Trust Multilingual Hybrid RAG):

  1. Gate 1 (Pre-LLM Fail-Closed)  -> If zero chunks are authorized OR top rerank score < 0.55,
                                      abstain immediately (0 LLM tokens spent, 0 existence leak).
  2. Grounded Synthesis            -> Calls `gemini-3.8-flash` at `temperature=0.0` with a strict
                                      Pydantic LLM Contract (`SynthesisLLMOutput`) enforcing exact
                                      inline `[doc_id §sec p.X]` citations in the user's language.
  3. Gate 2 (Post-LLM Fail-Closed) -> Verifies every returned citation matches a retrieved chunk
                                      and checks `groundedness_confidence >= 0.85`.
  4. FinOps Telemetry & Caching    -> Captures latency_ms + prompt/cached/completion token counts
                                      and supports explicit Vertex AI Context Caching.
"""

# Built-in modules for reading `.env` variables and measuring sub-millisecond wall-clock latency
import os
import time

# Loads `GCP_PROJECT_ID`, `GCP_LLM_LOCATION`, and `GEMINI_FLASH_MODEL` from `.env`
from dotenv import load_dotenv

# Modern Google GenAI SDK (`genai` client + typed configs for structured output & context caching)
from google import genai
from google.genai import types

# Pydantic defines our internal LLM Contract (`SynthesisLLMOutput`) for deterministic JSON replies
from pydantic import BaseModel, Field

# Import our universal Data Contracts from `models.py`
from services.rag_mcp.models import CallerClaims, RagAnswer, RetrievedChunk

# Standard safe refusal returned on ANY fail-closed trigger (identical for missing vs. forbidden docs
# so callers cannot even probe whether a confidential document or tenant exists!).
FAIL_CLOSED_MESSAGE = (
    "I do not have authorized policy documentation with sufficient evidence to answer this request. "
    "Please verify your policy scope or escalate to an authorized specialist."
)

# System instruction pinned at the start of every synthesis call (good prefix-caching hygiene!)
GROUNDED_SYSTEM_INSTRUCTION = (
    "You are AegisFlow, a strictly grounded enterprise financial policy assistant.\n"
    "Rules:\n"
    "1. Answer ONLY using facts explicitly stated in the provided AUTHORIZED POLICY CHUNKS.\n"
    "2. Respond in the SAME language as the user's question (Spanish, Portuguese, or English).\n"
    "3. Include exact inline citations copied VERBATIM from the chunk headers, e.g. [MX-POL-01 §2.1 p.2].\n"
    "4. NEVER invent numbers, policy codes, exceptions, or citations not present in the chunks.\n"
    "5. If the chunks do not directly answer the user's question (e.g., wrong bank, wrong product, "
    "or missing rule), set sufficient_evidence=false and groundedness_confidence=0.0."
)


# ---------------------------------------------------------------------------
# LLM CONTRACT (Strict Structured Output Schema for Grounded Synthesis)
# ---------------------------------------------------------------------------
class SynthesisLLMOutput(BaseModel):
    """Structured JSON contract enforced on Gemini 3.8 Flash during grounded synthesis."""

    # Concise, factual answer written in the caller's language with inline `[doc_id §sec p.X]` tags
    answer: str = Field(..., min_length=1)

    # Exact citation tags relied on by the answer (verified programmatically against retrieved chunks!)
    citations: list[str] = Field(default_factory=list)

    # Model's calibrated confidence (0.0–1.0) that every claim is fully supported by the chunks
    groundedness_confidence: float = Field(..., ge=0.0, le=1.0)

    # Explicit boolean flag: False whenever the retrieved chunks don't truly answer the question
    sufficient_evidence: bool = Field(...)


# ---------------------------------------------------------------------------
# MAIN SERVICE CLASS: Stateful Grounded Synthesizer
# ---------------------------------------------------------------------------
class GroundedSynthesizer:
    """Synthesizes cited `RagAnswer` responses with two-layer fail-closed safety gates."""

    def __init__(
        self,
        model: str | None = None,
        min_rerank_score: float = 0.55,
        min_groundedness: float = 0.85,
        thinking_level: str = "LOW",
        location: str | None = None,
    ) -> None:
        """Initialize the Vertex AI LLM client, safety thresholds, and thinking level.

        Why `thinking_level="LOW"` for grounded RAG synthesis?
        `gemini-3.8-flash` supports `LOW`, `MEDIUM` (default), and `HIGH` (`MINIMAL` is
        unsupported on 3.8 Flash and returns HTTP 400). Because our 5-stage retriever ALREADY
        placed the exact policy table in the prompt, factual extraction only needs `LOW`
        thinking — cutting latency & hidden thought tokens significantly with zero quality loss!

        Why optional `location`?
        Regular inference uses `global` dynamic routing, whereas Vertex AI Context Caching
        stores KV tensors adjacent to regional TPUs/GPUs and requires regional affinity (e.g., `us`).
        """
        load_dotenv()

        self.project_id = os.environ["GCP_PROJECT_ID"]
        self.llm_location = location or os.environ.get("GCP_LLM_LOCATION", "global")
        # Allow passing a custom model (e.g., `gemini-4-argon` in FinOps comparisons) or default from `.env`
        self.model = model or os.environ.get("GEMINI_FLASH_MODEL", "gemini-3.8-flash")

        # Two-stage safety thresholds:
        # - `min_rerank_score`: Gate 1 threshold on Vertex AI Ranking API score (0.0–1.0)
        # - `min_groundedness`: Gate 2 threshold on groundedness confidence (PRD FR-1.5: 0.85)
        self.min_rerank_score = min_rerank_score
        self.min_groundedness = min_groundedness

        # Gemini 3.8 Flash supported reasoning tiers: "LOW", "MEDIUM" (default), "HIGH"
        self.thinking_level = thinking_level

        # Explicit Vertex AI client (`global` endpoint for Gemini 3.8 Flash / Gemini 4 Argon)
        self.llm_client = genai.Client(
            vertexai=True,
            project=self.project_id,
            location=self.llm_location,
        )

    # -----------------------------------------------------------------------
    # HELPER: Build a Standardized Fail-Closed Refusal (`RagAnswer`)
    # -----------------------------------------------------------------------
    def _build_abstention(
        self,
        query: str,
        reason: str,
        retrieved_ids: list[str],
        latency_ms: float,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> RagAnswer:
        """Construct a clean fail-closed `RagAnswer` with zero leaked content and full telemetry."""
        return RagAnswer(
            query=query,
            answer=FAIL_CLOSED_MESSAGE,
            citations=[],
            groundedness_confidence=0.0,
            abstained=True,
            abstain_reason=reason,
            retrieved_chunk_ids=retrieved_ids,
            latency_ms=round(latency_ms, 1),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

    # -----------------------------------------------------------------------
    # CORE SYNTHESIS: Two-Gate Fail-Closed Grounded Answer Generation
    # -----------------------------------------------------------------------
    def synthesize(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
    ) -> RagAnswer:
        """Generate a cited `RagAnswer` strictly from `retrieved` chunks, or fail closed."""
        # Start high-resolution stopwatch (`perf_counter` is monotonic and ideal for latency SLAs)
        start_ts = time.perf_counter()
        retrieved_ids = [item.chunk.chunk_id for item in retrieved]

        # -------------------------------------------------------------------
        # GATE 1 (PRE-LLM FAIL-CLOSED): Block empty or irrelevant retrievals
        # BEFORE spending any LLM tokens!
        # -------------------------------------------------------------------
        if not retrieved:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000
            return self._build_abstention(
                query=query,
                reason="no_authorized_chunks",
                retrieved_ids=[],
                latency_ms=elapsed_ms,
            )

        top_rerank = retrieved[0].rerank_score
        if top_rerank is not None and top_rerank < self.min_rerank_score:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000
            return self._build_abstention(
                query=query,
                reason=f"low_rerank_score:{top_rerank:.3f}<{self.min_rerank_score:.2f}",
                retrieved_ids=retrieved_ids,
                latency_ms=elapsed_ms,
            )

        # -------------------------------------------------------------------
        # BUILD GROUNDED PROMPT CONTEXT (With Exact Citation Labels)
        # -------------------------------------------------------------------
        # Exact set of valid citation labels so Gate 2 can reject any invented citation!
        allowed_citations: set[str] = set()
        context_blocks: list[str] = []

        for item in retrieved:
            label = item.chunk.citation_label()
            allowed_citations.add(label)
            context_blocks.append(f"SOURCE {label}\n{item.chunk.content}")

        context_text = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"AUTHORIZED POLICY CHUNKS:\n\n{context_text}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            f"ALLOWED CITATION TAGS: {sorted(allowed_citations)}"
        )

        # -------------------------------------------------------------------
        # CALL GEMINI 3.8 FLASH (Deterministic temp=0.0 + LOW thinking + Pydantic Contract)
        # -------------------------------------------------------------------
        response = self.llm_client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
                temperature=0.0,                        # Zero creativity -> maximum faithfulness
                # Cap internal reasoning tokens for low-latency grounded RAG extraction!
                thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
                response_mime_type="application/json",
                response_schema=SynthesisLLMOutput,     # Enforces our Pydantic LLM Contract
            ),
        )

        elapsed_ms = (time.perf_counter() - start_ts) * 1000

        # Extract exact server-side token usage (including implicit/explicit cached token hits!)
        usage = response.usage_metadata
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

        # Parse & validate Gemini's JSON reply into our typed `SynthesisLLMOutput` object
        parsed = SynthesisLLMOutput.model_validate_json(response.text)

        # -------------------------------------------------------------------
        # GATE 2 (POST-LLM FAIL-CLOSED): Verify citations & confidence >= 0.85
        # -------------------------------------------------------------------
        # Keep ONLY citations that truly exist in our retrieved chunks (blocks fabricated citations)
        verified_citations = [c for c in parsed.citations if c in allowed_citations]

        # Fallback: if Gemini put valid `[doc §sec p.X]` inline inside `answer` but omitted `citations`,
        # recover exact matching tags from `allowed_citations` that appear verbatim in `parsed.answer`.
        if not verified_citations:
            verified_citations = [tag for tag in sorted(allowed_citations) if tag in parsed.answer]

        if (
            not parsed.sufficient_evidence
            or parsed.groundedness_confidence < self.min_groundedness
            or not verified_citations
        ):
            reason = (
                "insufficient_evidence"
                if not parsed.sufficient_evidence
                else f"low_groundedness:{parsed.groundedness_confidence:.2f}"
                if parsed.groundedness_confidence < self.min_groundedness
                else "missing_verified_citations"
            )
            return self._build_abstention(
                query=query,
                reason=reason,
                retrieved_ids=retrieved_ids,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
            )

        # Both safety gates passed -> return our validated, cited, metered `RagAnswer`!
        return RagAnswer(
            query=query,
            answer=parsed.answer.strip(),
            citations=verified_citations,
            groundedness_confidence=parsed.groundedness_confidence,
            abstained=False,
            abstain_reason=None,
            retrieved_chunk_ids=retrieved_ids,
            latency_ms=round(elapsed_ms, 1),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

    # -----------------------------------------------------------------------
    # EXPLICIT VERTEX AI CONTEXT CACHING (FR-1.4 FinOps Optimization)
    # -----------------------------------------------------------------------
    def create_policy_cache(
        self,
        corpus_text: str,
        display_name: str = "aegisflow-policy-compendium",
        ttl: str = "300s",
    ) -> str:
        """Pin a large static policy compendium (>= 4,096 tokens for Gemini 3.8 Flash) in Vertex Cache.

        Why Context Caching? When enterprise teams query the same 50-page policy book repeatedly,
        pre-caching the KV tensors avoids re-paying full input token prefill cost on every turn
        (up to 90%+ discount on cached read tokens!).

        Returns:
            The resource name (`projects/.../cachedContents/...`) to pass into `synthesize_with_cache()`.
        """
        cache = self.llm_client.caches.create(
            model=self.model,
            config=types.CreateCachedContentConfig(
                display_name=display_name,
                system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
                contents=[corpus_text],
                ttl=ttl,
            ),
        )
        return cache.name

    def synthesize_with_cache(
        self,
        query: str,
        cache_name: str,
    ) -> RagAnswer:
        """Answer a query against an already-pinned Vertex AI Context Cache and record cached_tokens."""
        start_ts = time.perf_counter()

        # Note: `system_instruction` is already pinned inside the cache — do NOT resend it here!
        response = self.llm_client.models.generate_content(
            model=self.model,
            contents=f"USER QUESTION:\n{query}",
            config=types.GenerateContentConfig(
                cached_content=cache_name,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
                response_mime_type="application/json",
                response_schema=SynthesisLLMOutput,
            ),
        )

        elapsed_ms = (time.perf_counter() - start_ts) * 1000
        usage = response.usage_metadata
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

        parsed = SynthesisLLMOutput.model_validate_json(response.text)
        if not parsed.sufficient_evidence or parsed.groundedness_confidence < self.min_groundedness:
            return self._build_abstention(
                query=query,
                reason="cache_insufficient_evidence",
                retrieved_ids=[],
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
            )

        return RagAnswer(
            query=query,
            answer=parsed.answer.strip(),
            citations=parsed.citations,
            groundedness_confidence=parsed.groundedness_confidence,
            abstained=False,
            retrieved_chunk_ids=[],
            latency_ms=round(elapsed_ms, 1),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

    def delete_policy_cache(self, cache_name: str) -> None:
        """Clean up an explicit Vertex AI Context Cache immediately after benchmarking (FinOps hygiene!)."""
        self.llm_client.caches.delete(name=cache_name)


# ---------------------------------------------------------------------------
# END-TO-END DEMO: Retriever + Two-Gate Fail-Closed Synthesizer (ES / PT / EN)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from services.rag_mcp.retriever import HybridRetriever

    retriever = HybridRetriever(strategy="structure_aware", backend="local")
    synthesizer = GroundedSynthesizer()

    scenarios = [
        (
            "1) ES Happy Path (tenant_a customer)",
            CallerClaims(user_id="cust-mx-1", tenant_id="tenant_a", role="customer"),
            "¿Cuál es el límite y flujo de aprobación para un cobro duplicado código MX-402-B?",
        ),
        (
            "2) PT Happy Path (tenant_a customer)",
            CallerClaims(user_id="cust-br-1", tenant_id="tenant_a", role="customer"),
            "O imposto IOF pode ser estornado e qual é a regra para tarifa acima de $500 (BR-310-H)?",
        ),
        (
            "3A) Role ACL Fail-Closed (tenant_a CUSTOMER asking about IRS)",
            CallerClaims(user_id="cust-mx-1", tenant_id="tenant_a", role="customer"),
            "What is the Internal Risk Score (IRS) cutoff for freezing refunds?",
        ),
        (
            "3B) Role ACL Allowed (tenant_a UNDERWRITER asking about IRS)",
            CallerClaims(user_id="uw-1", tenant_id="tenant_a", role="underwriter"),
            "What is the Internal Risk Score (IRS) cutoff for freezing refunds?",
        ),
        (
            "4A) Cross-Tenant Fail-Closed (tenant_a asking about Horizon Bank B-999)",
            CallerClaims(user_id="uw-1", tenant_id="tenant_a", role="underwriter"),
            "What is Horizon Bank tier B-999 autonomous refund cap?",
        ),
        (
            "4B) Cross-Tenant Allowed (tenant_b customer asking about Horizon Bank B-999)",
            CallerClaims(user_id="cust-hb-1", tenant_id="tenant_b", role="customer"),
            "What is Horizon Bank tier B-999 autonomous refund cap?",
        ),
    ]

    for title, claims, question in scenarios:
        hits = retriever.search(question, claims=claims, top_k=3, mode="hybrid_rerank")
        result = synthesizer.synthesize(question, hits)
        print(f"\n=== {title} ===")
        print(f"   Abstained : {result.abstained} (reason={result.abstain_reason})")
        print(f"   Confidence: {result.groundedness_confidence:.2f} | Latency: {result.latency_ms} ms")
        print(
            f"   Tokens    : {result.prompt_tokens} in "
            f"({result.cached_tokens} cached) / {result.completion_tokens} out"
        )
        print(f"   Citations : {result.citations}")
        print(f"   Answer    : {result.answer}")
