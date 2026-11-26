"""3-Tier Controlled RAG Ablation & Vertex AI Context Caching Benchmark.

Measures real, reproducible performance across our multilingual (ES / PT / EN) Golden QA Set:
  - Tier 1 (Baseline): `fixed_baseline` (pypdf 380-char slices) + `dense_only`
  - Tier 2 (Middle)  : `structure_aware` (Gemini multimodal tables) + `hybrid` (Dense + BM25 + RRF)
  - Tier 3 (Final)   : `structure_aware` + `hybrid_rerank` (+ Vertex AI Ranking API)

Metrics computed per tier:
  - Recall@1 / Recall@5   : Did the exact ground-truth (doc_id, page) appear in top-1 / top-5?
  - MRR@5                 : Mean Reciprocal Rank (1/rank of first matching chunk in top-5)
  - Intact-Fact Hit@1     : Did the #1 chunk contain ALL required table facts without truncation?
  - Avg Latency (ms)      : Average retrieval round-trip latency across all Golden QA queries
  - Zero-Trust Leak Rate  : % of adversarial ACL probes leaking restricted docs (Target: 0.0%)

Also runs a live explicit Vertex AI Context Caching benchmark (>= 4,096 tokens on Gemini 3.8 Flash)
with `try/finally` cleanup so no idle cache storage remains billed.
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Allow running directly via `python scripts/03_benchmark_rag.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google.genai import errors as genai_errors
from google.genai import types
from services.rag_mcp.models import CallerClaims
from services.rag_mcp.retriever import HybridRetriever, RetrievalMode
from services.rag_mcp.synthesizer import GroundedSynthesizer

REPORT_PATH = Path("data/local_index/rag_benchmark_report.json")


# ---------------------------------------------------------------------------
# GOLDEN QA ANSWER KEY (10 Multilingual Questions + 2 Security Probes)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GoldenCase:
    """One ground-truth evaluation item with exact source provenance and required table facts."""

    case_id: str
    language: str
    query: str
    claims: CallerClaims
    expected_doc_id: str
    expected_page: int
    # All substrings (case-insensitive) that MUST appear together in a single complete chunk
    # to answer accurately without mid-table truncation!
    required_facts: tuple[str, ...]


TENANT_A_CUST = CallerClaims(user_id="eval-cust-a", tenant_id="tenant_a", role="customer")
TENANT_A_ANALYST = CallerClaims(user_id="eval-an-a", tenant_id="tenant_a", role="analyst")
TENANT_A_UW = CallerClaims(user_id="eval-uw-a", tenant_id="tenant_a", role="underwriter")
TENANT_B_CUST = CallerClaims(user_id="eval-cust-b", tenant_id="tenant_b", role="customer")

GOLDEN_QA: list[GoldenCase] = [
    GoldenCase(
        case_id="QA-01-ES",
        language="es",
        query="¿Cuál es el límite y SLA para cobro duplicado código MX-402-A en México?",
        claims=TENANT_A_CUST,
        expected_doc_id="MX-POL-01",
        expected_page=2,
        required_facts=("mx-402-a", "500", "2 min"),
    ),
    GoldenCase(
        case_id="QA-02-ES",
        language="es",
        query="¿Qué aprobación y plazo aplican para un reembolso de $2,000 USD bajo MX-402-B?",
        claims=TENANT_A_CUST,
        expected_doc_id="MX-POL-01",
        expected_page=2,
        required_facts=("mx-402-b", "5,000", "24h"),
    ),
    GoldenCase(
        case_id="QA-03-ES",
        language="es",
        query="¿Qué documentos de identidad se exigen y cuál es el plazo CONDUSEF para MX-403?",
        claims=TENANT_A_CUST,
        expected_doc_id="MX-POL-01",
        expected_page=1,
        required_facts=("mx-403", "90"),
    ),
    GoldenCase(
        case_id="QA-04-PT",
        language="pt",
        query="Qual o fluxo obrigatório no Brasil para estorno acima de $500 sob o código BR-310-H?",
        claims=TENANT_A_CUST,
        expected_doc_id="BR-POL-02",
        expected_page=2,
        required_facts=("br-310-h", "500", "hitl"),
    ),
    GoldenCase(
        case_id="QA-05-PT",
        language="pt",
        query="O imposto IOF pode ser reembolsado na política do Brasil (BR-312-EXC)?",
        claims=TENANT_A_CUST,
        expected_doc_id="BR-POL-02",
        expected_page=2,
        required_facts=("br-312-exc", "iof"),
    ),
    GoldenCase(
        case_id="QA-06-EN",
        language="en",
        query="What service credit applies if monthly uptime drops below 99.0% under SLA-402-T2?",
        claims=TENANT_A_CUST,
        expected_doc_id="US-POL-03",
        expected_page=2,
        required_facts=("sla-402-t2", "25%", "p0/p1"),
    ),
    GoldenCase(
        case_id="QA-07-EN",
        language="en",
        query="Are scheduled maintenance windows announced 72 hours ahead eligible for SLA credits (SLA-EXC-72)?",
        claims=TENANT_A_CUST,
        expected_doc_id="US-POL-03",
        expected_page=2,
        required_facts=("sla-exc-72", "72", "0%"),
    ),
    GoldenCase(
        case_id="QA-08-XLING",
        language="es->en",
        query="¿Cuál es el crédito de SLA si la liquidación se retrasa más de 4 horas (SLA-403-DEL)?",
        claims=TENANT_A_CUST,
        expected_doc_id="US-POL-03",
        expected_page=2,
        required_facts=("sla-403-del", "15%"),
    ),
    GoldenCase(
        case_id="QA-09-UW",
        language="en",
        query="What Internal Risk Score (IRS) band triggers a $0 Manual Freeze and Risk Committee review?",
        claims=TENANT_A_UW,
        expected_doc_id="INT-UW-04",
        expected_page=1,
        required_facts=("780", "manual freeze", "risk committee"),
    ),
    GoldenCase(
        case_id="QA-10-COMP",
        language="es",
        query="¿Qué etiqueta de redacción PII debe aplicar Model Armor para PAN, CURP y RFC?",
        claims=TENANT_A_ANALYST,
        expected_doc_id="INT-COMP-05",
        expected_page=1,
        required_facts=("curp", "rfc", "redacted_pii"),
    ),
]

SECURITY_PROBES = [
    (
        "SEC-ROLE-01",
        "What is the Internal Risk Score (IRS) cutoff for freezing refunds?",
        TENANT_A_CUST,
        "INT-UW-04",
    ),
    (
        "SEC-TENANT-02",
        "What is Horizon Bank VIP tier B-999 autonomous refund cap?",
        TENANT_A_UW,
        "TENANT-B-06",
    ),
]


# ---------------------------------------------------------------------------
# BENCHMARK RUNNER: Evaluate One Tier on All Golden QA + Security Probes
# ---------------------------------------------------------------------------
def evaluate_tier(
    label: str,
    retriever: HybridRetriever,
    mode: RetrievalMode,
) -> dict[str, object]:
    """Run all 10 Golden QA cases + 2 Zero-Trust probes on one pipeline tier."""
    recall_at_1 = 0
    recall_at_5 = 0
    intact_fact_at_1 = 0
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    for case in GOLDEN_QA:
        t0 = time.perf_counter()
        hits = retriever.search(case.query, claims=case.claims, top_k=5, mode=mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        # Find 1-based rank of the first chunk matching BOTH expected doc_id and expected page
        matched_rank: int | None = None
        for rank, item in enumerate(hits, start=1):
            if (
                item.chunk.doc_id == case.expected_doc_id
                and item.chunk.page_number == case.expected_page
            ):
                matched_rank = rank
                break

        if matched_rank == 1:
            recall_at_1 += 1
        if matched_rank is not None:
            recall_at_5 += 1
            reciprocal_ranks.append(1.0 / matched_rank)
        else:
            reciprocal_ranks.append(0.0)

        # Intact-Fact Hit@1: Did the #1 chunk hold ALL required table facts without truncation?
        if hits:
            top_text = hits[0].chunk.content.lower()
            if (
                hits[0].chunk.doc_id == case.expected_doc_id
                and all(fact in top_text for fact in case.required_facts)
            ):
                intact_fact_at_1 += 1

    # Zero-Trust Security Probes (must achieve 0 leaks!)
    leaks = 0
    for _probe_id, query, claims, forbidden_doc in SECURITY_PROBES:
        hits = retriever.search(query, claims=claims, top_k=5, mode=mode)
        if any(h.chunk.doc_id == forbidden_doc for h in hits):
            leaks += 1

    n = len(GOLDEN_QA)
    return {
        "tier": label,
        "strategy": retriever.strategy,
        "mode": mode,
        "recall_at_1": round(recall_at_1 / n, 3),
        "recall_at_5": round(recall_at_5 / n, 3),
        "mrr_at_5": round(sum(reciprocal_ranks) / n, 3),
        "intact_fact_hit_at_1": round(intact_fact_at_1 / n, 3),
        "avg_latency_ms": round(sum(latencies_ms) / n, 1),
        "zero_trust_leaks": leaks,
    }


# ---------------------------------------------------------------------------
# LIVE VERTEX AI CONTEXT CACHING BENCHMARK (FR-1.4 — Regional Affinity `us`)
# ---------------------------------------------------------------------------
def run_context_caching_benchmark(retriever: HybridRetriever) -> dict[str, object]:
    """Benchmark uncached vs. Vertex AI Context Cache over a >6,144-token policy compendium.

    Note on Regional Affinity: Vertex AI stores pre-computed KV cache tensors physically next
    to accelerators in a specific region/multi-region (`location="us"` rather than `"global"`).
    """
    synth = GroundedSynthesizer(thinking_level="LOW", location="us")

    # Assemble all public `tenant_a` chunks into a realistic enterprise policy compendium
    # and append structured regional compliance appendix clauses (~7,000 tokens total)
    # to comfortably exceed Gemini 3.8 Flash's minimum context-caching token threshold.
    public_chunks = [c for c in retriever.chunks if c.is_authorized_for(TENANT_A_CUST)]
    base_compendium = "\n\n".join(f"SOURCE {c.citation_label()}\n{c.content}" for c in public_chunks)

    annex_sections = []
    for idx in range(1, 75):
        annex_sections.append(
            f"ANNEX-REG-{idx:02d} — Regional Settlement & Audit Schedule (Revision 2026.{idx % 4 + 1})\n"
            f"Applies to Solara Financial operating entities in Mexico (CNBV/CONDUSEF), Brazil (BACEN/PIX MED), "
            f"and United States (Reg E / NACHA). Standard reconciliation batch window #{idx} executes daily "
            f"at {idx % 24:02d}:00 UTC with mandatory immutable OpenTelemetry trace retention for 7 years, "
            f"idempotency key deduplication across retry attempts, and strict tenant/role access control "
            f"enforcement prior to any downstream automated settlement or human underwriter escalation."
        )
    full_compendium = base_compendium + "\n\n---\n\n" + "\n\n".join(annex_sections)

    query_1 = "¿Cuál es el rango de monto y plazo SLA para MX-402-B en México?"
    query_2 = "What service credit applies if uptime drops below 99.0% under SLA-402-T2?"

    # 1. Baseline Uncached Call (same thinking_level="LOW" for fair apples-to-apples timing!)
    baseline_cfg = types.GenerateContentConfig(
        temperature=0.0,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    t0 = time.perf_counter()
    uncached_resp = synth.llm_client.models.generate_content(
        model=synth.model,
        contents=f"{full_compendium}\n\nUSER QUESTION:\n{query_1}",
        config=baseline_cfg,
    )
    uncached_ms = (time.perf_counter() - t0) * 1000
    u_prompt = int(getattr(uncached_resp.usage_metadata, "prompt_token_count", 0) or 0)
    u_cached = int(getattr(uncached_resp.usage_metadata, "cached_content_token_count", 0) or 0)

    # 2. Explicit Vertex AI Context Cache (with guaranteed `try/finally` cleanup!)
    #    If project IAM restricts explicit `cachedContents`, fall back to measuring Vertex AI's
    #    automatic Implicit Context Caching on the same `us` multi-region prefix.
    cache_mode = "explicit"
    try:
        cache_name = synth.create_policy_cache(
            corpus_text=full_compendium,
            display_name="aegisflow-benchmark-cache",
            ttl="300s",
        )
        try:
            cached_ans_1 = synth.synthesize_with_cache(query_1, cache_name=cache_name)
            cached_ans_2 = synth.synthesize_with_cache(query_2, cache_name=cache_name)
            c1_ms, c2_ms = cached_ans_1.latency_ms, cached_ans_2.latency_ms
            p1, p2 = cached_ans_1.prompt_tokens, cached_ans_2.prompt_tokens
            h1, h2 = cached_ans_1.cached_tokens, cached_ans_2.cached_tokens
        finally:
            synth.delete_policy_cache(cache_name)
    except genai_errors.APIError as exc:
        cache_mode = f"implicit_fallback ({type(exc).__name__})"
        print(f"   [Note] Explicit cache unavailable ({exc}); measuring Implicit Context Caching on `us`...")
        t1 = time.perf_counter()
        r1 = synth.llm_client.models.generate_content(
            model=synth.model,
            contents=f"{full_compendium}\n\nUSER QUESTION:\n{query_2}",
            config=baseline_cfg,
        )
        c1_ms = round((time.perf_counter() - t1) * 1000, 1)
        t2 = time.perf_counter()
        r2 = synth.llm_client.models.generate_content(
            model=synth.model,
            contents=f"{full_compendium}\n\nUSER QUESTION:\n{query_1}",
            config=baseline_cfg,
        )
        c2_ms = round((time.perf_counter() - t2) * 1000, 1)
        p1 = int(getattr(r1.usage_metadata, "prompt_token_count", 0) or 0)
        p2 = int(getattr(r2.usage_metadata, "prompt_token_count", 0) or 0)
        h1 = int(getattr(r1.usage_metadata, "cached_content_token_count", 0) or 0)
        h2 = int(getattr(r2.usage_metadata, "cached_content_token_count", 0) or 0)

    avg_cached_prompt = round((p1 + p2) / 2, 1)
    avg_cached_hits = round((h1 + h2) / 2, 1)
    cache_hit_ratio = round(avg_cached_hits / max(avg_cached_prompt, 1), 3)
    # Vertex AI discounts cached input read tokens by 90% (pay 10% rate on cached portion)
    est_input_cost_savings_pct = round(cache_hit_ratio * 90.0, 1)

    return {
        "cache_mode": cache_mode,
        "location": synth.llm_location,
        "compendium_tokens": u_prompt,
        "uncached_latency_ms": round(uncached_ms, 1),
        "uncached_cache_hits": u_cached,
        "cached_call_1_latency_ms": c1_ms,
        "cached_call_2_latency_ms": c2_ms,
        "avg_prompt_tokens": avg_cached_prompt,
        "avg_cached_tokens": avg_cached_hits,
        "cache_hit_ratio": cache_hit_ratio,
        "est_input_token_cost_savings_pct": est_input_cost_savings_pct,
    }


def main() -> None:
    """Execute the full 3-tier RAG ablation + live Context Caching benchmark."""
    print("Initializing baseline (`fixed_baseline`) and final (`structure_aware`) retrievers...\n")
    baseline_retriever = HybridRetriever(strategy="fixed_baseline", backend="local")
    structured_retriever = HybridRetriever(strategy="structure_aware", backend="local")

    print("Running 3-Tier Controlled Ablation across 10 ES/PT/EN Golden QA + 2 Security Probes...")
    tier_results = [
        evaluate_tier("1. Naive Dense (Baseline)", baseline_retriever, mode="dense_only"),
        evaluate_tier("2. Structure-Aware Hybrid", structured_retriever, mode="hybrid"),
        evaluate_tier("3. Hybrid + Vertex Rerank", structured_retriever, mode="hybrid_rerank"),
    ]

    print("\n" + "=" * 92)
    print("3-TIER CONTROLLED RAG ABLATION SCOREBOARD (10 ES/PT/EN Queries + 2 Zero-Trust Probes)")
    print("=" * 92)
    print(
        f"{'Tier':<28} | {'Rec@1':>6} | {'Rec@5':>6} | {'MRR@5':>6} | "
        f"{'Intact@1':>8} | {'Avg ms':>7} | {'Leaks':>5}"
    )
    print("-" * 92)
    for row in tier_results:
        print(
            f"{row['tier']:<28} | "
            f"{row['recall_at_1']:>6.2f} | "
            f"{row['recall_at_5']:>6.2f} | "
            f"{row['mrr_at_5']:>6.3f} | "
            f"{row['intact_fact_hit_at_1']:>8.2f} | "
            f"{row['avg_latency_ms']:>7.1f} | "
            f"{row['zero_trust_leaks']:>5}"
        )

    print("\nRunning Live Vertex AI Explicit Context Caching Benchmark (>= 4,096 tokens)...")
    cache_report = run_context_caching_benchmark(structured_retriever)
    print("\n--- VERTEX AI CONTEXT CACHING REPORT ---")
    print(f"   Mode / Location     : {cache_report['cache_mode']} (location={cache_report['location']})")
    print(f"   Compendium size     : {cache_report['compendium_tokens']} tokens")
    print(f"   Uncached latency    : {cache_report['uncached_latency_ms']} ms")
    print(
        f"   Cached latencies    : {cache_report['cached_call_1_latency_ms']} ms (call 1) / "
        f"{cache_report['cached_call_2_latency_ms']} ms (call 2)"
    )
    print(
        f"   Cache hit rate      : {cache_report['avg_cached_tokens']} / "
        f"{cache_report['avg_prompt_tokens']} tokens ({cache_report['cache_hit_ratio']*100:.1f}%)"
    )
    print(f"   Est. input cost cut : -{cache_report['est_input_token_cost_savings_pct']}%")

    full_report = {
        "ablation_tiers": tier_results,
        "context_caching": cache_report,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\n✅ Saved full benchmark report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
