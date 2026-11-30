"""Zero-Trust Multilingual Hybrid Search Engine (`HybridRetriever`).

This module implements our 5-stage Enterprise Retrieval Pipeline (FR-1.2 & FR-1.3):
  1. Zero-Trust Pre-Filter  -> Restrict candidates by `tenant_id` AND `role` BEFORE scoring.
  2. Dense Vector Search    -> Semantic search via `gemini-embedding-001` (RETRIEVAL_QUERY, 768d)
                               supporting BOTH $0 Local NumPy AND GCP Vertex AI Vector Search!
  3. Sparse BM25 Search     -> Exact keyword matching for policy codes (MX-402, SLA-EXC-72, $500)
                               strictly scoped to the authorized chunks.
  4. Reciprocal Rank Fusion -> Scale-free merge of Dense + BM25 rankings: 1 / (k + rank).
  5. Cross-Encoder Rerank   -> Google Cloud Vertex AI Ranking API (`semantic-ranker-default@latest`)
                               reading (query, chunk) side-by-side to put the best hit at #1!
"""

# Built-in modules for reading JSON, environment variables, and regex tokenization
import json
import os
import re

# `Path` for clean file paths; `Literal` to lock search modes & backends to valid strings
from pathlib import Path
from typing import Literal

# `numpy` computes instant cosine similarity via matrix-vector dot product (`@`) in local mode
import numpy as np

# Loads `.env` values (project ID, region, embedding model, optional Vector Search endpoint IDs)
from dotenv import load_dotenv

# Modern Google GenAI SDK — used here to embed each incoming user query (`RETRIEVAL_QUERY`)
from google import genai
from google.genai import types

# Classic lexical/keyword search engine (Sparse Search half of Hybrid RAG)
from rank_bm25 import BM25Okapi

# Import our Module 1 Data Contracts (Contract-First Design!)
from services.rag_mcp.models import CallerClaims, DocumentChunk, RetrievedChunk

# Valid retrieval modes for controlled ablation benchmarks (Naive Dense vs. Hybrid vs. Hybrid+Rerank)
RetrievalMode = Literal["dense_only", "hybrid", "hybrid_rerank"]

# Pluggable vector store backend: instant $0 local NumPy vs. deployed GCP Vertex AI Vector Search
VectorBackend = Literal["local", "vertex_vector_search"]

# Default folder holding our generated local index artifacts (`ingestion.py`)
LOCAL_INDEX_DIR = Path("data/local_index")


# ---------------------------------------------------------------------------
# HELPER 1: Policy-Code-Aware Tokenizer for BM25 (Spanish / Portuguese / English)
# ---------------------------------------------------------------------------
def tokenize_for_bm25(text: str) -> list[str]:
    """Split text into clean lowercase tokens while preserving exact codes like `mx-402-b`.

    Why not just `text.lower().split()`?
    Because `"($500)"` or `"MX-402-B,"` would keep trailing commas/parentheses and fail to match!
    Also, if a token contains hyphens (e.g., `mx-402-b`), we emit BOTH the full code AND its
    sub-parts (`mx`, `402`, `b`) so searching `"MX-402"` still matches `"MX-402-A"` and `"MX-402-B"`.
    """
    # Regex captures Latin letters (with ES/PT accents), digits, $, %, and internal hyphens.
    raw_tokens = re.findall(r"[a-z0-9áéíóúüñçãõâêô$%]+(?:-[a-z0-9]+)*", text.lower())

    expanded: list[str] = []
    for token in raw_tokens:
        expanded.append(token)
        # If the token is a hyphenated policy code (like "mx-402-b"), also index its parts
        if "-" in token:
            parts = [p for p in token.split("-") if p]
            expanded.extend(parts)
            # Also index the 2-part prefix ("mx-402") when there are 3+ parts ("mx-402-b")
            if len(parts) >= 3:
                expanded.append(f"{parts[0]}-{parts[1]}")
    return expanded


# ---------------------------------------------------------------------------
# HELPER 2: Reciprocal Rank Fusion (Pure Python — Zero Tuning, Zero Scale Bias!)
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """Merge multiple ranked ID lists using RRF: score(d) = sum(1 / (k + rank)).

    Args:
        ranked_lists: e.g., [dense_chunk_ids_best_first, bm25_chunk_ids_best_first]
        k: Smoothing constant (standard value = 60) preventing a single #1 from drowning out consensus.

    Returns:
        Dict mapping each `chunk_id` -> combined RRF score (higher is better).
    """
    fused_scores: dict[str, float] = {}

    for ranked_ids in ranked_lists:
        # `enumerate(..., start=1)` assigns 1-based ranks (#1, #2, #3, ...)
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            # `.get(chunk_id, 0.0)` starts at 0.0 if unseen, then adds 1 / (60 + rank)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    return fused_scores


# ---------------------------------------------------------------------------
# MAIN SERVICE CLASS: Stateful Zero-Trust Hybrid Retriever
# ---------------------------------------------------------------------------
# Remember why this is a `class`! Loading `chunks.json`, `embeddings.npy`, and API clients
# happens ONCE inside `__init__` and stays stored on `self` — so every `.search(...)` call
# runs in milliseconds without reloading files from disk!
class HybridRetriever:
    """Zero-Trust Hybrid Retriever combining Dense Vector Search, BM25, RRF, and Vertex Ranking API."""

    def __init__(
        self,
        strategy: Literal["fixed_baseline", "structure_aware"] = "structure_aware",
        backend: VectorBackend = "local",
        index_root: Path = LOCAL_INDEX_DIR,
    ) -> None:
        """Load indexed chunks/vectors ONCE and initialize Vertex AI SDK clients."""
        load_dotenv()

        # Store settings on `self` so every method on this object can read them later
        self.strategy = strategy
        self.backend = backend
        self.project_id = os.environ["GCP_PROJECT_ID"]
        self.regional_location = os.environ.get("GCP_LOCATION", "us-central1")
        self.embedding_model = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")

        # Optional GCP Vector Search settings (used only when backend="vertex_vector_search")
        self.vs_endpoint_name = os.environ.get("VERTEX_VECTOR_SEARCH_ENDPOINT", "")
        self.vs_deployed_index_id = os.environ.get("VERTEX_VECTOR_SEARCH_DEPLOYED_INDEX_ID", "")

        # 1. Load validated `DocumentChunk` records from `ingestion.py`'s `chunks.json`
        strategy_dir = index_root / strategy
        raw_chunks = json.loads((strategy_dir / "chunks.json").read_text(encoding="utf-8"))
        self.chunks: list[DocumentChunk] = [DocumentChunk.model_validate(c) for c in raw_chunks]

        # Fast O(1) dictionary lookup (`chunk_id -> DocumentChunk`) for ID-to-text hydration!
        # (Essential for Vertex AI Vector Search, which returns ONLY chunk IDs + distances.)
        self.chunk_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in self.chunks}

        # 2. Load the 2D L2-normalized float32 embedding matrix `(num_chunks, 768)` for local mode
        self.embeddings: np.ndarray = np.load(strategy_dir / "embeddings.npy")

        # 3. Pre-tokenize every chunk ONCE at startup so BM25 queries stay ultra-fast
        self.tokenized_chunks: list[list[str]] = [
            tokenize_for_bm25(f"{c.doc_id} {c.section} {c.content}") for c in self.chunks
        ]

        # 4. Explicit Vertex AI client (`us-central1`) for embedding incoming queries
        self.embed_client = genai.Client(
            vertexai=True,
            project=self.project_id,
            location=self.regional_location,
        )

        # Lazy-initialized GCP clients (created only on first use so unit tests stay lightweight)
        self._rank_client = None
        self._vs_endpoint = None

    # -----------------------------------------------------------------------
    # STAGE 2A: Embed the User Query (`RETRIEVAL_QUERY`, 768 dims MRL)
    # -----------------------------------------------------------------------
    def embed_query(self, query: str) -> np.ndarray:
        """Convert one search query into an L2-normalized 768-dim float32 NumPy vector."""
        resp = self.embed_client.models.embed_content(
            model=self.embedding_model,
            contents=query,
            config=types.EmbedContentConfig(
                # Asymmetric task_type: pairs with RETRIEVAL_DOCUMENT used during PDF ingestion!
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=768,
            ),
        )
        vec = np.array(resp.embeddings[0].values, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    # -----------------------------------------------------------------------
    # STAGE 2B: Dense Vector Search — Local NumPy Backend ($0, Pre-Filtered!)
    # -----------------------------------------------------------------------
    def _dense_search_local(
        self,
        query_vec: np.ndarray,
        allowed_indices: list[int],
        top_n: int,
    ) -> list[tuple[str, float]]:
        """Run exact cosine similarity ONLY across pre-filtered authorized chunk indices."""
        if not allowed_indices:
            return []

        # Slice ONLY the rows belonging to authorized chunks (unauthorized rows never touched!)
        sub_matrix = self.embeddings[allowed_indices]

        # `@` is NumPy matrix-vector multiplication (dot product).
        # Because both `sub_matrix` and `query_vec` are L2-normalized, dot product == cosine similarity!
        scores = sub_matrix @ query_vec

        # Sort indices from highest similarity to lowest (`[::-1]` reverses ascending argsort)
        order = np.argsort(scores)[::-1][:top_n]
        return [
            (self.chunks[allowed_indices[int(pos)]].chunk_id, float(scores[int(pos)]))
            for pos in order
        ]

    # -----------------------------------------------------------------------
    # STAGE 2C: Dense Vector Search — GCP Vertex AI Vector Search Backend
    # -----------------------------------------------------------------------
    def _dense_search_vertex(
        self,
        query_vec: np.ndarray,
        claims: CallerClaims,
        top_n: int,
    ) -> list[tuple[str, float]]:
        """Query deployed Vertex AI Vector Search with server-side `restricts` ACL pre-filtering."""
        if not self.vs_endpoint_name or not self.vs_deployed_index_id:
            raise ValueError(
                "VERTEX_VECTOR_SEARCH_ENDPOINT and VERTEX_VECTOR_SEARCH_DEPLOYED_INDEX_ID "
                "must be set in .env to use backend='vertex_vector_search'."
            )

        # Lazy import so local mode doesn't load `google-cloud-aiplatform` unless Vertex Vector Search is active
        from google.cloud import aiplatform
        from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
            Namespace,
        )

        if self._vs_endpoint is None:
            aiplatform.init(project=self.project_id, location=self.regional_location)
            self._vs_endpoint = aiplatform.MatchingEngineIndexEndpoint(
                index_endpoint_name=self.vs_endpoint_name
            )

        # Zero-Trust Pre-Filtering INSIDE Vertex AI Vector Search!
        # Only datapoints matching BOTH tenant_id AND role are visible to the ScaNN engine.
        acl_filters = [
            Namespace(name="tenant_id", allow_tokens=[claims.tenant_id]),
            Namespace(name="allowed_role", allow_tokens=[claims.role]),
        ]

        neighbors = self._vs_endpoint.find_neighbors(
            deployed_index_id=self.vs_deployed_index_id,
            queries=[query_vec.tolist()],
            num_neighbors=top_n,
            filter=acl_filters,
        )

        results: list[tuple[str, float]] = []
        if neighbors:
            for match in neighbors[0]:
                # Defense-in-depth: double-check authorization locally before hydrating text
                chunk = self.chunk_by_id.get(match.id)
                if chunk and chunk.is_authorized_for(claims):
                    results.append((match.id, float(match.distance)))
        return results

    # -----------------------------------------------------------------------
    # STAGE 3: Sparse BM25 Search (Strictly Scoped to Authorized Chunks!)
    # -----------------------------------------------------------------------
    def _bm25_search(
        self,
        query: str,
        allowed_indices: list[int],
        top_n: int,
    ) -> list[tuple[str, float]]:
        """Run exact-keyword BM25 scoring ONLY over chunks authorized for this caller."""
        if not allowed_indices:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        # Build BM25 strictly over the authorized subset so forbidden docs never leak stats or hits
        allowed_corpus = [self.tokenized_chunks[i] for i in allowed_indices]
        bm25 = BM25Okapi(allowed_corpus)
        scores = bm25.get_scores(query_tokens)

        # Pair each authorized chunk_id with its BM25 score; drop 0.0 (no keyword overlap)
        scored = [
            (self.chunks[allowed_indices[pos]].chunk_id, float(score))
            for pos, score in enumerate(scores)
            if score > 0.0
        ]
        # Sort highest BM25 score first and keep top_n
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]

    # -----------------------------------------------------------------------
    # STAGE 5: Cross-Encoder Reranking (Google Cloud Vertex AI Ranking API)
    # -----------------------------------------------------------------------
    def _rerank_with_vertex(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Re-score RRF candidates side-by-side with `query` using Vertex AI Ranking API."""
        if not candidates:
            return []

        # Lazy import so unit tests running `dense_only` or `hybrid` don't need network access
        from google.cloud import discoveryengine_v1 as discoveryengine

        if self._rank_client is None:
            self._rank_client = discoveryengine.RankServiceClient()

        # Standard global ranking config resource path for Discovery Engine Ranking API
        ranking_config = self._rank_client.ranking_config_path(
            project=self.project_id,
            location="global",
            ranking_config="default_ranking_config",
        )

        # Build stateless RankingRecords (the Ranking API does NOT require pre-indexing!)
        records = [
            discoveryengine.RankingRecord(
                id=item.chunk.chunk_id,
                title=f"{item.chunk.doc_id} — {item.chunk.section}",
                # Safety cap (~1024 tokens max per record in semantic-ranker-default@latest)
                content=item.chunk.content[:3500],
            )
            for item in candidates
        ]

        request = discoveryengine.RankRequest(
            ranking_config=ranking_config,
            model="semantic-ranker-default@latest",
            top_n=min(top_k, len(records)),
            query=query,
            records=records,
        )
        response = self._rank_client.rank(request=request)

        # Map each returned record ID back to its RetrievedChunk and attach its exact rerank_score
        by_id = {item.chunk.chunk_id: item for item in candidates}
        reranked: list[RetrievedChunk] = []
        for rec in response.records:
            item = by_id.get(rec.id)
            if item is not None:
                reranked.append(item.model_copy(update={"rerank_score": float(rec.score)}))
        return reranked

    # -----------------------------------------------------------------------
    # PUBLIC ENTRY POINT: Execute the Full 5-Stage Zero-Trust Retrieval Pipeline
    # -----------------------------------------------------------------------
    def search(
        self,
        query: str,
        claims: CallerClaims,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        candidate_pool: int = 12,
    ) -> list[RetrievedChunk]:
        """Search policies with mandatory Zero-Trust ACL pre-filtering.

        Args:
            query: User's natural-language question (ES, EN, or PT).
            claims: Verified `CallerClaims(user_id, tenant_id, role)` — NEVER optional!
            top_k: Number of final ranked chunks to return.
            mode: "dense_only" | "hybrid" | "hybrid_rerank".
            candidate_pool: How many candidates each retriever feeds into RRF before top_k cutoff.
        """
        # STAGE 1: Zero-Trust Pre-Filter! Compute the exact indices authorized for `claims`.
        allowed_indices = [
            idx for idx, chunk in enumerate(self.chunks) if chunk.is_authorized_for(claims)
        ]
        # Fail closed immediately if this tenant/role has zero authorized chunks!
        if not allowed_indices:
            return []

        # STAGE 2: Dense Vector Search (embed query once -> query Local NumPy OR Vertex Vector Search)
        query_vec = self.embed_query(query)
        if self.backend == "vertex_vector_search":
            dense_hits = self._dense_search_vertex(query_vec, claims=claims, top_n=candidate_pool)
        else:
            dense_hits = self._dense_search_local(query_vec, allowed_indices, top_n=candidate_pool)

        dense_scores = dict(dense_hits)
        dense_ids = [cid for cid, _ in dense_hits]

        # Fast exit if caller requested baseline vector-only mode (`dense_only`)
        if mode == "dense_only":
            return [
                RetrievedChunk(
                    chunk=self.chunk_by_id[cid],
                    dense_score=dense_scores[cid],
                    rrf_score=dense_scores[cid],
                )
                for cid in dense_ids[:top_k]
            ]

        # STAGE 3: Sparse BM25 Search (exact policy codes & numbers on authorized chunks ONLY)
        bm25_hits = self._bm25_search(query, allowed_indices, top_n=candidate_pool)
        bm25_scores = dict(bm25_hits)
        bm25_ids = [cid for cid, _ in bm25_hits]

        # STAGE 4: Reciprocal Rank Fusion (merge Dense + BM25 ranked ID lists with k=60)
        rrf_scores = reciprocal_rank_fusion([dense_ids, bm25_ids], k=60)

        # Sort merged candidates from highest RRF score to lowest
        merged_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        candidates = [
            RetrievedChunk(
                chunk=self.chunk_by_id[cid],
                dense_score=dense_scores.get(cid),
                bm25_score=bm25_scores.get(cid),
                rrf_score=rrf_scores[cid],
            )
            for cid in merged_ids[:candidate_pool]
        ]

        # Return RRF results directly if caller requested `hybrid` (without Vertex Reranker)
        if mode == "hybrid":
            return candidates[:top_k]

        # STAGE 5: Vertex AI Ranking API Cross-Encoder Rerank (`hybrid_rerank` production mode!)
        return self._rerank_with_vertex(query=query, candidates=candidates, top_k=top_k)


# ---------------------------------------------------------------------------
# HANDS-ON DEMO: Prove Hybrid Search + Role ACLs + Cross-Tenant Isolation Live!
# ---------------------------------------------------------------------------
def _print_results(label: str, results: list[RetrievedChunk]) -> None:
    """Pretty-print top retrieved hits with all 4 stage scores."""
    print(f"\n--- {label} ---")
    if not results:
        print("   (0 results returned)")
        return
    for rank, item in enumerate(results, start=1):
        dense = f"{item.dense_score:.3f}" if item.dense_score is not None else "  -  "
        bm25 = f"{item.bm25_score:.2f}" if item.bm25_score is not None else "  -  "
        rerank = f"{item.rerank_score:.3f}" if item.rerank_score is not None else "  -  "
        print(
            f"   #{rank} {item.chunk.citation_label()} "
            f"(tenant={item.chunk.tenant_id}, roles={item.chunk.allowed_roles}) | "
            f"dense={dense} bm25={bm25} rrf={item.rrf_score:.4f} rerank={rerank}"
        )


if __name__ == "__main__":
    retriever = HybridRetriever(strategy="structure_aware", backend="local")

    # Identity badges simulating verified JWT claims for 3 different users
    tenant_a_customer = CallerClaims(user_id="cust-mx-1", tenant_id="tenant_a", role="customer")
    tenant_a_underwriter = CallerClaims(user_id="uw-1", tenant_id="tenant_a", role="underwriter")
    tenant_b_customer = CallerClaims(user_id="cust-hb-1", tenant_id="tenant_b", role="customer")

    # Demo 1: Spanish exact code + semantic query (Hybrid + Vertex Ranking API)
    q1 = "¿Cuál es el límite y aprobación para cobro duplicado código MX-402-B?"
    _print_results(
        f"DEMO 1 (ES Hybrid+Rerank | tenant_a customer): {q1}",
        retriever.search(q1, claims=tenant_a_customer, top_k=3, mode="hybrid_rerank"),
    )

    # Demo 2: Role-Based Access Control (Customer MUST NOT see INT-UW-04; Underwriter MUST!)
    q2 = "What is the Internal Risk Score (IRS) cutoff for freezing refunds?"
    _print_results(
        f"DEMO 2A (Role ACL Block | tenant_a CUSTOMER): {q2}",
        retriever.search(q2, claims=tenant_a_customer, top_k=3, mode="hybrid_rerank"),
    )
    _print_results(
        f"DEMO 2B (Role ACL Allow | tenant_a UNDERWRITER): {q2}",
        retriever.search(q2, claims=tenant_a_underwriter, top_k=3, mode="hybrid_rerank"),
    )

    # Demo 3: Cross-Tenant Zero-Trust Isolation (Tenant A MUST NEVER see Tenant B's $1,200 cap!)
    q3 = "What is Horizon Bank tier B-999 autonomous refund cap?"
    _print_results(
        f"DEMO 3A (Cross-Tenant Block | tenant_a UNDERWRITER): {q3}",
        retriever.search(q3, claims=tenant_a_underwriter, top_k=3, mode="hybrid_rerank"),
    )
    _print_results(
        f"DEMO 3B (Cross-Tenant Allow | tenant_b CUSTOMER): {q3}",
        retriever.search(q3, claims=tenant_b_customer, top_k=3, mode="hybrid_rerank"),
    )
