# AegisFlow — Architecture Decisions & Core GenAI Engineering Concepts

> **Purpose:** This document captures the architectural decisions, design patterns, security guarantees, and evaluation principles implemented across **AegisFlow** — written both as a technical reference for engineering reviewers and as a reusable blueprint for enterprise Google Cloud GenAI deployments.

---

## Table of Contents
1. [Contract-First Design (3 Contract Layers)](#1-contract-first-design-3-contract-layers)
2. [Service-Oriented Scaffolding & Customer Data Decoupling](#2-service-oriented-scaffolding--customer-data-decoupling)
3. [Zero-Trust Security & Index-Level ACL Pre-Filtering](#3-zero-trust-security--index-level-acl-pre-filtering)
4. [Structure-Aware Multimodal PDF Parsing vs. Naive Fixed Chunking](#4-structure-aware-multimodal-pdf-parsing-vs-naive-fixed-chunking)
5. [Google Cloud Model & Embedding Architecture (2026 Stack)](#5-google-cloud-model--embedding-architecture-2026-stack)
6. [5-Stage Zero-Trust Hybrid Retrieval Pipeline](#6-5-stage-zero-trust-hybrid-retrieval-pipeline)
7. [Pluggable Vector Backends & Cloud FinOps Hygiene](#7-pluggable-vector-backends--cloud-finops-hygiene)
8. [Evaluation Methodology & Failure-Diagnosis Framework](#8-evaluation-methodology--failure-diagnosis-framework)

---

## 1. Contract-First Design (3 Contract Layers)

### Architectural Principle
In multi-service GenAI platforms, loose Python dictionaries create silent runtime bugs and security drift across boundaries. AegisFlow follows **Contract-First Design**: **design outside-in** (starting from caller/user requirements and API boundaries), then **implement inside-out** (defining shared typed schemas first so every downstream service imports one source of truth).

| Contract Layer | Purpose | Implementation in AegisFlow |
| :--- | :--- | :--- |
| **1. Data Contracts** | Strictly validate every payload crossing internal or security boundaries at runtime. | Pydantic v2 models in [`services/rag_mcp/models.py`](../services/rag_mcp/models.py): `CallerClaims`, `DocumentMetadata`, `DocumentChunk`, `RetrievedChunk`, `RagAnswer` using `Literal[...]` lock-downs and bounded `Field(...)` constraints. |
| **2. Service & Backend Contracts** | Decouple business logic from specific storage engines or transport layers so backends swap without rewrites. | Pluggable `VectorBackend = Literal["local", "vertex_vector_search"]` in [`services/rag_mcp/retriever.py`](../services/rag_mcp/retriever.py); FastMCP tool contracts separating `rag_mcp` and `core_ops_mcp` from the ADK orchestrator. |
| **3. LLM Output Contracts** | Constrain non-deterministic model generation to guaranteed JSON schemas. | `response_mime_type="application/json"` + `response_schema=ParsedPdfResponse` in [`services/rag_mcp/ingestion.py`](../services/rag_mcp/ingestion.py) (and structured rubric contracts for synthesis & LLM-as-a-judge evaluation). |

### Why It Matters in Enterprise Co-Builds
* **Security by construction:** `tenant_id` and `allowed_roles` are mandatory on `DocumentChunk`, and `CallerClaims` is mandatory on `HybridRetriever.search(...)` — making unauthenticated retrieval a runtime error rather than a silent leak.
* **Parallel delivery:** Customer engineers and FDEs can build ingestion, retrieval, and evaluation tracks in parallel once `models.py` is locked.

---

## 2. Service-Oriented Scaffolding & Customer Data Decoupling

### Deployment-Boundary Directory Design
Repository folders map to **independent deployment and ownership boundaries**, while files inside each package follow **single responsibility**:

* **`services/`** — Production runtime code; each subfolder (`services/rag_mcp/`, `services/core_ops_mcp/`, `services/agent_orchestrator/`) is packaged and scaled independently on Cloud Run.
* **`scripts/`** — One-off developer, verification, synthetic data generation, and cloud deploy/teardown utilities (never shipped inside production containers).
* **`data/`** — Source corpora, manifest catalogs, and evaluation datasets (generated local vector caches under `data/local_index/` stay `.gitignore`d).
* **`tests/`** — Automated `pytest` security isolation, resilience, and CI regression suites.
* **`docs/`** — Architecture Decision Records, enterprise VPC hardening topology, and operational runbooks.

### Swapping Synthetic PDFs for Live Customer Data
AegisFlow intentionally separates **data creation** (`scripts/02_generate_policy_pdfs.py`) from **production ingestion** (`services/rag_mcp/ingestion.py`) behind a single catalog boundary: **`data/policies/manifest.json`** (validated against `DocumentMetadata`).

| Stage | Prototype / Sandbox (This Repo) | Production Enterprise Customer |
| :--- | :--- | :--- |
| **Document Source** | 6 deterministic zero-PII ES/PT/EN PDFs generated via ReportLab | Private customer GCS bucket synced from SharePoint / Drive / S3 |
| **ACL Catalog (`manifest.json`)** | Explicit `tenant_id` & `allowed_roles` per PDF | Connector syncing real Okta / Active Directory / SharePoint group ACLs into `DocumentMetadata` |
| **Update Cadence** | CLI batch execution (`python -m services.rag_mcp.ingestion`) | GCS Eventarc trigger → Cloud Run Job hashing files (SHA-256) to incrementally upsert/delete changed chunks |
| **Downstream Code Changes** | — | **Zero changes** required in `ingestion.py`, `retriever.py`, `synthesizer.py`, or MCP servers |

---

## 3. Zero-Trust Security & Index-Level ACL Pre-Filtering

### The Enterprise RAG Security Failure Mode
A common prototype mistake is indexing all documents into one shared vector store and relying on system-prompt instructions (*"do not reveal confidential rows to customers"*). Prompt-level restrictions are trivially bypassed via prompt injection, and **post-filtering** (retrieving top-5 globally, then dropping unauthorized items) degrades recall whenever forbidden documents occupy the top slots.

### AegisFlow’s 1:1 Zero-Trust ACL Mapping
Raw PDFs do not carry machine-enforceable access controls. AegisFlow maps trusted catalog permissions **1:1 down to every indexed vector and enforces them BEFORE scoring (pre-filtering)**:

```mermaid
flowchart LR
    M["DocumentMetadata (manifest.json: tenant_id + allowed_roles)"] --> C["DocumentChunk (ACL badge stamped on every chunk)"]
    C --> V["Vertex AI Vector Search restricts (namespace: tenant_id + allowed_role)"]
    C --> B["BM25 Lexical Index (scoped strictly to authorized chunks)"]
    Q["Verified CallerClaims (JWT tenant_id + role)"] -.->|"Pre-Filter BEFORE Scoring"| V
    Q -.->|"Pre-Filter BEFORE Scoring"| B
```

* **Defense in depth:**
  1. **Index-level pre-filtering:** In local mode, unauthorized indices are removed prior to NumPy dot-product and BM25 scoring. In GCP mode, Vertex AI Vector Search receives `Namespace(name="tenant_id", ...)` and `Namespace(name="allowed_role", ...)` inside `find_neighbors(...)`, making forbidden vectors mathematically invisible to ScaNN.
  2. **Hydration-time re-verification:** When mapping returned Vertex AI datapoint IDs back to chunk text, `chunk.is_authorized_for(claims)` re-validates authorization before any text reaches the LLM context window.
  3. **Built-in adversarial corpus matrix:** Our 6-document corpus explicitly tests **role isolation** (`INT-UW-04` restricted to `underwriter`/`auditor`; `INT-COMP-05` restricted to `analyst`/`underwriter`/`auditor`) and **multi-tenant isolation** (`TENANT-B-06` isolated to `tenant_b`).

---

## 4. Structure-Aware Multimodal PDF Parsing vs. Naive Fixed Chunking

### Why Naive PDF Chunking Fails on Financial Documents
PDFs are visual drawing instructions, not structured prose. Standard text extractors (`pypdf`) flatten multi-column tables into scrambled strings, and fixed-character sliding windows slice mid-row — detaching column headers (`Código | Monto | Nivel de Aprobación`) from numeric thresholds (`\$500 USD`) and splitting exceptions away from their parent rules.

### Controlled A/B Ingestion Experiment
In [`services/rag_mcp/ingestion.py`](../services/rag_mcp/ingestion.py), we hold the **6 source PDFs**, **ACL metadata**, and **embedding model (`gemini-embedding-001`)** constant while varying *only* the parsing & chunking strategy:

| Strategy | Parser | Output on 6-PDF Corpus | Behavior on Financial Tables |
| :--- | :--- | :--- | :--- |
| **`fixed_baseline`** *(Control / "Before")* | `pypdf` raw text + blind 380-char slices (60-char overlap) | **22 slices** | Flattens columns and slices mid-row across chunk boundaries |
| **`structure_aware`** *(Production / "After")* | `gemini-3.8-flash` multimodal PDF Part + Pydantic `ParsedPdfResponse` | **15 logical sections** | Splits cleanly on section headings (`§1.1`, `§2.1`) and preserves complete Markdown tables (`has_table=True`) with exact page provenance |

### Production Cost & Scale Routing
In production, only the `structure_aware` pipeline is deployed — and parsing runs **once per document upload/update** (never per user query):
* **Complex PDFs, tables & scans:** Gemini multimodal parsing or **Google Cloud Document AI Layout Parser** (using **Batch Inference** at ~50% lower cost for large historical backfills).
* **Native Markdown / HTML wikis:** Deterministic heading-based splitting in Python (`\$0` inference cost).
* **Oversized prose safeguard:** Keep tables atomic while sub-splitting unusually long prose sections (> ~800 tokens) with bounded overlap.

---

## 5. Google Cloud Model & Embedding Architecture (2026 Stack)

### Dual `genai.Client` Endpoint Strategy
AegisFlow uses the unified **`google-genai`** SDK (replacing deprecated `vertexai.generative_models`) with explicit client instances rather than global state:
* **`llm_client` (`location="global"`):** Targets **`gemini-3.8-flash`** (Long-Term GA replacement following the October 20, 2026 retirement of `gemini-2.5-flash`) and **`gemini-4-argon`** (frontier reasoning tier for FinOps policy benchmarking) using Google Cloud’s global dynamic routing endpoint.
* **`embed_client` (`location="us-central1"`):** Targets **`gemini-embedding-001`** (Long-Term GA through May 2028+) co-located regionally with **Vertex AI Vector Search**.
* **Lifecycle hygiene:** All model IDs and locations are externalized in `.env` / Cloud Run environment variables so future model upgrades require a single config change.

### Embedding Optimizations (`gemini-embedding-001`)
1. **Unified Multilingual Space:** Replaces older split English/multilingual embedding models (`text-embedding-005`, `text-multilingual-embedding-002`, legacy `gecko`/`text-embedding-004`) with one unified vector space spanning **Spanish, Portuguese, English, and code** — enabling cross-lingual retrieval (e.g., Spanish query matching English SLA rules).
2. **Matryoshka Representation Learning (MRL — 768 dims):** `gemini-embedding-001` natively outputs 3,072 dimensions, packing the strongest semantic signal into leading dimensions. Truncating via `output_dimensionality=768` cuts Vector Search RAM footprint and query latency by **~4×** with negligible recall loss.
3. **Asymmetric `task_type` & `title`:** Chunks are indexed with `task_type="RETRIEVAL_DOCUMENT"` and `title="{doc_id} — {title}"`, paired with `task_type="RETRIEVAL_QUERY"` at query time to optimize short-question-to-passage geometry.
4. **L2 Normalization + `float32`:** Every embedding is stored as `float32` (50% memory reduction vs. `float64`) and normalized to unit length ($\|v\|_2 = 1$), making fast matrix dot products (`@`) mathematically identical to cosine similarity (`DOT_PRODUCT_DISTANCE` in Vertex AI Vector Search).

---

## 6. 5-Stage Zero-Trust Hybrid Retrieval Pipeline

Implemented in [`services/rag_mcp/retriever.py`](../services/rag_mcp/retriever.py), AegisFlow combines complementary search paradigms so neither multilingual paraphrases nor exact regulatory codes are missed:

| Stage | Technique | Strength | Blind Spot Covered by Another Stage |
| :---: | :--- | :--- | :--- |
| **1** | **Zero-Trust ACL Pre-Filter** | Guarantees 0% cross-tenant or role-escalation leakage before scoring | — |
| **2** | **Dense Vector Search** (`gemini-embedding-001`) | Understands meaning, typos, synonyms, and ES ↔ PT ↔ EN translation | Confuses near-identical policy codes (`MX-402` vs. `MX-403`) |
| **3** | **Sparse Lexical BM25** (`rank-bm25` + code-aware tokenizer) | Exact precision on policy codes (`MX-402-B`, `SLA-EXC-72`), acronyms (`CURP`, `RFC`, `PIX`, `IOF`), and figures (`\$500`) | Zero semantic or cross-language recall when exact words differ |
| **4** | **Reciprocal Rank Fusion (RRF)** | Merges Dense + BM25 lists without brittle score-scale normalization | Treats top candidates coarsely without joint query-passage attention |
| **5** | **Cross-Encoder Reranking** (Vertex AI Ranking API) | `semantic-ranker-default@latest` jointly attends to `(query, chunk)` to maximize Rank #1 precision and provide calibrated `0.0–1.0` relevance scores | Too slow to run across millions of docs directly (runs only on top ~12 RRF candidates) |

### Reciprocal Rank Fusion Formula
Because cosine similarities (`0.0–1.0`) and BM25 scores (`0–25+`) live on incompatible numerical scales, RRF discards raw scores and combines **1-based rank positions** across both retrievers (standard smoothing constant $k = 60$):

$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + \text{rank}_r(d)}$$

Chunks ranked highly by **both** semantic meaning and exact keyword match automatically float to `#1`.

### Policy-Code-Aware BM25 Tokenization
`tokenize_for_bm25()` preserves Spanish/Portuguese diacritics (`á, é, í, ó, ú, ñ, ç, ã, õ`), strips punctuation, and expands hyphenated policy identifiers (e.g., `MX-402-B` indexes `mx-402-b`, `mx-402`, `mx`, `402`, `b`) so parent-code queries (`"MX-402"`) reliably retrieve sub-tier rows (`"MX-402-A"`, `"MX-402-B"`).

---

## 7. Pluggable Vector Backends & Cloud FinOps Hygiene

### How Vertex AI Vector Search Stores Data (`vertex_datapoints.jsonl`)
Vertex AI Vector Search ingests **JSON Lines (`.jsonl`)** files staged in Google Cloud Storage (1 JSON datapoint per line for distributed streaming):
```json
{
  "id": "INT-UW-04__struct__p1__c1",
  "embedding": [0.0142, -0.0318, "... (768 floats)"],
  "restricts": [
    {"namespace": "tenant_id", "allow": ["tenant_a"]},
    {"namespace": "allowed_role", "allow": ["underwriter", "auditor"]}
  ]
}
```
Vector Search stores **IDs, vectors, and `restricts` filters only** (not full text). At query time, returned chunk IDs are hydrated in $O(1)$ from the document store (`chunk_by_id` locally; Cloud SQL / Firestore / BigQuery in large-scale deployments).

### Cost-Aware Pluggable Architecture
Vertex AI Vector Search separates the stored **Index** from the live **Index Endpoint** (VM shards billed per hour while deployed). Abstracting dense search behind `VectorBackend = Literal["local", "vertex_vector_search"]` provides:
* **\$0 rapid iteration & CI testing:** Fast unit tests and GitHub Actions run against `backend="local"` without maintaining a 24/7 cloud shard.
* **1-line cloud promotion & teardown discipline:** Production deployments switch to `backend="vertex_vector_search"` with an accompanying teardown script to undeploy endpoints during idle sandbox periods.

---

## 8. Evaluation Methodology & Failure-Diagnosis Framework

### 3-Tier Controlled Ablation Ladder
Rather than quoting uncontextualized accuracy numbers, AegisFlow evaluates **one upgrade at a time** against a fixed multilingual **Golden QA Set**:

1. **Tier 1 — Naive Dense (Baseline):** `fixed_baseline` chunks + `dense_only`
2. **Tier 2 — Structure-Aware Hybrid:** `structure_aware` chunks + `hybrid` (Dense + BM25 + RRF)
3. **Tier 3 — Structure-Aware Hybrid + Rerank (Production):** `structure_aware` chunks + `hybrid_rerank` (+ Vertex AI Ranking API & Context Caching)

### Separating Retrieval Quality from Generation Quality
Measuring **retrieval** and **generation** independently turns vague *"the bot answered wrong"* complaints into actionable engineering fixes:

| Metric | Layer Measured | What It Quantifies | If This Drops, Fix... |
| :--- | :--- | :--- | :--- |
| **Recall@5** | Retrieval | Fraction of queries where the ground-truth source section appears in the top 5 retrieved chunks | Chunking boundaries, embeddings, BM25 tokenization, or candidate pool size *(not prompts!)* |
| **MRR@5** | Ranking | Mean Reciprocal Rank ($\frac{1}{\text{rank}}$) rewarding exact `#1` placement over `#5` | RRF weighting or Cross-Encoder reranking (Vertex AI Ranking API) |
| **Faithfulness** | Generation | Fraction of claims in Gemini’s answer strictly supported by retrieved chunks (LLM-as-a-judge) | System instructions, `temperature=0.0`, citation enforcement, or fail-closed abstention threshold *(not Vector Search!)* |
| **Zero-Trust Leak Rate** | Security | Unauthorized cross-tenant or role-escalated chunks returned (Target: **0.0%**) | Pre-filter `restricts` namespaces and JWT claim extraction |

---

*Next sections to be appended as Modules 2 & 3 complete: Grounded Synthesis & Context Caching Benchmarks, FastMCP Connective Tissue & Resilience (Backoff/Jitter/Idempotency), Google ADK Multi-Agent Orchestration & HITL Breakpoints, Model Armor Guardrails, and OpenTelemetry FinOps Tracing.*
