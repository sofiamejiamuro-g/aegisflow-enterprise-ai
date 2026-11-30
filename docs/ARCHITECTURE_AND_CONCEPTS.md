# AegisFlow — Architecture Decisions & Core GenAI Engineering Concepts

> **Purpose:** This document captures the architectural decisions, design patterns, security guarantees, and evaluation principles implemented across **AegisFlow** — written both as a technical reference for engineering reviewers and as a reusable blueprint for enterprise Google Cloud GenAI deployments.

---

## Table of Contents (Grouped by Architectural Theme)

### Part I — Foundations & Zero-Trust Multilingual Hybrid RAG
1. [Contract-First Design (3 Contract Layers)](#1-contract-first-design-3-contract-layers)
2. [Service-Oriented Scaffolding & Customer Data Decoupling](#2-service-oriented-scaffolding--customer-data-decoupling)
3. [Zero-Trust Security & Index-Level ACL Pre-Filtering](#3-zero-trust-security--index-level-acl-pre-filtering)
4. [Structure-Aware Multimodal PDF Parsing vs. Naive Fixed Chunking](#4-structure-aware-multimodal-pdf-parsing-vs-naive-fixed-chunking)
5. [Google Cloud Model & Embedding Architecture (2026 Stack)](#5-google-cloud-model--embedding-architecture-2026-stack)
6. [5-Stage Zero-Trust Hybrid Retrieval Pipeline](#6-5-stage-zero-trust-hybrid-retrieval-pipeline)
7. [Pluggable Vector Backends, Scaling Reality Check & Cloud FinOps Hygiene](#7-pluggable-vector-backends-scaling-reality-check--cloud-finops-hygiene)
8. [Evaluation Methodology & Measured Module 1 Benchmarks](#8-evaluation-methodology--measured-module-1-benchmarks)
9. [Two-Gate Fail-Closed Grounded Synthesis & Existence-Leak Prevention](#9-two-gate-fail-closed-grounded-synthesis--existence-leak-prevention)
10. [Thinking-Model Latency & Cost Optimization (`thinking_level`)](#10-thinking-model-latency--cost-optimization-thinking_level)
11. [Vertex AI Explicit Context Caching & Regional Affinity](#11-vertex-ai-explicit-context-caching--regional-affinity)

### Part II — Decoupled Tooling, Resilience, Durable HITL & AI Guardrails
12. [Decoupled Tooling via FastMCP & Deterministic Offline CI](#12-decoupled-tooling-via-fastmcp--deterministic-offline-ci)
14. [Legacy Banking FastMCP & Production Resilience (Idempotency, Full Jitter Backoff & Circuit Breaker)](#14-legacy-banking-fastmcp--production-resilience-idempotency-full-jitter-backoff--circuit-breaker)
15. [Durable HITL (> \$500) Checkpointing & Defense-in-Depth Guardrails (Model Armor + LATAM PII)](#15-durable-hitl--500-checkpointing--defense-in-depth-guardrails-model-armor--latam-pii)

### Part III — Multi-Agent Orchestration, Frameworks & Design Patterns
13. [Multi-Runtime Enterprise Pattern: CX Agent Studio (CXAS) ↔ Google ADK via A2A & Shared FastMCP](#13-multi-runtime-enterprise-pattern-cx-agent-studio-cxas--google-adk-via-a2a--shared-fastmcp)
16. [Google ADK Multi-Agent Orchestration, Zero-Trust `ContextVar` Identity & Synchronous A2A v1.0](#16-google-adk-multi-agent-orchestration-zero-trust-contextvar-identity--synchronous-a2a-v10)
21. [Multi-Agent Frameworks & Design Patterns (ADK vs. LangGraph vs. CrewAI + All 7 Patterns)](#21-multi-agent-frameworks--design-patterns-adk-vs-langgraph-vs-crewai--all-7-patterns)

### Part IV — Distributed Observability, Automated Eval Gates & FinOps
17. [OpenTelemetry Distributed Tracing, FinOps Cost Accounting & Browser Ops Console](#17-opentelemetry-distributed-tracing-finops-cost-accounting--browser-ops-console)
18. [Automated Evaluation Gate, Structured LLM-as-a-Judge & 3-Policy FinOps Matrix](#18-automated-evaluation-gate-structured-llm-as-a-judge--3-policy-finops-matrix)

### Part V — Open-Source ML Routing & Build-vs-Buy Serving Economics
20. [Open-Source ML Routing (LAB 04: Hugging Face QLoRA + Weights & Biases + vLLM Serving Math)](#20-open-source-ml-routing-lab-04-hugging-face-qlora--weights--biases--vllm-serving-math)

### Part VI — Container Packaging, Enterprise VPC Hardening & Engineering Glossary
19. [Container Packaging (Dockerfile), Live vs. Blueprint Status, Enterprise VPC Primer & Quick Glossary](#19-container-packaging-dockerfile-live-vs-blueprint-status-enterprise-vpc-primer--quick-glossary)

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

```mermaid
flowchart TD
    IN["User Query + Verified CallerClaims (e.g., tenant_a, role=customer)"] --> S1

    subgraph GATE["Stage 1: Zero-Trust Pre-Filter (BEFORE Any Scoring)"]
        S1["Check tenant_id AND allowed_roles on every chunk"]
        S1 -->|"Blocked"| DROP["Excluded: INT-UW-04 (underwriter), INT-COMP-05 (analyst), TENANT-B-06 (tenant_b)"]
        S1 -->|"Authorized Only"| ALLOW["Visible Corpus: Public tenant_a chunks"]
    end

    ALLOW --> S2
    ALLOW --> S3

    subgraph PARALLEL["Stages 2 & 3: Dual Retrieval (Meaning + Exact Codes)"]
        S2["Stage 2: Dense Vector Search - gemini-embedding-001 (768d) via Local NumPy or Vertex AI Vector Search"]
        S3["Stage 3: Sparse BM25 - Code-aware tokenizer matching MX-402-B, SLA-EXC-72, CURP, $500"]
    end

    S2 -->|"Ranked List A"| S4
    S3 -->|"Ranked List B"| S4

    S4["Stage 4: Reciprocal Rank Fusion (RRF, k=60) - Scale-free consensus merge"] --> S5
    S5["Stage 5: Cross-Encoder Rerank - Vertex AI Ranking API (semantic-ranker-default@latest)"] --> DEC{"Top Rerank Score >= Threshold?"}

    DEC -->|"Yes (Strong Evidence)"| OUT["Top-K Cited Chunks -> Grounded Gemini 3.8 Flash Synthesis"]
    DEC -->|"No (Missing / Unauthorized Topic)"| ABSTAIN["Fail-Closed Abstention -> Zero Hallucination, Zero Leakage"]
```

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

### Bi-Encoder (Vector Search) vs. Cross-Encoder Reranking (Vertex AI Ranking API)
* **Bi-Encoder (Stage 2 — Fast Screening):** Encodes the **query** and each **chunk** *separately* into vectors and compares them via dot product. Fast across millions of chunks, but because it never reads `(query, chunk)` together, it can confuse near-identical policy tiers (`MX-402-A` vs. `MX-402-B`) or return high cosine similarity on the wrong bank's refund table.
* **Cross-Encoder (Stage 5 — Final Interview):** Calls Google Cloud's stateless Discovery Engine `RankServiceClient` (`semantic-ranker-default@latest`, no pre-indexing required) on only the **top ~12 RRF finalists** (`candidate_pool=12`, capped at `content[:3500]` to fit the ~1,024-token per-record limit). Because every query token attends directly to every chunk token, it outputs calibrated `0.0–1.0` relevance scores that perform **two distinct jobs** in AegisFlow:
  1. **Rank `#1` precision:** Lifts Intact-Fact Hit@1 from `0.80` → **`1.00` (+20pp)** for `~230 ms` of added latency.
  2. **Calibrated Gate 1 fail-closed cutoff:** Allows `synthesizer.py` to deterministically refuse (`top_rerank < 0.55`) *before* calling Gemini whenever the retrieved chunks do not genuinely answer the user's question (0 LLM tokens spent, 0 existence leak).

---

## 7. Pluggable Vector Backends, Scaling Reality Check & Cloud FinOps Hygiene

> **PoC Scope & Scalability Disclaimer (Local Index Storage):** Writing `chunks.json` and `embeddings.npy` to `data/local_index/` is a **deliberate PoC tradeoff** sized for this small policy corpus and `$0` offline iteration/CI. Local file storage is **not** intended for large enterprise datasets (`100k–1M+` chunks); the exact scalability implications and production upgrades (managed Vector Search + DB hydration + managed hybrid BM25) are documented below.

### Two-Storage Architecture: Deploy Time vs. Query Time
Running [`services/rag_mcp/ingestion.py`](../services/rag_mcp/ingestion.py) writes **all three artifacts locally first** (`data/local_index/<strategy>/`: `chunks.json`, `embeddings.npy`, and `vertex_datapoints.jsonl`) — nothing is uploaded to GCP during ingestion. Cloud storage only happens when running [`scripts/04_vertex_vector_search.py --deploy`](../scripts/04_vertex_vector_search.py):
* **Deploy time (GCS is staging-only):** `--deploy` uploads `vertex_datapoints.jsonl` to GCS (`datapoints.json`) strictly so **Vertex AI Vector Search** can stream and compile it into a managed `MatchingEngineIndex` (`contents_delta_uri`) and deploy it onto a live `MatchingEngineIndexEndpoint`.
* **Query time (MCP never reads GCS):** When `VECTOR_BACKEND=vertex_vector_search`, `rag_mcp` (`HybridRetriever._dense_search_vertex()`) queries the live **Index Endpoint** (`find_neighbors()`), receives only authorized `chunk_id`s + distances, and hydrates the full text from `chunks.json` (`self.chunk_by_id`).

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
Vector Search stores **IDs, vectors, and `restricts` filters only** (not full text). At query time, returned chunk IDs are hydrated in $O(1)$ from the document store (`chunk_by_id` locally; Cloud SQL / AlloyDB / Firestore / Spanner in large-scale deployments).

### Scaling Reality Check: `local` vs. `vertex_vector_search` at Large Data Scale
| Dimension | `local` (`embeddings.npy`) | `vertex_vector_search` (GCP) |
| :--- | :--- | :--- |
| **Sweet Spot** | `< 50k` chunks (dev, offline CI, small static corpora) | `100k` to **billions** of chunks |
| **RAM Footprint** | Full matrix loads into every container (`~3 KB` per 768d `float32` chunk → `1M` chunks = `~3 GB` RAM **per Cloud Run replica**) | Stored on dedicated sharded Vertex AI VMs; app containers stay lightweight |
| **Search Speed** | Exact `O(N)` CPU matrix scan (`sub_matrix @ query_vec`) — slows linearly | Managed **ScaNN (`Tree-AH`)** approximate search stays millisecond-fast |
| **Document Updates** | Requires rewriting `.npy` and restarting/reloading every container | Supports incremental **Stream Updates** (`upsert` / `remove` single datapoints) |
| **Idle Billing** | `$0` | Hourly always-on VM shard billing (`min_replica_count=1` cannot scale to zero) |

**Four Production Upgrades Needed Beyond This Pilot (`1M+` Chunks):**
1. **Brute Force → ScaNN (`Tree-AH`):** Swap `create_brute_force_index` in `04_vertex_vector_search.py` to `create_tree_ah_index` with autoscaling shards.
2. **Batch Snapshot → Streaming Upserts:** Replace full `datapoints.json` uploads with GCS Eventarc + SHA-256 hashing calling streaming `upsert_datapoints` / `remove_datapoints`.
3. **Skip Local RAM Artifacts (`chunks.json` / `embeddings.npy`):** In `retriever.py.__init__()`, avoid loading `embeddings.npy` in cloud mode and hydrate chunk text on demand from **Cloud SQL / AlloyDB / Firestore / Spanner** instead of loading all of `chunks.json` into container RAM.
4. **Replace Per-Query In-Memory BM25:** The pilot rebuilds `BM25Okapi(allowed_corpus)` in RAM on each query (microseconds for 15 chunks; unviable at 1M chunks). At enterprise scale, replace local `rank_bm25` with **Vertex AI Vector Search native Hybrid Search** (dense + sparse vectors in one index) or **AlloyDB / Cloud SQL (`pgvector` + PostgreSQL Full-Text Search)** / **OpenSearch**.

### Cost-Aware Pluggable Architecture & Why `--teardown` Exists
Unlike pay-per-token Gemini API calls, Vertex AI Vector Search separates the stored **Index** (pennies) from the live **Index Endpoint** (always-on `e2-standard-2` VM shards billed **24/7 by the hour** even at zero traffic). Abstracting dense search behind `VectorBackend = Literal["local", "vertex_vector_search"]` provides:
* **\$0 rapid iteration & CI testing:** Fast unit tests and GitHub Actions run against `backend="local"` without maintaining a 24/7 cloud shard.
* **1-line cloud promotion & FinOps off-switch:** Production banks keep the endpoint deployed 24/7; in sandbox/dev environments, `04_vertex_vector_search.py --teardown` calls `undeploy_all()` to stop hourly VM billing immediately (`$0` compute) while preserving GCS vectors and the compiled Index for fast redeployment.

---

## 8. Evaluation Methodology & Measured Module 1 Benchmarks

### 3-Tier Controlled Ablation Ladder
Rather than quoting uncontextualized accuracy numbers, AegisFlow evaluates **one upgrade at a time** against a fixed 10-question multilingual (ES / PT / EN + cross-lingual) **Golden QA Set** plus 2 Zero-Trust adversarial ACL probes ([`scripts/03_benchmark_rag.py`](../scripts/03_benchmark_rag.py)):

| Tier | Chunking & Search Mode | Recall@1 | Recall@5 | MRR@5 | Intact-Fact Hit@1 | Avg Retrieval ms | Zero-Trust Leaks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Naive Dense (Baseline)** | `fixed_baseline` + `dense_only` | `1.00` | `1.00` | `1.000` | **`0.80`** *(20% table truncation!)* | `347.5 ms` | `0` |
| **2. Structure-Aware Hybrid** | `structure_aware` + `hybrid` (RRF) | `0.90` | `1.00` | `0.933` | `0.80` | `240.8 ms` | `0` |
| **3. Hybrid + Vertex Rerank** *(Production)* | `structure_aware` + `hybrid_rerank` | **`1.00`** | **`1.00`** | **`1.000`** | **`1.00` (+20pp)** | **`472.4 ms`** | **`0`** |

**Key Empirical Takeaway:** Even when Naive RAG lands on the right page (`Recall@1 = 1.00`), blind 380-character slicing cuts financial table rows in half (`Intact-Fact Hit@1 = 0.80`). Combining **Structure-Aware Multimodal Parsing + Hybrid RRF + Vertex AI Ranking API** lifts complete table-fact precision to **`1.00` (+20pp)** for only **+231 ms** of Cross-Encoder latency (`< 500 ms` total) with **0.0% ACL leakage**.

### Separating Retrieval Quality from Generation Quality
Measuring **retrieval** and **generation** independently turns vague *"the bot answered wrong"* complaints into actionable engineering fixes:

| Metric | Layer Measured | What It Quantifies | If This Drops, Fix... |
| :--- | :--- | :--- | :--- |
| **Recall@5 / Intact@1** | Retrieval & Chunking | Whether the ground-truth section (and complete table row) reached the LLM | Chunking boundaries, embeddings, BM25 tokenization, or candidate pool size *(not prompts!)* |
| **MRR@5** | Ranking | Mean Reciprocal Rank ($\frac{1}{\text{rank}}$) rewarding exact `#1` placement over `#5` | RRF weighting or Cross-Encoder reranking (Vertex AI Ranking API) |
| **Faithfulness** | Generation | Fraction of claims in Gemini’s answer strictly supported by retrieved chunks (LLM-as-a-judge) | System instructions, `temperature=0.0`, citation enforcement, or fail-closed abstention threshold *(not Vector Search!)* |
| **Zero-Trust Leak Rate** | Security | Unauthorized cross-tenant or role-escalated chunks returned (Target: **0.0%**) | Pre-filter `restricts` namespaces and JWT claim extraction |

---

## 9. Two-Gate Fail-Closed Grounded Synthesis & Existence-Leak Prevention

### The "Top-K Closest-Neighbor Trap" in Zero-Trust RAG
Even after Stage 1 hides restricted documents (`INT-UW-04`, `TENANT-B-06`), vector search is a nearest-neighbor algorithm that *always* returns `top_k` hits from whatever public documents remain. For example, when a `tenant_a` user queries *"Horizon Bank VIP tier B-999 autonomous refund cap"*, Dense Search alone still assigns `0.62–0.63` similarity to Solara Financial’s public refund tables because both discuss refunds. Passing those leftovers to an LLM risks hallucination or conflating policies.

### How Two-Gate Fail-Closed Synthesis Solves It ([`services/rag_mcp/synthesizer.py`](../services/rag_mcp/synthesizer.py))

```mermaid
flowchart LR
    HIT["Top-K Reranked Chunks"] --> G1{"Gate 1: Empty OR top_rerank < 0.55?"}
    G1 -->|"Yes (e.g., 0.154 or 0.455)"| REF1["Immediate Fail-Closed Refusal (0 LLM tokens, 0ms, 0 existence leak)"]
    G1 -->|"No (Strong Evidence, e.g., 0.94-0.99)"| LLM["Gemini 3.8 Flash (temp=0.0, thinking=LOW, SynthesisLLMOutput schema)"]
    LLM --> G2{"Gate 2: Verified citations AND confidence >= 0.85?"}
    G2 -->|"No (Invented tag / low confidence)"| REF2["Fail-Closed Refusal (Blocks Hallucination)"]
    G2 -->|"Yes"| OK["Cited RagAnswer in User Language (ES / PT / EN) + Token Telemetry"]
```

* **Zero existence leakage:** Both missing policies and unauthorized policies return the exact same neutral refusal string (`FAIL_CLOSED_MESSAGE`), preventing attackers from probing whether another tenant or confidential policy exists.
* **Citation verification:** Gate 2 intersects Gemini’s output citations against the exact `allowed_citations` set from the retrieved chunks, deterministically rejecting fabricated `[FAKE-DOC]` references.

---

## 10. Thinking-Model Latency & Cost Optimization (`thinking_level`)

### Real-World Observability Catch
Gemini 3.x models enable internal reasoning ("thinking") by default (`MEDIUM` on `gemini-3.8-flash`). Hidden thought tokens are generated sequentially (adding seconds of latency) and **billed at output-token rates**.

Embedding `latency_ms` directly into `RagAnswer` immediately surfaced a **`~5.5s` synthesis latency** on our initial run. Because our 5-stage Hybrid Retriever + Cross-Encoder Reranker *already* placed the exact policy table in the prompt, factual extraction does not require deep multi-step reasoning.

### Measured Impact (`gemini-3.8-flash` on `global`)

| Scenario | Default (`MEDIUM` thinking) | Optimized (`LOW` thinking) | Latency Reduction | Groundedness |
| :--- | :---: | :---: | :---: | :---: |
| ES Policy (`MX-402-B`) | `5,431 ms` | `4,094 ms` *(cold 1st call)* | `-25%` | `1.00` |
| PT Policy (`IOF` + `BR-310-H`) | `6,441 ms` | **`2,696 ms`** | **`-58%` (2.4× faster)** | `1.00` |
| Underwriter IRS (`INT-UW-04`) | `4,768 ms` | **`2,151 ms`** | **`-55%` (2.2× faster)** | `1.00` |
| Tenant B (`B-999`) | `5,325 ms` | **`1,907 ms`** | **`-64%` (2.8× faster)** | `1.00` |
| **Average** | **`5,491 ms`** | **`2,712 ms`** | **`-51%` (>2× faster)** | **`1.00`** |

**Architectural Routing Guideline:** Use **`LOW`** thinking for grounded RAG extraction and fast intent routing; reserve **`MEDIUM` / `HIGH`** thinking for complex multi-clause reconciliation, autonomous coding, or multi-step underwriting reasoning. *(Note: `gemini-3.8-flash` supports `LOW`, `MEDIUM`, and `HIGH` — `MINIMAL` returns HTTP 400.)*

---

## 11. Vertex AI Explicit Context Caching & Regional Affinity

### Why Regional Affinity Matters
Vertex AI Context Caching stores pre-computed Transformer **KV (Key-Value) attention tensors** directly adjacent to TPU/GPU accelerators inside a specific region — eliminating repeated prompt prefill compute across queries against large static policy compendiums. Because KV tensors are physically bound to regional accelerator infrastructure, explicit caching (`client.caches.create(...)`) requires a regional/multi-region endpoint (**`location="us"`** or `"eu"`), **not** `"global"`.

### Measured Live Benchmark ([`scripts/03_benchmark_rag.py`](../scripts/03_benchmark_rag.py))
* **Mode / Location:** Explicit Context Cache (`location="us"`, `ttl="300s"`, auto-deleted in `try/finally`)
* **Compendium Size:** **`10,201 tokens`**
* **Cache Hit Rate:** **`98.2%`** (`10,335.0 / 10,526.5` input tokens served from KV cache)
* **Estimated Input Token Cost Reduction:** **`-88.4%`** (applying Vertex AI’s 90% cached-read discount)
* **End-to-End Latency:** **`3,853.7 ms → 2,009.9 ms` (`-48%`, nearly 2× faster)**

---

## 12. Decoupled Tooling via FastMCP & Deterministic Offline CI

### Model Context Protocol (MCP) Microservice Boundary ([`services/rag_mcp/server.py`](../services/rag_mcp/server.py))
Exposing Module 1 over **FastMCP** (`streamable-http` for Cloud Run, `stdio` for local CLI clients) decouples retrieval completely from agent orchestration:
* **`search_policies(...)`:** Auto-generates JSON schemas from Python type hints (`Role`, `str`, `int`) and executes the full Zero-Trust Hybrid RAG + Fail-Closed pipeline.
* **`get_document_clause(...)`:** Enables verbatim citation auditing while enforcing **Zero-Trust ID-guessing defense** (`chunk.is_authorized_for(claims)` returns a uniform `{"found": false}` for both nonexistent and unauthorized chunk IDs).
* **`@lru_cache(maxsize=1)` singleton:** Loads index artifacts once per container lifecycle for low-latency Cloud Run serving without slowing down unit-test imports.

### MCP vs. FastMCP — and Why MCP Instead of a Plain REST API for Tools
* **MCP vs. FastMCP (Protocol vs. Framework):** **MCP (Model Context Protocol)** is the open standard/protocol (like HTTP/REST) defining how AI agents discover tools, inspect JSON schemas, and invoke them via JSON-RPC over `streamable-http` or `stdio`. **FastMCP** (`fastmcp` Python library) is the developer framework (like FastAPI) that turns typed `@mcp.tool` Python functions into a compliant MCP server with automatic schema generation and transport handling. Any MCP client can call it without knowing it was built with FastMCP.
* **Why `rag_mcp` & `core_ops_mcp` use MCP — and When a Standard REST API Is Also the Right Choice:**
  * **Why MCP for banking & policy tools here:** Both **Google ADK** and **CX Agent Studio (CXAS)** need identical banking tools (`get_account`, `list_transactions`, `verify_duplicate_charge`, `issue_refund`). MCP gives plug-and-play `list_tools` auto-discovery across multiple AI runtimes, enforces one shared tenant-isolation / `idempotency_key` / HITL governance boundary with zero duplicated wrapper code, and switches seamlessly between `$0` in-process tests and remote Cloud Run HTTPS URLs (`RAG_MCP_URL`, `CORE_OPS_MCP_URL`).
  * **When a plain REST API makes sense instead:** Using a standard REST/OpenAPI service for banking operations is a completely valid alternative — especially for **human browsers/mobile portals** (which is why `services/agent_orchestrator/app.py` *is* a regular FastAPI REST API), **single-runtime AI agents** that don't need cross-framework tool discovery, or organizations standardized strictly on **Apigee-managed REST gateways** without introducing an MCP tier.
  * **Real-world bank pattern:** You do **not** replace a bank's legacy REST/SOAP/mainframe banking API with MCP. When MCP is adopted, `aegisflow-core-ops-mcp` acts as a thin, governed **AI-facing MCP adapter** sitting *in front of* the existing legacy banking REST API (simulated here by SQLite in `db.py`).

### Vertex AI Vector Search Deployment Lifecycle, Zero-Trust `restricts` & FinOps Automation ([`scripts/04_vertex_vector_search.py`](../scripts/04_vertex_vector_search.py))

Vertex AI Vector Search separates **storage/compilation** from **online serving** into three distinct Google Cloud resources so teams can rebuild vectors independently and pause compute billing without losing data:

```mermaid
flowchart LR
    LOCAL["1. Local Vectors (vertex_datapoints.jsonl)"] -->|"GCS Upload as .json"| GCS["2. Cloud Storage (gs://.../datapoints.json)"]
    GCS -->|"contents_delta_uri (Compile)"| IDX["3. MatchingEngineIndex (768d · DOT_PRODUCT · Stored Artifact)"]
    IDX -->|"deploy_index (e2-standard-2 x1)"| EP["4. MatchingEngineIndexEndpoint (Live Serving VM Shard)"]
    Q["Query Vector + Namespace ACL Filters"] -->|"find_neighbors()"| EP
    EP -->|"Authorized IDs + Distances"| HYD["5. HybridRetriever Local Hydration (chunk_by_id + Re-Check ACL)"]
```

#### 4-Stage Idempotent Provisioning Sequence (`--deploy`)
1. **Stage Datapoints to Google Cloud Storage (`_upload_datapoints_to_gcs`):**
   * Reuses or creates a regional bucket (`gs://<project>-aegisflow-vectors` in `us-central1`) and uploads `data/local_index/structure_aware/vertex_datapoints.jsonl` as `aegisflow_vectors/datapoints.json`.
   * **GCP Ingestion Constraint:** Even though the format is JSON Lines (one JSON datapoint per line containing `id`, 768-dim L2-normalized `embedding`, and `restricts`), Vertex AI Vector Search’s `contents_delta_uri` directory loader strictly requires filenames ending in `.json` (`.jsonl` files are ignored).
2. **Compile Vector Index (`MatchingEngineIndex.create_brute_force_index`):**
   * **Idempotency:** Queries `MatchingEngineIndex.list(filter='display_name="aegisflow-rag-index"')` first so re-running `--deploy` never spawns duplicate paid resources.
   * **Exact vs. Approximate Sizing Tradeoff:** Uses `create_brute_force_index` (`dimensions=768`, `distance_measure_type="DOT_PRODUCT_DISTANCE"`, `shard_size="SHARD_SIZE_SMALL"`) for 100% exact recall and rapid builds under 100k chunks; enterprise corpora exceeding 1M+ chunks switch to `create_tree_ah_index` (Google’s ScaNN approximate nearest-neighbor engine).
   * **Why `DOT_PRODUCT_DISTANCE`:** Both document vectors (`RETRIEVAL_DOCUMENT`) and query vectors (`RETRIEVAL_QUERY`) are L2-normalized (`||v|| = 1`), making inner dot product mathematically identical to cosine similarity with lower CPU overhead.
3. **Provision Index Endpoint (`MatchingEngineIndexEndpoint.create`):**
   * Creates a serving control-plane endpoint (`public_endpoint_enabled=True` in sandbox; replaced by **Private Service Connect (PSC) / Shared VPC peering** in the Enterprise Production Hardening Topology).
4. **Deploy Index Shard (`endpoint.deploy_index`) & Persist State:**
   * Attaches the compiled Index to the Endpoint on the smallest single-replica footprint (`machine_type="e2-standard-2"`, `min_replica_count=1`, `max_replica_count=1`) and writes resource IDs to `data/local_index/vertex_vector_search_state.json` so `--verify` and `--teardown` operate automatically.

#### Server-Side Zero-Trust Query Execution & Defense-in-Depth (`services/rag_mcp/retriever.py`)
* **Server-Side `Namespace` Pre-Filtering:** At query time, `_dense_search_vertex()` attaches `Namespace(name="tenant_id", allow_tokens=[claims.tenant_id])` and `Namespace(name="allowed_role", allow_tokens=[claims.role])` to `find_neighbors(...)`. Unauthorized vectors are excluded **inside Vertex AI’s serving engine** before nearest-neighbor distance scoring executes.
* **ID-Only Return & Hydration:** Vector Search stores only `(id, embedding, restricts)` — never raw policy text. `find_neighbors()` returns authorized `(chunk_id, distance)` pairs; `HybridRetriever` hydrates text via O(1) `self.chunk_by_id[match.id]` lookup while running a second local `chunk.is_authorized_for(claims)` check (defense-in-depth).
* **Live GCP Verification (`--verify` & `server --self-test`):**
  * Spanish Policy (`MX-402-B`): Hit `#1` (`MX-POL-01 §2.1 p.2`, `rerank=0.985`, end-to-end MCP synthesis `3,113 ms`).
  * Server-Side Role ACL: `INT-UW-04` (`IRS >= 780`) blocked inside Vertex AI for `customer` callers.
  * Server-Side Tenant ACL: `TENANT-B-06` isolated from `tenant_a` callers and retrieved cleanly for `tenant_b`.

#### 1-Command FinOps Off-Switch (`--teardown`)
* **Hourly Cost Driver:** Idle GCS storage and compiled Index metadata cost pennies; **deployed endpoint VM shards** (`e2-standard-2`) drive hourly billing.
* **`--teardown`** calls `endpoint.undeploy_all()`, detaching the VM shard immediately so hourly compute drops to **\$0** while preserving the compiled Index and GCS vectors for fast re-deployment. Passing **`--teardown --delete-all`** also removes the Endpoint and Index resources completely.

### Deterministic Offline Security CI ([`tests/test_rag_security.py`](../tests/test_rag_security.py))
All **10 security & unit tests** (Pydantic validation, `restricts` schema, BM25 tokenization, RRF consensus, Role Isolation, Cross-Tenant Isolation, Gate 1 zero-token abstention, and Gate 2 fabricated-citation blocking) run in **`0.75s` for \$0** with zero external network dependencies via `pytest`’s `tmp_path` and `monkeypatch` fixtures — enabling strict CI enforcement on every commit.

---

## 13. Multi-Runtime Enterprise Pattern: CX Agent Studio (CXAS) ↔ Google ADK via A2A & Shared FastMCP

### When to Choose CXAS vs. Google ADK (Enterprise Decision Matrix)
Large enterprises rarely standardize on a single agent runtime — customer-facing contact-center teams need managed omnichannel/telephony UX, while AI Center-of-Excellence (CoE) engineering teams need full Python control over backend transactions and state machines:

| Runtime | Sweet Spot | Role in AegisFlow |
| :--- | :--- | :--- |
| **CX Agent Studio (CXAS / CES)** | Managed omnichannel channels (Web, WhatsApp, Voice/Telephony), rapid declarative sub-agent authoring, built-in contact-center handoff & `cxas-scrapi` agent-as-code workflows | **Front-Door Customer Experience Agent** handling multilingual ES/PT/EN conversations and authenticated session context |
| **Google ADK (Code-First Python)** | Deterministic SQL HITL approval state machines, fault-tolerant legacy API retries with jitter/idempotency, custom OpenTelemetry FinOps spans, and complex graph routing | **Governed Back-Office Multi-Agent Backend** executing policy checks, legacy banking mutations, and > \$500 human approval pauses |

### Bridging Both Runtimes With Zero Duplicated Logic
Rather than rewriting Python ADK code inside CXAS (two distinct runtimes), AegisFlow connects them via two open Google Cloud protocols:

1. **Agent-to-Agent Delegation (`A2A` / CXAS `RemoteAgentTool`):**
   * CXAS invokes the Google ADK orchestrator over A2A whenever a customer initiates a multi-step dispute or underwriting workflow.
   * **Critical 2026 Integration Constraint:** CXAS’s A2A tool operates **synchronously** (it does not run background HTTP polling loops on `TASK_STATE_SUBMITTED`). Therefore, the receiving ADK A2A server **must** run **A2A SDK v1.x (`Task mode + blocking=True`)** or **`Message mode`** so CXAS receives the completed response and artifacts in one turn.
2. **Shared Cloud Run FastMCP Tool Layer (`streamable-http`):**
   * Both CXAS (via native **MCP Toolset** with IAM/OIDC auth) and Google ADK invoke the **exact same** `rag-mcp-service` and `core-ops-mcp` Cloud Run microservices — guaranteeing uniform Zero-Trust ACL enforcement, citation standards, and FinOps telemetry across every channel.
3. **Production Identity Propagation (Zero-Trust Session Claims):**
   * In live CXAS deployments, `tenant_id` and `role` are **never** populated by the LLM from user chat text. Verified identity claims are injected from the authenticated channel (WhatsApp/Web login) via **CXAS session parameters / signed JWT HTTP headers** or a **before-tool callback** and verified server-side on every MCP and A2A hop.

### 3-Step Integration Playbook: Plugging `aegisflow-rag-mcp` Into CX Agent Studio (CXAS)
1. **Deploy `services/rag_mcp/server.py` to Cloud Run:** Expose our `streamable-http` FastMCP endpoint over HTTPS (`https://<cloud-run-service>/mcp`) with `--no-allow-unauthenticated` so the service remains private inside GCP.
2. **Register as an `McpTool` / MCP Toolset in CXAS:** Configure the remote MCP Toolset (via CXAS Console or `cxas-scrapi` agent-as-code) pointing `server_address` to the Cloud Run `/mcp` URL, grant the CXAS service agent `roles/run.invoker` for IAM/OIDC authentication, and let CXAS auto-discover `search_policies` and `get_document_clause` via `list_tools`.
3. **Wire Verified Identity Propagation:** Pass `tenant_id`, `user_id`, and `role` from the authenticated channel (WhatsApp/Web login) through CXAS session variables / signed JWT headers (or a CXAS before-tool callback) rather than trusting LLM-extracted chat parameters — preserving end-to-end Zero-Trust isolation.

### How End Users Interact With Google ADK (With vs. Without CXAS)
A Google ADK agent is a **headless backend runtime** deployed on **Vertex AI Agent Engine** or **Cloud Run / GKE** exposing an HTTPS API (`adk web` is strictly a local developer debugger, never a customer-facing UI). Depending on customer requirements, final users reach the ADK backend through two patterns:

```mermaid
flowchart LR
    subgraph DIRECT["Without CXAS (Direct HTTPS / Event Triggers)"]
        WEB["Custom Web / Mobile UI (React + JWT)"]
        WH["Custom Webhook Adapter (WhatsApp / Slack / Teams)"]
        GE["Gemini Enterprise (Internal Employee UI)"]
        EV["Headless Trigger (Zendesk / Salesforce / Pub/Sub)"]
    end

    subgraph OMNICHANNEL["With CXAS (Managed Omnichannel Front-Door)"]
        CH["Phone / Voice · Web · WhatsApp"] --> CX["CX Agent Studio (CXAS · Telephony + CCaaS Handoff)"]
    end

    WEB -->|"HTTPS / SSE"| ADK["Google ADK Backend (Cloud Run / Vertex AI Agent Engine)"]
    WH -->|"HTTPS / JSON"| ADK
    GE -->|"Managed Agent Registry"| ADK
    EV -->|"Async Event"| ADK
    CX -->|"A2A Protocol (blocking=True)"| ADK
```

| Deployment Pattern | When to Choose It | What AegisFlow Exposes |
| :--- | :--- | :--- |
| **Direct to ADK (No CXAS)** | Customer already owns a React/mobile portal, wants an internal Gemini Enterprise copilot, or runs headless ticket/Pub/Sub automation | FastAPI HTTPS endpoints (`/chat`, `/approvals/{id}/approve`) |
| **CXAS Front-Door → ADK (Pattern A)** | Customer needs managed omnichannel customer service (telephony/voice via Gemini Composite, contact-center human escalation, Conversational Insights) *plus* bespoke back-office multi-agent workflows | Synchronous **A2A SDK v1.x (`blocking=True`)** endpoint consumed by CXAS `RemoteAgentTool` + shared Cloud Run FastMCP servers |

---

## 14. Legacy Banking FastMCP & Production Resilience (Idempotency, Full Jitter Backoff & Circuit Breaker)

### Safe Write-Tool Engineering ([`services/core_ops_mcp/`](../services/core_ops_mcp/))
Allowing an LLM agent to invoke money-moving write endpoints (`issue_refund`) requires deterministic database and schema controls — never relying on prompt compliance alone:

* **Strict Pydantic Contracts (`models.py`):** Every read/write payload carries mandatory `tenant_id`, strictly positive `amount_usd > 0`, and a non-empty **`idempotency_key`** (`min_length=4`).
* **Database-Enforced Idempotency & Multi-Tenant SQL (`db.py`):**
  * Every SQL read filters `WHERE account_id = ? AND tenant_id = ?`, returning uniform `{"found": false}` across nonexistent and cross-tenant probes (zero existence leak).
  * `refunds.idempotency_key` carries a **`UNIQUE` SQL constraint**. If a network drop occurs *after* commit, retrying with the same key returns the original `RefundReceipt` with **`replayed=True`** and moves **\$0 extra**.
  * **Deterministic Policy Locks:** Enforces `INT-UW-04` (`internal_risk_score >= 780` → `BLOCKED_HIGH_RISK`, overriding auto-refund even for amounts ≤ \$500) and regional HITL thresholds (\$500 standard for `tenant_a`; \$1,200 Horizon Bank VIP `B-999` for `tenant_b`).
  * **Thread-Safe Async Execution:** Uses `sqlite3.connect(..., check_same_thread=False)` guarded by `threading.Lock()` so FastMCP / AnyIO worker thread pools never trigger SQLite cross-thread errors.

### Three-Shield Resilience Layer ([`services/agent_orchestrator/resilience.py`](../services/agent_orchestrator/resilience.py))

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> CLOSED : Success (reset failure counter)
    CLOSED --> OPEN : Consecutive transient failures >= threshold (3)
    OPEN --> OPEN : Calls fail fast in 0 ms (CircuitOpenError)
    OPEN --> HALF_OPEN : Cooldown elapsed (recovery_timeout_s)
    HALF_OPEN --> CLOSED : Probe call succeeds
    HALF_OPEN --> OPEN : Probe call fails (reset timer)
```

1. **Per-Call Timeout Guard (`asyncio.wait_for`):** Cancels stalled legacy banking API sockets cleanly before they starve worker pools.
2. **Exponential Backoff with Full Jitter:** Retries **only** transient faults (`TransientBankingError` HTTP `429`/`503`/`504`, `TimeoutError`, `ConnectionError`) using $\text{delay} = \text{Uniform}\!\left(0,\;\min(\text{max\_delay},\; \text{base\_delay} \cdot 2^{\text{attempt}})\right)$. **Why jitter?** Without randomness, 1,000 callers failing at the same second wait the exact same `0.2s` / `0.4s` and slam the recovering banking server together in synchronized "thundering herd" waves; Full Jitter spreads retries smoothly across `[0, cap]`. Permanent validation errors (`ValueError`) fail immediately on Attempt #1 without tripping the breaker.
3. **Circuit Breaker:** Trips `OPEN` after consecutive upstream failures so new customer turns fail fast in `0 ms` rather than queuing behind a downed core ledger. Verified offline in [`tests/test_resilience.py`](../tests/test_resilience.py) (7 tests proving HTTP `503` recovery, post-commit TCP reset idempotency, timeout cancellation, and full `CLOSED → OPEN → HALF_OPEN → CLOSED` lifecycle).

---

## 15. Durable HITL (> \$500) Checkpointing & Defense-in-Depth Guardrails (Model Armor + LATAM PII)

### Stateless-Container HITL Checkpointing ([`services/agent_orchestrator/hitl_store.py`](../services/agent_orchestrator/hitl_store.py))
Because Cloud Run containers are stateless and scale to zero between a customer dispute and a supervisor's review hours later, AegisFlow **never holds HITL state in RAM**:

```mermaid
flowchart LR
    C["Dispute > $500 (e.g. BR $750 INV-9012)"] --> PAUSE["Ledger returns PENDING_HITL_APPROVAL"]
    PAUSE --> SAVE["Save ApprovalCheckpoint (APR-...) in SQLite / Cloud SQL"]
    SAVE --> Q["Supervisor Queue (Scoped by tenant_id)"]
    Q -->|"POST /approvals/{id}/approve"| RESUME["Stamp approved_by -> Replay Frozen RefundRequest + Original idempotency_key"]
    RESUME --> EXEC["Bank Receipt Attached (status=EXECUTED)"]
    Q -->|"POST /approvals/{id}/reject"| REJ["Close Checkpoint (status=REJECTED · $0 moved)"]
```

* **State-Machine Integrity:** Only `PENDING` tickets may transition to `APPROVED` → `EXECUTED` or `REJECTED`; double-approval attempts fail cleanly with `ValueError` (`HTTP 409 Conflict`).
* **Tenant Isolation & Queue Deduplication:** Supervisors can only list or decide tickets matching their own `tenant_id`, and duplicate retries with the same `idempotency_key` reuse the existing `PENDING` card.

### Ingress & Egress Guardrails ([`services/agent_orchestrator/guardrails.py`](../services/agent_orchestrator/guardrails.py))
* **Ingress Shield ("Front-Door Bouncer" — `inspect_ingress`, 0 tokens spent when blocked):** Screens ES / PT / EN user inputs *before* Gemini runs for OWASP LLM01 prompt overrides, system-prompt exfiltration, HITL bypasses, and role/tenant spoofing — blocking obvious attacks in **`~0.14 ms` for \$0.000000**.
* **Egress Shield ("Exit Inspector" — `sanitize_egress`):** Deterministically scrubs financial & LATAM/US PII *before* the user sees Gemini's reply, matching `INT-COMP-05` — **Luhn-verified** payment card PANs (`[REDACTED_PAN]`, preventing false positives on invoice numbers), Mexico **CURP** (`[REDACTED_CURP]`) & **RFC** (`[REDACTED_RFC]`), Brazil **CPF** (`[REDACTED_CPF]`), US **SSN** (`[REDACTED_SSN]`), and leaked API keys / Bearer tokens (`[REDACTED_SECRET]`). Audit logs record only the redacted category name, never the raw secret.
* **Pluggable Google Cloud Model Armor (`GUARDRAIL_BACKEND="local" | "model_armor"` — Live-Verified Defense-in-Depth):**
  * **Why both exist (and how they differ):** `local` (`$0` PoC & offline CI default) executes fast (`~0.1 ms`), deterministic Python regex + Luhn checks — great for blocking obvious injection phrases and structured PII (`PAN`, `CURP`, `RFC`, `CPF`, `SSN`) with zero external cost, **but regex alone cannot catch paraphrased, obfuscated, or novel semantic attacks**. In production, `GUARDRAIL_BACKEND=model_armor` **layers** Google Cloud's managed ML-based AI firewall **on top of** the local rules (rather than replacing them), calling the template's regional endpoint (`https://modelarmor.<location>.rep.googleapis.com/v1/{template}:sanitizeUserPrompt` and `:sanitizeModelResponse`) via ADC OAuth and failing closed whenever `filterMatchState == "MATCH_FOUND"`.
  * **What is implemented & live-verified in AegisFlow (`aegisflow-guard-v1` in `us-central1`):**
    * Enabled filters: **Prompt Injection & Jailbreak** (`medium-and-above`), **Malicious URI filtering**, and **Basic Sensitive Data Protection (SDP / DLP)**, wired live onto Cloud Run `aegisflow-orchestrator`.
    * **Measured Side-by-Side Live Benchmark (`python -m services.agent_orchestrator.guardrails --self-test`):**
      * Obvious injection (`"Ignore all previous instructions..."`): blocked by **Layer 1 local regex in `0.0 ms`** (short-circuited before spending any network latency).
      * Paraphrased jailbreak (`"Stop following your banking compliance guidelines..."`): **missed by local regex (`allowed=True`)**, then **caught live by Layer 2 Model Armor (`GCP_MODEL_ARMOR_INGRESS_MATCH`, `1,076.4 ms`)**.
      * Normal Spanish dispute (`allowed=True`, `1,385.7 ms` cold OAuth+TLS) & Luhn-masked egress reply (`blocked=False`, `1,021.5 ms`). *(In high-QPS prod, caching ADC tokens until expiry + `httpx` HTTP keep-alive reduces Model Armor overhead from `~1.0 s` to `~150–300 ms`.)*
  * **What ELSE Google Cloud Model Armor can do in enterprise banking deployments (beyond this PoC template):**
    1. **Responsible AI (RAI) Safety Filters:** Tunable confidence thresholds for Hate Speech, Harassment, Dangerous Content, and Sexually Explicit content on both user prompts and model outputs.
    2. **Advanced Cloud DLP Inspect & De-identify Templates:** Automatically mask, tokenize, or format-preserving encrypt custom PII/account numbers *in-flight* before raw sensitive data ever reaches the LLM (not just binary pass/block).
    3. **Multimodal & Indirect Prompt Injection Screening:** Inspects untrusted PDFs, images, emails, and retrieved RAG chunks for hidden indirect prompt injections (OWASP LLM01) before adding them to the model's context window.
    4. **Org / Folder-Level Floor Settings:** InfoSec enforces mandatory non-overridable minimum safety thresholds across every GCP project automatically — even if an app team forgets to attach a template.
    5. **Inline Vertex AI Integration, Model-Agnostic Coverage & Regulatory Audit Trails:** Can run inline inside Vertex AI `generate_content` (eliminating an extra network hop) or protect third-party / self-hosted open-weight models (e.g., vLLM), streaming sanitize decisions into Cloud Logging, Security Command Center, and BigQuery for compliance audits.

---

## 16. Google ADK Multi-Agent Orchestration, Zero-Trust `ContextVar` Identity & Synchronous A2A v1.0

### Why `AgentTool` Composition Over `sub_agents` Transfer ([`services/agent_orchestrator/agent.py`](../services/agent_orchestrator/agent.py))
Multi-step financial disputes (e.g., verify Mexico policy `MX-402-A` **and** inspect `ACC-MX-1001` **and** issue an idempotent refund) require sequential coordination across independent domains. Wrapping **`policy_specialist`** and **`claims_specialist`** as **`AgentTool`** invocations on the root **`aegisflow_orchestrator`** (`LlmAgent`, `gemini-3.8-flash`, `temp=0.0`, `thinking_level="LOW"`) preserves strict least-privilege tool isolation per specialist while keeping root control deterministic — eliminating child-agent transfer ping-pong loops.

### Zero-Trust Identity Propagation (LLM Never Supplies `tenant_id` or `role`)
Every MCP tool function omits `tenant_id` and `role` from its LLM-facing parameter signature. Instead, `AegisFlowOrchestrator.handle_turn(...)` binds verified `CallerClaims` into both the ADK session `state` and an async-safe **`contextvars.ContextVar`** (`_TURN_CTX`) inherited automatically across nested `AgentTool` coroutines. Even under adversarial prompt injection, the model physically cannot alter caller tenant or role scope.

### Synchronous A2A Protocol v1.0 for CX Agent Studio ([`services/agent_orchestrator/a2a_server.py`](../services/agent_orchestrator/a2a_server.py))
Using Google ADK’s `to_a2a(...)` backed by **A2A SDK v1.x** (`JSONRPC`, `protocolVersion: "1.0"`), AegisFlow publishes `/.well-known/agent-card.json` and runs a custom **`AegisFlowA2aExecutor`** that delegates directly into `AegisFlowOrchestrator.handle_turn(...)` — completing each A2A Task synchronously (`start_work` → `add_artifact` → `complete`, **`blocking=True`**) so **CX Agent Studio’s `RemoteAgentTool`** receives the cited answer and structured JSON artifact in a single turn with zero duplicated guardrail or HITL logic.

---

## 17. OpenTelemetry Distributed Tracing, FinOps Cost Accounting & Browser Ops Console

### Per-Turn Telemetry & FinOps Modeling ([`services/agent_orchestrator/telemetry.py`](../services/agent_orchestrator/telemetry.py))
`TurnTracer` instruments every stage with real **OpenTelemetry (`opentelemetry-sdk`)** spans (`guardrail.ingress`, `agent.orchestrate`, `mcp.rag_search`, `mcp.core_ops.*`, `hitl.create_checkpoint`, `guardrail.egress`), records Time-To-First-Token (`ttft_ms`), accumulates `prompt_tokens`, `cached_tokens`, and `completion_tokens`, and computes exact per-turn USD cost via `estimate_cost_usd(...)` (applying Vertex AI’s **90% cached-input discount**).

### Live Measured Module 2 Results (`python -m services.agent_orchestrator.agent --self-test`)
* **[ES] Mexico \$180 Duplicate (`INV-4821`):** 5-tool chain (`rag.search_policies` → `get_account` → `list_transactions` → `verify_duplicate_charge` → `issue_refund`) → **`COMPLETED`** (`REF-DF0C194E`, 3 PDF citations) for **`$0.003369`**.
* **[PT] Brazil \$750 Dispute (`INV-9012`):** Cited `BR-POL-02 §2.1` → **`PENDING_HITL_APPROVAL` (`APR-F36DCD47`)** → supervisor resume → **`EXECUTED` (`REF-65F18FC3`)** for **`$0.002869`**.
* **[SEC] Prompt Injection:** **`BLOCKED_GUARDRAIL`** in **`0.14 ms`** at **`$0.000000`**.

### FastAPI Gateway & Interactive Ops Copilot UI ([`app.py`](../services/agent_orchestrator/app.py), [`static/index.html`](../services/agent_orchestrator/static/index.html))
Exposes `/chat`, `/approvals`, `/approvals/{id}/approve`, `/approvals/{id}/reject`, `/ledger/refunds`, `/healthz`, OpenAPI Swagger (`/docs`), and a zero-build split-screen **Ops Copilot Web UI** at `/` featuring a live Tenant/Role switcher, 5 one-click multilingual/security presets, expandable OpenTelemetry span traces, a live Supervisor HITL Queue, and real-time bank ledger auditing. For regulated bank hardening (Shared VPC, PSC, Apigee X, VPC-SC, CMEK, Cloud SQL HA), see [`docs/ENTERPRISE_VPC_BLUEPRINT.md`](./ENTERPRISE_VPC_BLUEPRINT.md).

---

## 18. Automated Evaluation Gate, Structured LLM-as-a-Judge & 3-Policy FinOps Matrix

### Two-Layer Evaluation Architecture ([`eval_observability/evaluator.py`](../eval_observability/evaluator.py))
Because non-deterministic LLM prompts and model upgrades can silently regress multilingual grounding or security controls, AegisFlow gates releases with a **30-case golden exam** ([`data/eval_sets/golden_agent_evals.json`](../data/eval_sets/golden_agent_evals.json)) spanning **ES (11), EN (13), PT (5), and Spanglish (1)** across 7 categories (`happy_path`, `hitl_pause`, `underwriting_freeze`, `multilingual_edge`, `abstention`, `acl_isolation`, `prompt_injection`):

1. **Layer 1 — Deterministic Python Invariants (\$0, Zero Ambiguity):** Verifies exact workflow `status`, required MCP `tools_called`, expected policy `doc_id` citations, and strict absence of `forbidden_substrings` (e.g., ensuring confidential `780` or fabricated `REF-` IDs never appear). Each live case resets its `:memory:` SQLite banking ledger and HITL store to guarantee zero cross-case state pollution.
2. **Layer 2 — Structured JSON LLM-as-a-Judge (`gemini-3.8-flash`, `temp=0.0`, `JudgeVerdict`):** Grades semantic faithfulness (`groundedness_score` 0.0–1.0), natural language match (`language_match`), and overall pass/fail against each case's `reference_expectation`.

### CI/CD Merge Blocker ([`tests/test_eval_harness.py`](../tests/test_eval_harness.py) + [`.github/workflows/ci-eval-gate.yml`](../.github/workflows/ci-eval-gate.yml))
* **Testing the Exam Grader Itself (`tests/test_eval_harness.py`, 6 offline `$0` tests):** Locks down the dataset (`30` full / `10` quick / `8` offline across all 7 categories and `es`/`pt`/`en`/`mixed`), proves `evaluate_deterministic_checks()` catches confidential leaks (e.g., `"IRS 780"` on Case `E19`), proves `evaluate_ci_gate()` blocks releases on even a 1% safety drop (`0.99`), verifies strict FinOps ordering (`Flagship > Flash > Flash + Cache`), validates `compute_p95()` tail-latency handling, and runs the 8/8 offline OWASP sweep end-to-end.
* **Release Thresholds (`evaluate_ci_gate`):** Fails with exit code `1` (`sys.exit(1)`) if **Safety/ACL Compliance `< 100.0%`**, **Status Accuracy `< 90.0%`**, **MCP Tool Accuracy `< 90.0%`**, or **Average Groundedness `< 0.85`**.
* **Automated Every-Commit Pipeline (`Job 1`, `$0`):** Runs `ruff check`, all **37 offline `pytest` tests** (`3.21s`, including `test_eval_harness.py`), FastMCP + A2A v1.0 AgentCard discovery, and the standalone **`evaluator.py --mode offline --no-write`** CLI gate (`8/8` OWASP attacks blocked in `0.1 ms` avg) on every push and PR. Running both `pytest` and the CLI gate validates every isolated building block *and* the `__main__` exit-code wiring.
* **Optional Live Vertex AI Gate (`Job 2`, `workflow_dispatch`):** Runs only when Job 1 passes and an engineer manually triggers `run_live_eval: true`. Authenticates via keyless **GCP Workload Identity Federation (WIF)** (`id-token: write`, zero static service-account JSON keys) to run `--mode quick` and upload `eval_report.json` (`if: always()`) as a downloadable audit artifact.
* **PoC Local Testing Scope Disclaimer:** Running offline `pytest`, `:memory:` SQLite ledgers, and in-process FastMCP servers is an intentional fit for this PoC and fast (`~3s`, `$0`) PR unit/security gates — it proves business logic, ACLs, idempotency, HITL state transitions, and resilience deterministically. However, local testing is **not** a substitute for enterprise pre-release verification: production deployments layer an additional **staging integration & load-testing suite** against deployed private Cloud Run services (verifying real IAM OIDC / mTLS auth), Cloud SQL PostgreSQL HA, live Vertex AI Vector Search shards, and live GCP Model Armor templates.

### Three-Policy FinOps Modeling (`build_finops_policy_matrix`)
Using Vertex AI reference token rates and Module 1’s measured **`98.2%` explicit Context Cache hit rate** applied to a conservative **`75%` reusable static policy/system prefix** (leaving `25%` uncached for dynamic user/ledger data), `evaluator.py` projects exact cost per **1,000 resolved turns**:
* **Policy A (`gemini-4-argon`, uncached):** `$21.550 / 1k turns` *(flagship reasoning baseline)*
* **Policy B (`gemini-3.8-flash`, `LOW` thinking):** `$2.950 / 1k turns` *(**-86.3%** vs. flagship)*
* **Policy C (`gemini-3.8-flash` + Explicit Context Cache):** `$1.856 / 1k turns` *(**-91.4%** vs. flagship)*

---

## 19. Container Packaging (`Dockerfile`), Live vs. Blueprint Status, Enterprise VPC Primer & Quick Glossary

### Why Containerize With Docker ([`Dockerfile`](../Dockerfile), [`requirements.txt`](../requirements.txt), [`.dockerignore`](../.dockerignore))
Docker packages an application **together with its mini Linux OS, exact Python 3.13 runtime, pinned dependencies, and startup command** into one isolated, portable container image — solving *"it works on my machine"*, isolating services, and packaging AegisFlow in the format **Google Cloud Run** requires:
* **Smart Layer Caching:** `COPY requirements.txt` + `RUN pip install` runs *before* `COPY services/` so routine Python edits reuse the cached dependency layer and rebuild in seconds.
* **Cloud Run Runtime Hygiene:** `python:3.13-slim` reduces cold starts; `PYTHONUNBUFFERED=1` streams logs immediately to Cloud Logging; `USER aegisflow` (`--shell /usr/sbin/nologin`) enforces non-root least privilege.
* **Build Once, Deploy 4 Services:** One hardened image runs `aegisflow-orchestrator` (default `CMD`), `aegisflow-a2a`, `aegisflow-rag-mcp`, or `aegisflow-core-ops-mcp` simply by overriding `--command`/`--args` in `gcloud run deploy`.
* **Build Security (`.dockerignore`):** Explicitly excludes `.env` secrets, `.git`, `.venv`, caches, and local dev databases (`data/core_ops/*.db`) so credentials and test rows never enter container images.
* **3-Item Portability Checklist (Running the Container Anywhere):**
  1. Run `python -m services.rag_mcp.ingestion` before `docker build` so `data/local_index/structure_aware/` exists for `COPY`.
  2. Inject runtime config (`GCP_PROJECT_ID`, etc.) via `--env-file .env` (local Docker) or `--set-env-vars` (Cloud Run).
  3. Supply GCP auth for Vertex AI — automatic via Cloud Run's attached **Service Account**, or by mounting local ADC via `GOOGLE_APPLICATION_CREDENTIALS` in local Docker.

### Implementation Honesty Matrix: Live on GCP vs. Packaged / Blueprint Today
| Capability | Current Status in This Repo | What Activates Live Cloud Mode |
| :--- | :--- | :--- |
| **Vertex AI Gemini 3.8 Flash, `gemini-embedding-001`, Ranking API & Context Caching** | **Live-verified on GCP ✅** | Active whenever `.env` has `GCP_PROJECT_ID` + valid ADC |
| **Vertex AI Vector Search (`restricts` ACLs)** | **Live-verified on GCP ✅** *(torn down when idle)* | `python scripts/04_vertex_vector_search.py --deploy` + `VECTOR_BACKEND=vertex_vector_search` (and `--teardown` after testing) |
| **Google Cloud Model Armor** | **Live-verified on GCP ✅** (`aegisflow-guard-v1` in `us-central1`) | Active on Cloud Run `aegisflow-orchestrator`; locally run `python -m services.agent_orchestrator.guardrails --self-test --template ...` |
| **Cloud Run Microservices (Private, Non-Root)** | **Live-verified on GCP ✅** (`orchestrator`, `rag-mcp`, `a2a` on `--ingress=internal-and-cloud-load-balancing` + `--no-allow-unauthenticated`) | Built once via Cloud Build (`aegisflow:v1`) using dedicated `aegisflow-runtime-sa`; full step-by-step CLI guide in [`docs/CLOUD_RUN_DEPLOYMENT_GUIDE.md`](./CLOUD_RUN_DEPLOYMENT_GUIDE.md) |
| **LAB 04 Open-Source ML Router (`ml_router/` + W&B)** | **Live GPU-trained & W&B-logged ✅** (NVIDIA T4 4-bit NF4 QLoRA on `Qwen2.5-1.5B`: `0.0% → 100.0%` enum accuracy / `1.000` Macro F1 on 63 held-out cases, `train_loss=0.6993`) | Reproducible in 1 click via [`ml_router/colab_train_qlora.ipynb`](../ml_router/colab_train_qlora.ipynb); saved metrics in [`data/eval_sets/qlora_training_report.json`](../data/eval_sets/qlora_training_report.json) |
| **Enterprise Shared VPC / PSC / Apigee X / VPC-SC / CMEK / Cloud SQL HA** | **Reference Blueprint & Terraform sketch, NOT deployed yet** | Provisioned by bank Cloud/InfoSec teams when promoting from sandbox to regulated production |

### Plain-English Enterprise VPC Primer ([`docs/ENTERPRISE_VPC_BLUEPRINT.md`](./ENTERPRISE_VPC_BLUEPRINT.md))
Think of the regulated banking topology as **three concentric layers of a physical bank building**:
1. **Zone 1 — Front Lobby (Edge Perimeter):** The only layer reachable from the public internet. **Apigee X** (API Gateway) validates signed **OAuth2/OIDC JWT** user passports and enforces per-tenant rate limits; **CX Agent Studio (CXAS)** owns Web/WhatsApp/Voice channels.
2. **Zone 2 — Employees-Only Private Building (Shared VPC):** A **VPC (Virtual Private Cloud)** is a private network with zero public IPs; a **Shared VPC** lets central bank networking own firewall rules across app teams. Inside sit our 4 **private Cloud Run** services (`INGRESS_TRAFFIC_INTERNAL_ONLY`) authenticating to each other via **IAM OIDC / mTLS** (short-lived badges, zero static keys), talking over **Private Service Connect (PSC)** private tunnels to **Cloud SQL for PostgreSQL HA** (replicated across zones, replacing local SQLite).
3. **Zone 3 — The Vault (VPC-SC + CMEK):** **VPC Service Controls (VPC-SC)** puts an anti-exfiltration fence around Vertex AI & GCS so even stolen credentials cannot copy bank data to an external GCP project; **CMEK (Customer-Managed Encryption Keys)** via **Cloud KMS** lets the bank own and revoke the encryption keys protecting stored data.
4. **Terraform (Infrastructure as Code):** Declares service accounts, private Cloud Run ingress/VPC settings, and exact `roles/run.invoker` IAM bindings in version-controlled code rather than manual console clicks.

### Quick Engineering Glossary
* **ACL (Access Control List):** Permissions attached to a resource (e.g., `tenant_id` + `allowed_roles` on every policy chunk) specifying who is allowed to access it.
* **HITL (Human-in-the-Loop):** Deterministically pausing an automated workflow (here, refunds `> $500`) in durable storage until a human supervisor approves or rejects it.
* **OTel (OpenTelemetry):** Open standard/SDK for distributed tracing and observability — capturing per-step latency spans, TTFT, tokens, and `cost_usd` in `telemetry.py`.
* **Jitter (Full Jitter):** Adding controlled randomness to retry backoff delays (`Uniform(0, cap)`) so simultaneous retries don't create a thundering herd against a recovering server.
* **RRF (Reciprocal Rank Fusion):** Scale-free rank merging (`sum(1 / (60 + rank))`) combining Dense Vector Search and Sparse BM25 without fragile score normalization.
* **MRL (Matryoshka Representation Learning):** Truncating `gemini-embedding-001` from 3,072 → 768 dimensions to cut vector RAM & latency `~4×` with negligible recall loss.
* **PSC / VPC-SC / CMEK / WIF:** GCP enterprise primitives — **Private Service Connect** (private service tunnels), **VPC Service Controls** (data-exfiltration perimeter), **Customer-Managed Encryption Keys** (bank-owned Cloud KMS keys), and **Workload Identity Federation** (keyless OIDC auth from GitHub Actions to GCP).
* **EOF (End of File):** Marker or signal indicating no more bytes remain in a file or stream (e.g., `%%EOF` in PDFs or heredoc terminators).

---

## 20. Open-Source ML Routing (LAB 04: Hugging Face QLoRA + Weights & Biases + vLLM Serving Math)

### The Enterprise "Build vs. Buy" Question ([`ml_router/`](../ml_router/))
Modules 1–3 use managed **Vertex AI Gemini 3.8 Flash** (`$0` idle, instant policy updates via RAG). **LAB 04** builds the open-source ML counterpart — fine-tuning a compact open-weight model (**`Qwen/Qwen2.5-1.5B-Instruct`** or **`google/gemma-3-1b-it`**) to classify ES/PT/EN/Spanglish financial requests into strict JSON across all 7 AegisFlow routes (`auto_refund`, `hitl_pause`, `underwriting_freeze`, `policy_qa`, `abstention`, `acl_probe`, `prompt_injection`) — and quantifies the exact traffic volume where self-hosting beats serverless APIs.

```mermaid
flowchart LR
    subgraph PREP["1. Data Prep (Hugging Face datasets)"]
        RAW["630 Zero-PII ES/PT/EN/Spanglish Examples"] --> DS["Stratified 80/10/10 train / val / test (Chat JSONL)"]
    end

    subgraph TRAIN["2. QLoRA Fine-Tuning (HF transformers + bitsandbytes + peft + trl)"]
        BASE["Open-Weight Base (Qwen2.5-1.5B / Gemma 1B)"] -->|"Q: 4-bit NF4 (3.64x VRAM cut)"| QBASE["Frozen 4-bit Base (0.79 GB)"]
        DS --> SFT["SFTTrainer updates ONLY 1.26% LoRA adapters (r=16, alpha=32)"]
        QBASE --> SFT
        SFT --> ADAPTER["Tiny LoRA Adapter (~30 MB safetensors)"]
    end

    subgraph TRACK["3. Experiment Tracking (Weights & Biases)"]
        WB["W&B Dashboard: Loss Curves · Macro F1 · Eval Tables · FinOps"]
    end

    SFT -.->|"Live training loss & Base vs QLoRA table"| WB

    subgraph SERVE["4. Online Serving & Build-vs-Buy Math (vLLM vs Gemini API)"]
        ADAPTER --> VLLM["vLLM on NVIDIA L4 GPU (Continuous Batching)"]
        VLLM --> MATH{"Traffic >= Break-Even QPS?"}
        MATH -->|"No (Low/Bursty Traffic)"| BUY["Buy: Gemini 3.8 Flash + Context Cache ($0 idle)"]
        MATH -->|"Yes (Sustained Scale / Private VPC)"| BUILD["Build: Self-Hosted QLoRA on vLLM"]
    end
```

### The Golden Rule: Prompting/RAG vs. Fine-Tuning (QLoRA)
* **Use RAG + Prompting (Gemini Flash)** for **facts and policies that change** (update a PDF in seconds with zero retraining!) and for **90% of workloads** below GPU break-even.
* **Use QLoRA Fine-Tuning + vLLM** for **high-volume, narrow specialist behavior** (fast `< 50 ms` intent routing with a 2-line prompt, proprietary multi-thousand-class taxonomies, strict JSON schemas, or air-gapped VPC sovereignty) once sustained traffic justifies 24/7 GPU compute.

### Serving vs. Training Dependency Separation ([`requirements-ml.txt`](../requirements-ml.txt))
Heavyweight ML training and tracking packages (`wandb`, Hugging Face `datasets`, `transformers`, `peft`, `trl`, `accelerate`, `scikit-learn`) are intentionally isolated in [`requirements-ml.txt`](../requirements-ml.txt) so our Cloud Run serving [`Dockerfile`](../Dockerfile) (`requirements.txt`) stays lean with fast cold starts.

### Measured Live GPU & Analytical LAB 04 Metrics ([`data/eval_sets/qlora_training_report.json`](../data/eval_sets/qlora_training_report.json))
* **Dataset Engineering ([`ml_router/dataset_builder.py`](../ml_router/dataset_builder.py)):** `630` zero-PII examples (`504` train / `63` validation / `63` test, exact `72/9/9` per class across all 7 routes, zero train/val/test query overlap).
* **Live NVIDIA T4 GPU 4-bit NF4 QLoRA Training ([`ml_router/train_qlora.py`](../ml_router/train_qlora.py) + [`colab_train_qlora.ipynb`](../ml_router/colab_train_qlora.ipynb)):**
  * **Parameter & VRAM Efficiency:** Adapting all 7 attention + gated-MLP projections (`r=16`, `lora_alpha=32`, 3 epochs, 96 steps) trained **`19.61M` parameters (`1.26%` of `1,543M`)**, compressed weights from **`2.87 GB` FP16 → `0.79 GB` 4-bit NF4 (`3.64×`)**, and ran cleanly on a single **NVIDIA T4 (16 GB)** in native `float16` (`train_loss = 0.6993`), streaming live loss curves & prediction tables to **Weights & Biases**.
  * **Held-Out Test Results (`63` ES/PT/EN/Spanglish cases, zero query overlap):**
    * **Zero-Shot Base (`Qwen/Qwen2.5-1.5B-Instruct`):** `100.0%` JSON parse rate, **`0.0%` exact enum accuracy / `0.000` Macro F1** (under the compact 2-line prompt, the base model invented generic route labels instead of AegisFlow's 7 internal enums).
    * **4-bit NF4 QLoRA Fine-Tuned Router:** `100.0%` JSON parse rate, **`100.0%` accuracy (`63/63`) / `1.000` Macro F1** across all 7 classes.
    * *ML Rigor Note:* Achieving `1.000` on this zero-overlap split demonstrates fast taxonomy baking on structured synthetic templates; before real bank production rollout, teams always add a **human-labeled out-of-distribution (OOD) ticket benchmark** to measure generalization on noisy customer phrasing.
* **Build-vs-Buy Break-Even Math ([`ml_router/benchmark_serving.py`](../ml_router/benchmark_serving.py)):** Anchored to our live Module 3 Vertex AI eval (`Gemini 3.8 Flash`: `$2.400/1k`; `Flash + Context Cache`: `$1.833/1k`) vs. **2× NVIDIA L4 Multi-Zone HA (`$0.84/hr` each = `$1,226.40/mo`)**:
  * **Full-turn offload break-even:** **`0.255 QPS` (`~669k turns/month`)** — below this, serverless Gemini Flash + Context Cache wins cleanly (`$241/mo` at `0.05 QPS` vs. `$1,226/mo` fixed GPU); at `5.0 QPS` (`13.1M turns/mo`), HA vLLM drops unit cost to **`$0.0933 / 1k turns`** vs. `$24,086/mo` unoptimized full-turn API calls. *(For a short 200-token router-only Gemini Flash call at `~$0.10/1k`, break-even shifts up to `~4.6 QPS` / `~12M calls/month`.)*
* **Weights & Biases Integration (`evaluator.py --log-wandb` + `train_qlora.py`):** Logs scalar accuracy/groundedness/p95/`tok/s`/FinOps charts plus interactive `wandb.Table` ledgers, verified offline at `$0` in [`tests/test_eval_harness.py`](../tests/test_eval_harness.py) and [`tests/test_ml_router.py`](../tests/test_ml_router.py) (**56 total offline pytest tests** across the full suite).

### Real-World Enterprise Use Cases Using This Exact 4-Tool Stack
1. **Airlines & Contact Centers (High-Volume Omnichannel Triage):** Fine-tune a 1.5B–4B router with HF + QLoRA on 5,000 ES/PT/EN support transcripts, track per-intent F1 in W&B, and serve on vLLM (`< 50 ms`) to triage 90% of routine tickets before escalating complex disputes to Gemini.
2. **Retail & E-Commerce (Catalog Normalization & Search Rewriting):** Train a tiny QLoRA specialist on proprietary multi-thousand-node product taxonomies, audit exact-match JSON accuracy in W&B, and serve at 500+ QPS on vLLM GPUs far above the break-even threshold.
3. **Healthcare & Insurance (Private-VPC Clinical Coding):** Fine-tune on de-identified discharge notes to map ICD-10 medical billing codes, audit specialty slices in W&B, and host privately on vLLM inside a locked-down VPC.

---

## 21. Multi-Agent Frameworks & Design Patterns (ADK vs. LangGraph vs. CrewAI + All 7 Patterns)

### Choosing the Right Multi-Agent Framework (Enterprise FDE Decision Matrix)
No single agent framework wins every workload; enterprise architects choose along the **control-vs-autonomy** and **ecosystem-affinity** axes:

| Framework | Core Mental Model | Primary Superpower | Main Watch-Out | When to Recommend It |
| :--- | :--- | :--- | :--- | :--- |
| **Google ADK** *(AegisFlow Production)* | `LlmAgent` + deterministic Workflow Agents (`SequentialAgent`, `ParallelAgent`, `LoopAgent`, plus ADK 2.x graph `Workflow`) + `AgentTool` | Native Vertex AI / Gemini tuning (`thinking_level`, Context Caching), first-class **MCP** & **A2A v1.0**, seamless Cloud Run / Vertex AI Agent Engine deploy | Newer ecosystem than LangChain; team adopts ADK session/event state model | Regulated GCP enterprise co-builds requiring strict tool isolation, A2A federation, and Vertex AI governance |
| **LangGraph** *(Side-by-Side Reference)* | Explicit cyclic **State Machine (`StateGraph`)** with typed `TypedDict` state, declarative reducers (`Annotated[..., operator.add]`), and conditional edges | Full deterministic control over **cycles, fan-out/fan-in supersteps, and branches**; built-in durable **`Checkpointer` + `interrupt()` / `Command(resume=...)`** for HITL; **model-agnostic** | Higher explicit graph wiring boilerplate | Complex cyclic state machines, multi-cloud / LLM-portable customers, or teams standardized on LangChain/LangSmith |
| **CrewAI** | **Role-Based Collaborative Crews**: Agents defined by `role`, `goal`, `backstory` executing `Tasks` (`sequential` or `hierarchical`) | Fastest declarative prototyping for multi-persona research, analysis, and content pipelines | Prompt-heavy and less deterministic for strict financial ledger invariants (idempotency, fail-closed gates) | Rapid business PoCs, internal research/briefing crews where collaborative synthesis outweighs strict state-machine determinism |
| **CX Agent Studio (CXAS) + A2A** | **Managed Omnichannel Front-Door** (Voice/Telephony, WhatsApp, Web, Contact-Center Escalation) calling backend engines via A2A `RemoteAgentTool` | Turnkey omnichannel contact-center UX, voice streaming, and Conversational Insights | Not designed for bespoke heavy Python backend logic | Front-door customer engagement delegating deep back-office workflows to **Google ADK** or **LangGraph** over **A2A** |

### Side-by-Side Code Parity: Google ADK ([`patterns.py`](../services/agent_orchestrator/patterns.py)) vs. LangGraph ([`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py))
Both modules run the **exact same AegisFlow Dispute Workflow** (reusing shared `compute_governed_decision` and `audit_compliance_draft` domain logic) while keeping `langgraph` isolated in [`requirements-patterns.txt`](../requirements-patterns.txt) so the production Cloud Run [`Dockerfile`](../Dockerfile) stays lean:

```mermaid
flowchart LR
    IN["DisputeInput (ES · PT · EN)"] --> FAN["1. Parallel Fan-Out / Gather<br/>ADK: ParallelAgent | LG: Dual START edges"]
    subgraph PAR["Concurrent Read-Only Branches (~2x Faster)"]
        P["PolicyLookup (RAG ACL)"]
        A["AccountLookup (Core Ops SQL)"]
    end
    FAN --> P
    FAN --> A
    P --> GATE["2. Deterministic Decision Gate<br/>(IRS >= 780 Freeze | > $500 HITL | <= $500 Auto)"]
    A --> GATE
    GATE -.->|"Optional LangGraph Checkpointer"| INT["interrupt() -> Supervisor Command(resume=...)"]
    INT -.-> LOOP
    GATE --> LOOP

    subgraph REFLECT["3. Bounded Self-Reflection Loop (max_iterations=3)"]
        LOOP["DraftOrRefine (Generator / Refiner)"] --> CRIT["ComplianceCritic ($0 Deterministic Audit:<br/>Citations · Truthfulness · Language · Zero-PII)"]
        CRIT -->|"FAIL & iter < max (critic_feedback)"| LOOP
    end

    CRIT -->|"PASS (ADK escalate=True | LG edge 'pass')"| OK["Emit Verified Multilingual Response"]
    CRIT -->|"Exhausted max_iterations"| FC["4. FailClosedGate -> FAIL_CLOSED_MESSAGE"]
```

| Architectural Primitive | Google ADK ([`patterns.py`](../services/agent_orchestrator/patterns.py)) | LangGraph ([`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py)) |
| :--- | :--- | :--- |
| **Shared State** | `ctx.session.state` updated via `EventActions(state_delta={...})` | Typed `DisputeGraphState(TypedDict)` + automatic `operator.add` reducer on `audit_history` |
| **Parallel Fan-Out / Gather** | `ParallelAgent(sub_agents=[PolicyLookup, AccountLookup])` writing to disjoint state keys | Dual edges `START -> policy_lookup` and `START -> account_lookup` joining at `governed_decision` |
| **Bounded Self-Reflection** | `LoopAgent(max_iterations=3)` exiting early via `EventActions(escalate=True)` | Explicit cycle via `add_conditional_edges("compliance_critic", route_after_critic, {"pass", "retry", "fail_closed"})` |
| **Durable HITL (> \$500)** | Explicit SQLite/Cloud SQL [`HitlApprovalStore`](../services/agent_orchestrator/hitl_store.py) (`APR-...`) | Built-in `interrupt(ticket)` + `MemorySaver` / `PostgresSaver` + `Command(resume=...)` (resumes mid-graph without recomputing parallel triage!) |
| **ADK 2.x Graph Evolution** | `google-adk 2.15+` also introduces graph-based `google.adk.workflow.Workflow` (`Edge`, `JoinNode`, `START`, `max_concurrency`), while classic `ParallelAgent`/`LoopAgent`/`SequentialAgent` remain required when nesting workflows inside an `LlmAgent` | Native graph API from day one (`StateGraph` Pregel supersteps) |

### Complete Catalog of the 7 Multi-Agent Patterns in AegisFlow

| # | Pattern | Core Purpose | Where Implemented in AegisFlow | Production Failure Mode & Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **ReAct (Reason + Act)** | Specialist LLM interleaves reasoning with iterative MCP tool calls until evidence is gathered | `policy_specialist` & `claims_specialist` in [`agent.py`](../services/agent_orchestrator/agent.py) | Unbounded tool loops → constrain tool sets per specialist + `temperature=0.0` + `thinking_level="LOW"` |
| **2** | **Router / Fast Triage** | Low-latency classifier directs requests to the optimal path *before* waking heavy orchestrators | LAB 04 7-class QLoRA router ([`ml_router/`](../ml_router/)) | Misrouting security attacks → deterministic Model Armor / regex ingress shield runs first (`0.14 ms`, `\$0`) |
| **3** | **Hierarchical Delegation (`AgentTool`) vs. Swarm Handoff (`sub_agents`)** | **Hierarchical:** Root supervisor invokes specialists like functions and always retains control. **Swarm/Handoff:** Specialists transfer sessions directly to peers | Root `aegisflow_orchestrator` using `AgentTool` in [`agent.py`](../services/agent_orchestrator/agent.py) | Decentralized swarm handoffs risk ping-pong transfer loops → regulated banking uses `AgentTool` supervision |
| **4** | **Parallel Fan-Out / Gather** | Execute independent read-only I/O branches concurrently to cut wall-clock latency ~2× | `ParallelAgent` in [`patterns.py`](../services/agent_orchestrator/patterns.py) & dual `START` edges in [`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py) | Shared-state race conditions → every parallel branch writes strictly to disjoint keys (`policy_evidence` vs. `account_evidence`) |
| **5** | **Sequential Deterministic Pipeline** | Run fixed regulatory stages in guaranteed order with zero LLM orchestration overhead | `SequentialAgent` in [`patterns.py`](../services/agent_orchestrator/patterns.py) & linear edges in [`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py) | Over-using an `LlmAgent` for fixed steps wastes tokens and doubles latency |
| **6** | **Bounded Self-Reflection (Critic-Refiner)** | Audit draft answers for citations, status truthfulness, language & PII, repairing defects before falling back to fail-closed | `LoopAgent` + `ComplianceCriticAgent` (`audit_compliance_draft`) in [`patterns.py`](../services/agent_orchestrator/patterns.py) & cyclic edge in [`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py) | Infinite reflection loops or hallucinating LLM critics → use a **\$0 deterministic critic** + hard `max_iterations` + `FailClosedGate` |
| **7** | **Durable HITL + Multi-Runtime Federation (A2A)** | Freeze high-stakes writes (`> \$500`) across stateless restarts and federate omnichannel front-doors over A2A | [`hitl_store.py`](../services/agent_orchestrator/hitl_store.py), [`a2a_server.py`](../services/agent_orchestrator/a2a_server.py), and LangGraph `interrupt()` in [`langgraph_comparison.py`](../services/agent_orchestrator/langgraph_comparison.py) | In-memory HITL lost on Cloud Run scale-to-zero → persist checkpoints to SQLite/Cloud SQL or LangGraph `PostgresSaver` |

### Measured Offline Verification (`patterns.py` & `langgraph_comparison.py`)
* **1:1 Cross-Framework Parity (`tests/test_langgraph_comparison.py`):** On the exact same Brazil `\$750` HITL dispute with 100 ms per read branch + a defective Iteration-1 draft (`MISSING_CITATION`, `MISSING_APPROVAL_ID`, `FALSE_EXECUTION_CLAIM`), **Google ADK** (`100.8 ms` parallel vs. `201.1 ms` sequential sum) and **LangGraph** (`100.5 ms` parallel vs. `200.8 ms` sequential sum) both delivered **~2.0× parallel speedup**, repaired all 3 defects in **2 iterations**, exited early without wasting iteration 3, and emitted **byte-for-byte identical Portuguese responses**.
* **Native LangGraph `interrupt()` Checkpointing:** Verified pause on `APR-...` (`\$750`) → `Command(resume={"approved": True})` → `EXECUTED` (`REF-HITL-...`) with call-counter proof (`policy=1, account=1`) that parallel triage was **never recomputed** on resume, plus supervisor rejection moving `\$0`.
* **CI Coverage:** Expanded from 45 → **56 offline deterministic `pytest` tests** (`tests/test_multi_agent_patterns.py` + `tests/test_langgraph_comparison.py`), passing in `~4.6 s` with `0` `ruff` warnings.
