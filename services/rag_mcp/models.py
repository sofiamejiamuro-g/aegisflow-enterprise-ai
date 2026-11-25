"""Step 2A: Pydantic data contracts for Module 1 (Zero-Trust Multilingual Hybrid RAG).

Think of this file as the "official forms" every piece of data must fill out before
moving between our ingestion pipeline, search index, LLM synthesizer, and MCP server.

Why Pydantic instead of plain Python dicts?
1. Security safety: Missing `tenant_id` or an invalid `role` crashes IMMEDIATELY at runtime
   instead of silently returning wrong or leaked records.
2. Zero-trust mapping: Every `DocumentChunk` carries its own ACL badge (`tenant_id` +
   `allowed_roles`), which maps 1:1 to Vertex AI Vector Search `restricts` filters.
3. Auto-schemas: FastMCP and Gemini structured outputs read Pydantic models directly.
"""

# `Literal` (from Python's built-in `typing` module) locks a variable to a closed list of exact values.
from typing import Literal

# `BaseModel` is Pydantic's parent class that adds automatic type validation + JSON serialization.
# `Field` lets us attach extra validation rules (min_length, >=, <=, defaults) and schema descriptions.
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# REUSABLE TYPE ALIASES (Define allowed values ONCE so every class stays in sync)
# ---------------------------------------------------------------------------

# Only these 4 exact strings are valid roles anywhere in our app.
# Trying to pass role="superadmin" or role="admin" immediately raises a ValidationError.
Role = Literal["customer", "analyst", "underwriter", "auditor"]

# Only Spanish, English, and Portuguese are valid document/query languages in our corpus.
Language = Literal["es", "en", "pt"]


# ---------------------------------------------------------------------------
# 1. CALLER IDENTITY CONTRACT (Who is asking?)
# ---------------------------------------------------------------------------
# Inheriting `(BaseModel)` gives this class runtime validation + `.model_dump()` / `.model_dump_json()`.
class CallerClaims(BaseModel):
    """Identity badge of the person making a search request.

    In production, an API gateway verifies a signed OAuth/JWT token and extracts these
    claims. We NEVER trust a user typing "I am an underwriter" inside chat text.
    """

    # `: str` means this field MUST be a string.
    # `...` (Ellipsis) inside Field() means REQUIRED (caller cannot omit it).
    # `min_length=1` rejects an empty string "" so nobody can pass blank IDs.
    user_id: str = Field(..., min_length=1, description="User ID recorded in audit logs")

    # Required company/tenant boundary (e.g., "tenant_a" vs "tenant_b").
    tenant_id: str = Field(..., min_length=1, description="Company/tenant boundary (e.g., tenant_a)")

    # Uses our `Role` Literal alias above — strictly one of the 4 allowed roles.
    role: Role = Field(..., description="Permission level deciding which internal docs are visible")


# ---------------------------------------------------------------------------
# 2. SOURCE DOCUMENT CATALOG CONTRACT (Metadata for each PDF file)
# ---------------------------------------------------------------------------
class DocumentMetadata(BaseModel):
    """Catalog metadata for one source PDF file (simulating a company DMS or GCS catalog)."""

    # Short, stable ID used inside citations (e.g., "MX-POL-01") — never empty.
    doc_id: str = Field(..., min_length=1, description="Short stable code used in citations (e.g., MX-POL-01)")

    # Exact PDF file name located under `data/policies/`.
    filename: str = Field(..., min_length=1, description="PDF filename inside data/policies/")

    # Human-readable title displayed to users and attached to embeddings for better context.
    title: str = Field(..., min_length=1, description="Human-readable policy title")

    # Uses our `Language` Literal alias ("es", "en", or "pt").
    language: Language = Field(..., description="Primary language of the PDF (es, en, or pt)")

    # Which company owns this document (enforces multi-tenant isolation).
    tenant_id: str = Field(..., min_length=1, description="Tenant that owns this policy")

    # `list[Role]` = a list where EVERY item must be a valid Role.
    # `min_length=1` = rejects an empty list `[]` (every doc must authorize at least 1 role).
    allowed_roles: list[Role] = Field(
        ...,
        min_length=1,
        description="Roles allowed to retrieve passages from this PDF",
    )


# ---------------------------------------------------------------------------
# 3. INDEXED CHUNK CONTRACT (What gets stored in Vector Search + BM25)
# ---------------------------------------------------------------------------
class DocumentChunk(BaseModel):
    """One searchable piece of a PDF stored in BOTH Vertex AI Vector Search and BM25.

    Every chunk carries:
    - Provenance (`doc_id`, `section`, `page_number`) -> enables exact inline citations.
    - Access badge (`tenant_id`, `allowed_roles`) -> enables zero-trust pre-filtering.
    - Experiment tag (`chunking_strategy`) -> lets us compare naive vs. structure-aware RAG.
    """

    # Unique deterministic identifier for this chunk (used as the vector ID in Vertex AI Vector Search).
    chunk_id: str = Field(..., min_length=1, description="Unique ID (e.g., MX-POL-01__p2__c1)")

    # Parent document ID so we can trace any chunk back to its source PDF.
    doc_id: str = Field(..., min_length=1)

    # Parent document title (helpful for rerankers and human debugging).
    title: str = Field(..., min_length=1)

    # Section heading preserved by our multimodal parser (e.g., "§2.1 Refund Thresholds").
    section: str = Field(..., min_length=1, description="Heading path (e.g., '§2.1 Refund Thresholds')")

    # `int` with `ge=1` ("greater than or equal to 1") — PDF pages start at page 1, never 0 or -1.
    page_number: int = Field(..., ge=1, description="1-based page number inside the source PDF")

    # Primary language of the chunk ("es", "en", or "pt").
    language: Language

    # Security badge copied from DocumentMetadata onto EVERY chunk so search can pre-filter.
    tenant_id: str = Field(..., min_length=1)

    # Roles authorized to see this chunk (must contain at least 1 valid role).
    allowed_roles: list[Role] = Field(..., min_length=1)

    # The actual text or Markdown-formatted financial table extracted from the PDF.
    content: str = Field(..., min_length=1, description="Extracted text or Markdown table")

    # Optional boolean (`default=False` means if omitted, Python sets it to False).
    # Lets us verify our parser kept financial tables intact during Day 2 benchmarks!
    has_table: bool = Field(default=False, description="True when chunk contains a financial table")

    # Tracks WHICH parser produced this chunk ("fixed_baseline" vs. "structure_aware").
    # Default value after `=` makes it optional and defaults to "structure_aware".
    chunking_strategy: Literal["fixed_baseline", "structure_aware"] = "structure_aware"

    # Method (`self` refers to this specific DocumentChunk instance; `-> str` promises it returns a string).
    def citation_label(self) -> str:
        """Return the standardized inline citation tag for LLM answers."""
        # f-string inserts the chunk's fields into one uniform format: e.g. "[MX-POL-01 §2.1 p.2]"
        return f"[{self.doc_id} {self.section} p.{self.page_number}]"

    # Takes a validated `CallerClaims` object and returns True/False (`-> bool`).
    def is_authorized_for(self, claims: CallerClaims) -> bool:
        """Check zero-trust ACLs: caller MUST match tenant AND hold an allowed role."""
        # Both checks must pass: (1) exact same company AND (2) caller's role is inside allowed_roles.
        return self.tenant_id == claims.tenant_id and claims.role in self.allowed_roles

    # Converts our Python ACL fields into the exact JSON structure Vertex AI Vector Search requires.
    def to_vertex_restricts(self) -> list[dict[str, object]]:
        """Format ACL metadata into Vertex AI Vector Search `restricts` JSONL format.

        Vertex AI Vector Search filters vectors using these namespaces BEFORE measuring
        distance, guaranteeing unauthorized chunks are mathematically invisible.
        """
        # Returns 2 filter namespaces:
        # 1. "tenant_id": only allows queries matching this exact tenant
        # 2. "allowed_role": only allows queries whose role is in this list
        # `list(self.allowed_roles)` makes a fresh copy so callers can't accidentally mutate this chunk.
        return [
            {"namespace": "tenant_id", "allow": [self.tenant_id]},
            {"namespace": "allowed_role", "allow": list(self.allowed_roles)},
        ]


# ---------------------------------------------------------------------------
# 4. RETRIEVAL RESULT CONTRACT (One search hit + full score breakdown)
# ---------------------------------------------------------------------------
class RetrievedChunk(BaseModel):
    """A single search hit paired with full scoring provenance across every RAG stage.

    Keeping all 4 scores lets us inspect WHY a chunk ranked #1 (and debug retrieval failures).
    """

    # Embeds the full validated `DocumentChunk` object inside this search result (composition!).
    chunk: DocumentChunk

    # `float | None = None` is a Python union type: holds a float once scored, or None if not used.
    # For example, a chunk found ONLY by BM25 starts with dense_score=None.
    dense_score: float | None = None    # Semantic cosine similarity (gemini-embedding-001)
    bm25_score: float | None = None     # Exact keyword score (BM25)

    # Combined Reciprocal Rank Fusion score (defaults to 0.0 until RRF fusion runs).
    rrf_score: float = 0.0

    # Final Cross-Encoder relevance score from Vertex AI Ranking API (None if reranking is disabled).
    rerank_score: float | None = None


# ---------------------------------------------------------------------------
# 5. FINAL RAG OUTPUT CONTRACT (Returned to users, agents, and FastMCP callers)
# ---------------------------------------------------------------------------
class RagAnswer(BaseModel):
    """Final grounded response returned by the RAG synthesizer and exposed over FastMCP."""

    # Original user question (useful for audit logs & Module 3 eval tracing).
    query: str

    # Final grounded answer synthesized by Gemini (or safe refusal text if abstained=True).
    answer: str

    # `default_factory=list` calls `list()` to create a brand-new empty list for EACH RagAnswer.
    # (Classic Python gotcha: never write `= []` directly as a mutable default!)
    citations: list[str] = Field(default_factory=list)

    # Bounded float between 0.0 and 1.0 (`ge` = greater/equal, `le` = less/equal).
    # If this falls below 0.85, our synthesizer triggers fail-closed abstention.
    groundedness_confidence: float = Field(..., ge=0.0, le=1.0)

    # Security/safety flag: True when the system refused to answer instead of guessing/hallucinating.
    abstained: bool = Field(
        default=False,
        description="True when fail-closed rule triggers (missing or unauthorized evidence)",
    )

    # Optional human-readable reason why abstention triggered (None when abstained=False).
    abstain_reason: str | None = None

    # Exact chunk IDs passed into Gemini's prompt — critical for calculating Recall@5 in evals!
    retrieved_chunk_ids: list[str] = Field(default_factory=list)

    # LLM-native FinOps & latency telemetry captured on every call (feeds Module 3 Observability!).
    # `ge=0.0` / `ge=0` guarantees latency and token counts can never be negative.
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
