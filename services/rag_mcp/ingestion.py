"""Dual PDF Ingestion & Embedding Pipeline (Baseline vs. Structure-Aware Multimodal).

This module is the production ingestion engine for Module 1 (Zero-Trust Hybrid RAG).
It reads `data/policies/manifest.json` + PDFs and builds TWO indexes side-by-side so we can
scientifically benchmark Naive RAG vs. Structure-Aware Hybrid RAG:

1. `fixed_baseline`  -> Naive `pypdf` raw text extraction + blind fixed-character slicing.
2. `structure_aware` -> Gemini 3.8 Flash multimodal PDF parsing (keeps tables intact via a
                        strict Pydantic LLM Contract!) + `gemini-embedding-001` (768d MRL).

It also writes `vertex_datapoints.jsonl` with Zero-Trust `restricts` ACL namespaces ready
for upload to Google Cloud Storage & Vertex AI Vector Search (`scripts/04_vertex_vector_search.py`).
"""

# Built-in `json` module converts between Python dicts/lists and JSON text strings.
import json

# Built-in `os` module lets us read environment variables like `GCP_PROJECT_ID`.
import os

# `Path` gives clean, object-oriented filesystem paths (e.g., `dir / "file.json"` instead of string concat).
from pathlib import Path

# `numpy` handles fast numerical arrays/matrices in C (used here for our 768-dim embedding vectors).
import numpy as np

# `load_dotenv` loads KEY=VALUE pairs from our local `.env` file into `os.environ`.
from dotenv import load_dotenv

# Official modern Google GenAI SDK (`genai` creates clients; `types` holds typed config & multimodal Parts).
from google import genai
from google.genai import types

# Pydantic defines our internal LLM Contract (`ParsedPdfResponse`) so Gemini outputs guaranteed JSON.
from pydantic import BaseModel, Field

# `PdfReader` from `pypdf` extracts plain flat text from PDFs (used ONLY for our naive baseline).
from pypdf import PdfReader

# Import our Module 1 Data Contracts — guarantees every ingested chunk obeys the exact same schema.
from services.rag_mcp.models import DocumentChunk, DocumentMetadata

# Module-level constants for default local folders (`data/local_index` is ignored in `.gitignore`).
POLICIES_DIR = Path("data/policies")
LOCAL_INDEX_DIR = Path("data/local_index")


# ---------------------------------------------------------------------------
# LLM CONTRACT (Internal Structured-Output Schema for Multimodal PDF Parsing)
# ---------------------------------------------------------------------------
# Why define these two classes HERE instead of in `models.py`?
# Because ONLY `parse_pdf_multimodal()` uses them to talk to Gemini; every downstream module
# (retriever, synthesizer, MCP server) only ever sees our universal `DocumentChunk` contract!
class ExtractedSection(BaseModel):
    """One logical section visually extracted from a PDF page by Gemini."""

    # Required non-empty heading title detected visually on the page (e.g., "§2.1 Tabla de Umbrales").
    section: str = Field(..., min_length=1, description="Exact heading (e.g., '§2.1 Tabla de Umbrales')")

    # Required 1-based page number (`ge=1` prevents page 0 or negative numbers).
    page_number: int = Field(..., ge=1, description="1-based page number where this section appears")

    # Full verbatim text of the section, with any tables formatted cleanly in Markdown (`| col | col |`).
    content: str = Field(
        ...,
        min_length=1,
        description="Verbatim section text with any tables rendered cleanly as intact Markdown tables",
    )

    # Boolean flag set by Gemini indicating whether this section contains a table.
    has_table: bool = Field(..., description="True if this section includes a structured table")


class ParsedPdfResponse(BaseModel):
    """Top-level JSON wrapper returned by Gemini containing all logical sections of one PDF."""

    # Gemini must return a JSON object `{"sections": [...]}` with at least 1 section (`min_length=1`).
    sections: list[ExtractedSection] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# HELPER: Load & Validate the Document Catalog (`manifest.json`)
# ---------------------------------------------------------------------------
def load_manifest(policies_dir: Path = POLICIES_DIR) -> list[DocumentMetadata]:
    """Read `manifest.json` and validate every entry through our `DocumentMetadata` contract."""
    # `/` on a `Path` object cleanly joins folder + filename -> `data/policies/manifest.json`.
    manifest_path = policies_dir / "manifest.json"

    # Read UTF-8 text from disk (preserves Spanish/Portuguese accents) and parse JSON into Python dicts.
    raw_entries = json.loads(manifest_path.read_text(encoding="utf-8"))

    # List comprehension: runs Pydantic validation on every dict; fails loudly if any ACL field is missing!
    return [DocumentMetadata.model_validate(entry) for entry in raw_entries]


# ---------------------------------------------------------------------------
# PARSER 1 (BEFORE): Naive Fixed-Size Baseline (`pypdf` + blind char slicing)
# ---------------------------------------------------------------------------
def parse_pdf_fixed_baseline(
    pdf_path: Path,
    meta: DocumentMetadata,
    chunk_size: int = 380,  # Maximum characters per slice (deliberately tight to expose table splitting)
    overlap: int = 60,      # Characters repeated between adjacent slices so cut words partially overlap
) -> list[DocumentChunk]:
    """Extract raw text with `pypdf` and slice blindly every `chunk_size` chars.

    Why build this? It represents how naive RAG tutorials work — ignoring table layout
    and chopping mid-row — giving us an honest "Before" benchmark to beat!
    """
    # Open the PDF file with `pypdf` (`str(pdf_path)` converts Path -> plain string path).
    reader = PdfReader(str(pdf_path))

    # Empty typed list that will collect every `DocumentChunk` produced across all pages.
    chunks: list[DocumentChunk] = []

    # `enumerate(reader.pages, start=1)` loops through pages while counting 1, 2, 3... automatically.
    for page_num, page in enumerate(reader.pages, start=1):
        # Extract raw flat text. `or ""` guards against blank/image-only pages returning `None`.
        # `.strip()` trims leading/trailing whitespace and empty newlines.
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            # Skip empty pages and jump straight to the next page in the loop.
            continue

        # Sliding-window step size: move forward by `380 - 60 = 320` chars each time so consecutive
        # chunks share 60 overlapping characters. `max(..., 1)` prevents an infinite loop if misconfigured.
        step = max(chunk_size - overlap, 1)
        slice_idx = 0

        # `range(0, len(raw_text), step)` generates starting offsets: 0, 320, 640, ...
        for start in range(0, len(raw_text), step):
            # Python string slicing `[start : end]` grabs up to `chunk_size` characters blindly.
            snippet = raw_text[start : start + chunk_size].strip()
            if not snippet:
                continue

            slice_idx += 1
            # Package this raw slice into our universal `DocumentChunk` contract.
            chunks.append(
                DocumentChunk(
                    # Deterministic ID encodes doc, strategy, page, and slice number.
                    chunk_id=f"{meta.doc_id}__fixed__p{page_num}__c{slice_idx}",
                    doc_id=meta.doc_id,
                    title=meta.title,
                    section=f"Page {page_num} (Fixed Slice {slice_idx})",
                    page_number=page_num,
                    language=meta.language,
                    # Zero-Trust Mapping: copy ACL badges from `manifest.json` onto EVERY chunk!
                    tenant_id=meta.tenant_id,
                    allowed_roles=list(meta.allowed_roles),  # Fresh copy of allowed roles list
                    content=snippet,
                    has_table=False,  # Flat `pypdf` extraction cannot reliably detect/preserve tables
                    chunking_strategy="fixed_baseline",
                )
            )
            # If this slice already reached the very end of the page text, stop looping so we
            # don't emit a redundant tiny trailing slice containing only the last 60 overlap chars.
            if start + chunk_size >= len(raw_text):
                break

    return chunks


# ---------------------------------------------------------------------------
# PARSER 2 (AFTER): Structure-Aware Multimodal Parser (Gemini 3.8 Flash)
# ---------------------------------------------------------------------------
def parse_pdf_multimodal(
    pdf_path: Path,
    meta: DocumentMetadata,
    llm_client: genai.Client,
    model: str,
) -> list[DocumentChunk]:
    """Send raw PDF bytes to Gemini 3.8 Flash to split by headings and preserve intact tables.

    Why multimodal? Gemini *visually sees* borders, columns, and headings just like a human,
    keeping every financial table 100% intact in Markdown alongside its exact page & section.
    """
    # Read the entire binary PDF file from disk as raw `bytes` (not text!).
    pdf_bytes = pdf_path.read_bytes()

    # Clear, strict extraction instructions (Python automatically joins adjacent quoted strings).
    extraction_prompt = (
        "You are an enterprise financial document parser.\n"
        "Extract EVERY section from this PDF verbatim in its original language.\n"
        "Rules:\n"
        "1. Create ONE section entry per logical heading (e.g., '§1.1 ...', '§2.1 ...').\n"
        "2. NEVER split a table across multiple sections — keep the entire table intact "
        "inside its parent section formatted as a clean Markdown table (`| col1 | col2 |`).\n"
        "3. Preserve ALL exact policy codes, numbers, percentages, dollar thresholds, and "
        "acronyms verbatim (do not translate or paraphrase).\n"
        "4. Record the exact 1-based page_number where each section appears.\n"
        "5. Set has_table=true if the section contains a table, otherwise false."
    )

    # Call Gemini 3.8 Flash on Vertex AI (`global` endpoint) with BOTH the binary PDF and prompt.
    response = llm_client.models.generate_content(
        model=model,
        # Passing a list in `contents` sends multimodal inputs together in one request:
        # `types.Part.from_bytes` tags our raw bytes as `application/pdf` so Gemini renders the pages!
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            extraction_prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,                        # 0.0 = deterministic verbatim extraction (no creativity)
            response_mime_type="application/json",  # Tells Gemini to emit pure JSON (no ```json fences)
            response_schema=ParsedPdfResponse,      # Constrains decoding to match our Pydantic LLM Contract!
        ),
    )

    # Deserialize Gemini's JSON text AND validate every field against `ParsedPdfResponse` in 1 line.
    parsed = ParsedPdfResponse.model_validate_json(response.text)

    chunks: list[DocumentChunk] = []
    # Convert each extracted section into our universal `DocumentChunk` contract.
    for idx, sec in enumerate(parsed.sections, start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{meta.doc_id}__struct__p{sec.page_number}__c{idx}",
                doc_id=meta.doc_id,
                title=meta.title,
                section=sec.section.strip(),
                page_number=sec.page_number,
                language=meta.language,
                # Zero-Trust Mapping: stamp document ACL badges onto EVERY extracted chunk!
                tenant_id=meta.tenant_id,
                allowed_roles=list(meta.allowed_roles),
                content=sec.content.strip(),
                has_table=sec.has_table,
                chunking_strategy="structure_aware",
            )
        )

    return chunks


# ---------------------------------------------------------------------------
# EMBEDDING ENGINE: Turn Chunks into 768-Dim Vectors (`gemini-embedding-001`)
# ---------------------------------------------------------------------------
def embed_chunks(
    chunks: list[DocumentChunk],
    embed_client: genai.Client,
    model: str = "gemini-embedding-001",
    dimensions: int = 768,
) -> np.ndarray:
    """Embed every chunk using `gemini-embedding-001` (RETRIEVAL_DOCUMENT + MRL 768 dims).

    Returns a 2D float32 NumPy matrix of shape `(num_chunks, dimensions)`, L2-normalized
    so dot product == cosine similarity (matching Vertex AI Vector Search DOT_PRODUCT_DISTANCE).
    """
    # Will collect one 768-float list per chunk.
    vectors: list[list[float]] = []

    for chunk in chunks:
        # Prepend the section heading onto the chunk body so the vector captures heading context
        # (even if the table cells themselves only contain numbers like "$500 USD").
        text_to_embed = f"{chunk.section}\n\n{chunk.content}"

        # Call `gemini-embedding-001` on Vertex AI (`us-central1` regional endpoint).
        resp = embed_client.models.embed_content(
            model=model,
            contents=text_to_embed,
            config=types.EmbedContentConfig(
                # Asymmetric task_type: RETRIEVAL_DOCUMENT pairs with RETRIEVAL_QUERY at search time.
                task_type="RETRIEVAL_DOCUMENT",
                # `title` gives gemini-embedding-001 document-level context (only valid for RETRIEVAL_DOCUMENT).
                title=f"{chunk.doc_id} — {chunk.title}",
                # MRL (Matryoshka Representation Learning): truncating 3072 -> 768 cuts memory & latency ~4x.
                output_dimensionality=dimensions,
            ),
        )
        # `resp.embeddings` is a list (1 item per input string); `.values` holds the 768 floats.
        vectors.append(resp.embeddings[0].values)

    # Convert Python list-of-lists into a compact 2D NumPy matrix of shape `(num_chunks, 768)`.
    # Why `dtype=np.float32` instead of default `float64`? Half the RAM/disk with zero recall loss!
    matrix = np.array(vectors, dtype=np.float32)

    # L2-normalization (scaling every vector arrow to exact length = 1.0):
    # - `axis=1`: compute the Euclidean length across the 768 columns for EACH row independently.
    # - `keepdims=True`: keeps shape `(num_chunks, 1)` so NumPy can divide every row by its own length.
    # - `np.maximum(norms, 1e-12)`: safety guard preventing division-by-zero on an all-zero vector.
    # Why normalize? Once every vector has length 1.0, fast dot product == exact cosine similarity!
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


# ---------------------------------------------------------------------------
# PERSISTENCE: Save Local Index Cache + Vertex AI Vector Search JSONL File
# ---------------------------------------------------------------------------
def save_index_artifacts(
    strategy_name: str,
    chunks: list[DocumentChunk],
    embeddings: np.ndarray,
    output_root: Path = LOCAL_INDEX_DIR,
) -> Path:
    """Save chunks, NumPy vectors, and Vertex AI Vector Search JSONL to disk.

    Caching locally avoids re-paying embedding API calls while iterating on retrieval & evals.

    PoC Scope & Scalability Disclaimer:
      Saving `chunks.json` and `embeddings.npy` locally is an intentional PoC tradeoff suited
      for small corpora (< ~50k chunks) and $0 offline CI. It is NOT maintainable at enterprise
      scale (100k–1M+ chunks), where loading full matrices/JSON into every container replica
      causes high RAM usage (~3 GB per 1M 768d float32 vectors), linear O(N) CPU scans, and
      full-file rebuilds on document edits. Production scale promotes `vertex_datapoints.jsonl`
      to Vertex AI Vector Search (`Tree-AH`/ScaNN + incremental Stream Updates), hydrates chunk
      text from Cloud SQL / AlloyDB / Firestore / Spanner, and replaces in-memory BM25 with
      managed hybrid search.
    """
    # Build folder path (e.g., `data/local_index/structure_aware`) and create it if needed.
    strategy_dir = output_root / strategy_name
    strategy_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save validated `DocumentChunk` objects as human-readable JSON (used for ID -> text lookup + BM25).
    chunks_path = strategy_dir / "chunks.json"
    chunks_path.write_text(
        json.dumps([c.model_dump() for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Save the 2D float32 embedding matrix in fast binary `.npy` format for $0 local cosine search.
    embeddings_path = strategy_dir / "embeddings.npy"
    np.save(embeddings_path, embeddings)

    # 3. Export Vertex AI Vector Search JSONL format (1 complete JSON object per line):
    #    Each line pairs `id`, `embedding`, and `restricts` (Zero-Trust ACL namespaces!)
    #    ready to upload straight to a GCS bucket via `scripts/04_vertex_vector_search.py`.
    jsonl_path = strategy_dir / "vertex_datapoints.jsonl"
    lines = []
    # `zip(..., strict=True)` walks chunks and vectors together, crashing loudly if counts ever mismatch!
    for chunk, vec in zip(chunks, embeddings, strict=True):
        datapoint = {
            "id": chunk.chunk_id,
            # `float(x)` converts NumPy `np.float32` -> native Python `float` (required by `json.dumps`).
            # `round(..., 6)` keeps the JSONL file clean and compact without losing retrieval precision.
            "embedding": [round(float(x), 6) for x in vec],
            "restricts": chunk.to_vertex_restricts(),
        }
        lines.append(json.dumps(datapoint, ensure_ascii=False))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return strategy_dir


# ---------------------------------------------------------------------------
# ORCHESTRATE FULL DUAL INGESTION (CLI Entry Point)
# ---------------------------------------------------------------------------
def run_ingestion() -> None:
    """Run BOTH naive baseline and multimodal structure-aware ingestion over all 6 PDFs."""
    # Load `.env` into `os.environ` so project ID, locations, and model names are configurable.
    load_dotenv()

    project_id = os.environ["GCP_PROJECT_ID"]
    llm_location = os.environ.get("GCP_LLM_LOCATION", "global")
    regional_location = os.environ.get("GCP_LOCATION", "us-central1")
    flash_model = os.environ.get("GEMINI_FLASH_MODEL", "gemini-3.8-flash")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")

    # Explicit dual clients: `global` for Gemini 3.8 Flash, `us-central1` for embeddings.
    llm_client = genai.Client(vertexai=True, project=project_id, location=llm_location)
    embed_client = genai.Client(vertexai=True, project=project_id, location=regional_location)

    # Load and validate all 6 PDF entries from `data/policies/manifest.json`.
    catalog = load_manifest(POLICIES_DIR)
    print(f"Loaded {len(catalog)} documents from {POLICIES_DIR / 'manifest.json'}\n")

    # Master lists collecting chunks across ALL 6 PDFs for each strategy.
    baseline_chunks: list[DocumentChunk] = []
    structured_chunks: list[DocumentChunk] = []

    for meta in catalog:
        pdf_path = POLICIES_DIR / meta.filename
        print(f"Processing {meta.doc_id} ({meta.language.upper()} | {meta.tenant_id})...")

        # Pipeline A: Naive fixed baseline (`pypdf`).
        # `.extend(...)` adds every chunk into the flat master list (whereas `.append` would nest lists!).
        b_chunks = parse_pdf_fixed_baseline(pdf_path, meta)
        baseline_chunks.extend(b_chunks)

        # Pipeline B: Structure-aware multimodal (`gemini-3.8-flash`).
        s_chunks = parse_pdf_multimodal(pdf_path, meta, llm_client=llm_client, model=flash_model)
        structured_chunks.extend(s_chunks)

        # Generator expression counting how many extracted sections preserved a table intact.
        table_count = sum(1 for c in s_chunks if c.has_table)
        print(
            f"   -> Fixed baseline: {len(b_chunks)} slices | "
            f"Structure-aware: {len(s_chunks)} sections ({table_count} intact tables)"
        )

    # Embed & save Pipeline A (Baseline)
    print(f"\nEmbedding {len(baseline_chunks)} baseline chunks with {embedding_model}...")
    baseline_vecs = embed_chunks(baseline_chunks, embed_client=embed_client, model=embedding_model)
    b_dir = save_index_artifacts("fixed_baseline", baseline_chunks, baseline_vecs)

    # Embed & save Pipeline B (Structure-Aware)
    print(f"Embedding {len(structured_chunks)} structure-aware chunks with {embedding_model}...")
    structured_vecs = embed_chunks(structured_chunks, embed_client=embed_client, model=embedding_model)
    s_dir = save_index_artifacts("structure_aware", structured_chunks, structured_vecs)

    print(f"\n✅ Saved baseline index        -> {b_dir} (shape={baseline_vecs.shape})")
    print(f"✅ Saved structure-aware index -> {s_dir} (shape={structured_vecs.shape})")

    # Visual Proof: Print MX-POL-01 Page 2 side-by-side so you can SEE table breakage vs. preservation!
    print("\n" + "=" * 72)
    print("SIDE-BY-SIDE PROOF: MX-POL-01 Page 2 (Mexico Refund Threshold Table)")
    print("=" * 72)

    print("\n--- [BEFORE] Naive Fixed-Size Baseline (`pypdf` 380-char slices) ---")
    for c in baseline_chunks:
        if c.doc_id == "MX-POL-01" and c.page_number == 2:
            print(f"\n[{c.chunk_id}]\n{c.content}")

    print("\n--- [AFTER] Structure-Aware Multimodal (`gemini-3.8-flash`) ---")
    for c in structured_chunks:
        if c.doc_id == "MX-POL-01" and c.page_number == 2:
            print(f"\n[{c.chunk_id} | section={c.section} | has_table={c.has_table}]\n{c.content}")


# Standard Python guard: runs `run_ingestion()` ONLY when invoked via `python -m services.rag_mcp.ingestion`,
# NOT when `tests/` or another service imports `embed_chunks` or `load_manifest` from this file.
if __name__ == "__main__":
    run_ingestion()
