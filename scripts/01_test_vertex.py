"""Step 1 Smoke Test: Verify Vertex AI authentication, Gemini generation, and embeddings."""

# Standard library module to read environment variables (like GCP_PROJECT_ID) from the OS
import os

# Reads KEY=VALUE lines from our local `.env` file and loads them into `os.environ`
from dotenv import load_dotenv

# `genai` is the modern Google GenAI SDK entry point (creates the API client)
# `types` holds typed configuration classes (e.g., EmbedContentConfig, GenerateContentConfig)
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. CONFIGURATION & DUAL CLIENT SETUP (Global LLMs + Regional Embeddings)
# ---------------------------------------------------------------------------

# Load variables from `.env` into memory. (On Cloud Run, `.env` won't exist and
# Cloud Run's own environment variables will be read automatically instead.)
load_dotenv()

# Bracket syntax `os.environ[...]` FAILS LOUDLY with a KeyError if missing —
# good engineering practice for required config so bugs never hide silently.
project_id = os.environ["GCP_PROJECT_ID"]

# Newer Gemini 3.8 / 4 models run on the "global" (or multi-region "us"/"eu") endpoint
# for dynamic global routing and higher availability.
llm_location = os.environ.get("GCP_LLM_LOCATION", "global")

# Embeddings (gemini-embedding-001) and Vertex AI Vector Search run in a regional endpoint.
regional_location = os.environ.get("GCP_LOCATION", "us-central1")

flash_model = os.environ.get("GEMINI_FLASH_MODEL", "gemini-3.8-flash")
embedding_model = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")

# Because genai.Client is an explicit object (not global state), one process can cleanly
# talk to BOTH the global LLM endpoint and the regional us-central1 embedding endpoint!
# - vertexai=True: Routes calls to Google Cloud Vertex AI using your `gcloud` ADC identity
#   (enterprise IAM, VPC-SC, zero data retention, GCP billing — no API key needed).
llm_client = genai.Client(
    vertexai=True,
    project=project_id,
    location=llm_location,
)

embed_client = genai.Client(
    vertexai=True,
    project=project_id,
    location=regional_location,
)

# ---------------------------------------------------------------------------
# 2. TEXT GENERATION TEST (Gemini 3.8 Flash on `global`)
# ---------------------------------------------------------------------------
print(f"1) Testing {flash_model} (location={llm_location})...")

# `generate_content(...)` sends one request to a Gemini model and waits for the full reply.
gen_resp = llm_client.models.generate_content(
    model=flash_model,
    contents="In one short sentence, what does Reciprocal Rank Fusion do in Hybrid RAG?",
    config=types.GenerateContentConfig(
        temperature=0.0,        # 0.0 = deterministic/factual (best for enterprise RAG & evals)
        max_output_tokens=200,  # Hard cap on response length to protect latency & cost
    ),
)

# `gen_resp.text` extracts the generated text; `.strip()` cleans leading/trailing whitespace.
print("   Response:", gen_resp.text.strip())

# `gen_resp.usage_metadata` returns exact server-side token counts — the foundation for
# our FinOps cost-per-request & token accounting in Module 3!
print(
    "   Token usage:",
    gen_resp.usage_metadata.prompt_token_count,
    "prompt tokens /",
    gen_resp.usage_metadata.candidates_token_count,
    "output tokens",
)

# ---------------------------------------------------------------------------
# 3. EMBEDDING TEST (gemini-embedding-001 on `us-central1`)
# ---------------------------------------------------------------------------
print(f"\n2) Testing {embedding_model} (location={regional_location}, Spanish query)...")

# `embed_content(...)` converts text into a dense vector (list of floats) representing
# semantic meaning so we can run similarity search in Vertex AI Vector Search.
emb_resp = embed_client.models.embed_content(
    model=embedding_model,
    contents="¿Cuál es el límite de reembolso sin aprobación humana?",
    config=types.EmbedContentConfig(
        # Asymmetric task_type optimizes the vector space for HOW the text is used:
        # - "RETRIEVAL_QUERY" for short user questions
        # - "RETRIEVAL_DOCUMENT" for long document chunks stored in our index
        task_type="RETRIEVAL_QUERY",
        # Matryoshka Representation Learning (MRL): gemini-embedding-001 natively outputs
        # 3072 numbers, packing the strongest semantic signal up front. Truncating to 768
        # cuts Vector Search memory & latency ~4x with minimal recall loss.
        output_dimensionality=768,
    ),
)

# `emb_resp.embeddings` is ALWAYS a list (one embedding per input item in `contents`).
# Since we passed 1 string, index `[0]` gives its `.values` (a list of 768 floats).
vector = emb_resp.embeddings[0].values

print(f"   Vector length: {len(vector)} floats")
print(f"   First 5 numbers: {[round(x, 4) for x in vector[:5]]}")
print("\n✅ Vertex AI connection, generation & embeddings verified!")
