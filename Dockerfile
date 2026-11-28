# Production Multi-Service Container for Google Cloud Run (--no-allow-unauthenticated)
#
# Build once and deploy any of the 4 AegisFlow microservices by overriding CMD/args:
#   - Orchestrator + UI : python -m services.agent_orchestrator.app (default)
#   - Synchronous A2A   : python -m services.agent_orchestrator.a2a_server
#   - Policy RAG MCP    : python -m services.rag_mcp.server
#   - Core Ops MCP      : python -m services.core_ops_mcp.server

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# Install Python dependencies first to maximize Docker/Cloud Build layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and pre-built local structure-aware index artifacts (zero-PII)
COPY services/ ./services/
COPY data/policies/ ./data/policies/
COPY data/local_index/structure_aware/ ./data/local_index/structure_aware/

# Run as a non-root user for enterprise container security hygiene
RUN useradd --create-home --shell /usr/sbin/nologin aegisflow \
    && mkdir -p /app/data/core_ops \
    && chown -R aegisflow:aegisflow /app
USER aegisflow

EXPOSE 8080

CMD ["python", "-m", "services.agent_orchestrator.app"]
