# AegisFlow Enterprise Production Hardening & VPC Blueprint

> **Design Philosophy:** AegisFlow's reference implementation runs end-to-end in a lightweight sandbox (SQLite + local/GCP toggleable backends) so engineering teams can iterate and execute automated security CI (56 tests) in `~4.6s` for \$0. This blueprint defines the exact **1:1 infrastructure hardening topology** required when promoting AegisFlow into a regulated financial institution (CNBV / Banxico, BACEN, PCI-DSS, SOC 2).

---

## 1. Regulated Banking Network Topology (Zero Public Exposure)

```mermaid
flowchart TB
    subgraph EDGE["Edge & Omnichannel Perimeter"]
        CH["Web / Mobile / WhatsApp / Telephony"] --> APIGEE["Apigee X (OAuth2 / OIDC JWT Validation + Per-Tenant Rate Limits)"]
        CH --> CXAS["CX Agent Studio (Managed Omnichannel + Telephony)"]
    end

    subgraph VPC["Enterprise Shared VPC (Private Egress / Zero Public IPs)"]
        APIGEE -->|"Private Service Connect (PSC)"| ORCH["Cloud Run: aegisflow-orchestrator (internal ingress · IAM OIDC)"]
        CXAS -->|"A2A v1.0 blocking=True (IAM OIDC)"| A2A["Cloud Run: aegisflow-a2a (internal ingress)"]
        ORCH -->|"mTLS / IAM OIDC"| RAG["Cloud Run: aegisflow-rag-mcp (internal)"]
        ORCH -->|"mTLS / IAM OIDC"| OPS["Cloud Run: aegisflow-core-ops-mcp (internal)"]
        A2A -->|"mTLS / IAM OIDC"| RAG
        A2A -->|"mTLS / IAM OIDC"| OPS
        OPS -->|"Private IP (Cloud SQL Auth Proxy)"| CSQL["Cloud SQL for PostgreSQL HA (Refunds UNIQUE idempotency_key + HITL Checkpoints)"]
    end

    subgraph VPCSC["VPC Service Controls (VPC-SC) Data Perimeter — CMEK Encrypted (Cloud KMS)"]
        MA["Google Cloud Model Armor (Regional Endpoint: modelarmor.us.rep.googleapis.com)"]
        LLM["Vertex AI Gemini 3.8 Flash + Explicit Context Cache (Regional Affinity)"]
        VVS["Vertex AI Vector Search (Private PSC Endpoint + Server-Side restricts)"]
        RANK["Vertex AI Ranking API (semantic-ranker-default@latest)"]
        GCS["Cloud Storage Policy & Vector Buckets (CMEK)"]
    end

    ORCH -->|"PSC / Private Google Access"| MA
    ORCH -->|"PSC"| LLM
    RAG -->|"PSC"| VVS
    RAG -->|"PSC"| RANK
    VVS -.-> GCS
```

---

## 2. Sandbox vs. Regulated Production 1:1 Swap Matrix

Every AegisFlow interface (`VectorBackend`, `GuardrailBackend`, `RAG_MCP_URL`, `CORE_OPS_MCP_URL`, SQL repository adapters) is decoupled behind environment variables so **zero business logic changes** between sandbox and bank production:

| Layer | Sandbox Implementation (Working in This Repo) | Regulated Enterprise Production Upgrade |
| :--- | :--- | :--- |
| **Identity & Auth** | `CallerClaims` validated via Pydantic; UI selector simulates JWT | **Apigee X / Identity Platform** verifies signed OAuth2/OIDC JWT; signed claims injected into server headers (never LLM-supplied) |
| **Service-to-Service Auth** | Local ADC / in-process FastMCP | **Cloud Run `--no-allow-unauthenticated`** + per-service **Least-Privilege Service Accounts** (`roles/run.invoker`), or **SPIFFE/SPIRE mTLS** on GKE/Cloud Service Mesh (zero static JSON keys) |
| **Vector Store** | `VECTOR_BACKEND=local` (NumPy) or `vertex_vector_search` (public sandbox endpoint) | **Vertex AI Vector Search** over **Private Service Connect (PSC)** + `create_tree_ah_index` (ScaNN) for 1M+ chunks + server-side `restricts` |
| **Transactional Ledger & HITL** | SQLite (`CoreOpsDatabase`, `HitlApprovalStore`) with `UNIQUE(idempotency_key)` | **Cloud SQL for PostgreSQL (Private IP, Regional HA)** running the identical relational schema & `UNIQUE(idempotency_key)` lock |
| **AI Security Guardrails** | `GUARDRAIL_BACKEND=local` (ES/PT/EN regex + Luhn PII redaction) | `GUARDRAIL_BACKEND=model_armor` calling regional **Google Cloud Model Armor** templates + **Sensitive Data Protection (DLP)** |
| **Data Exfiltration & Encryption** | Standard Google-managed encryption | **VPC Service Controls (VPC-SC)** perimeter + **Customer-Managed Encryption Keys (CMEK)** via Cloud KMS on Vertex AI, GCS, and Cloud SQL |
| **Observability & Audit** | OpenTelemetry `TurnTracer` spans + per-turn `cost_usd` JSON | OTLP exporter to **Cloud Trace**, **Cloud Logging** (immutable BigQuery audit sink), and **Cloud Monitoring** FinOps alerts |

---

## 3. Cloud Run Private Microservice Deployment Commands

All four AegisFlow containers build from the single hardened non-root [`Dockerfile`](../Dockerfile) (with [`.gcloudignore`](../.gcloudignore)) and deploy privately (`--no-allow-unauthenticated` + `--ingress=internal-and-cloud-load-balancing`, live-verified in [`docs/CLOUD_RUN_DEPLOYMENT_GUIDE.md`](./CLOUD_RUN_DEPLOYMENT_GUIDE.md)):

```bash
export PROJECT_ID="aegisflow-sandbox"
export REGION="us-central1"
export IMAGE="us-central1-docker.pkg.dev/${PROJECT_ID}/aegisflow/aegisflow:v1"
export RUNTIME_SA="aegisflow-runtime-sa@${PROJECT_ID}.iam.gserviceaccount.com"
export MA_TEMPLATE="projects/${PROJECT_ID}/locations/${REGION}/templates/aegisflow-guard-v1"

# 1. Build & push once via Cloud Build
gcloud builds submit --tag "${IMAGE}"

# 2. Deploy Policy RAG FastMCP Server (Private IAM-authenticated + Internal/LB Ingress)
gcloud run deploy aegisflow-rag-mcp \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --service-account "${RUNTIME_SA}" \
  --ingress internal-and-cloud-load-balancing \
  --no-allow-unauthenticated \
  --min-instances 0 \
  --command "python" --args "-m,services.rag_mcp.server" \
  --set-env-vars "GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GENAI_LOCATION=global,VECTOR_BACKEND=local"

# 3. Deploy Core Banking FastMCP Server (Private IAM-authenticated + Internal/LB Ingress)
gcloud run deploy aegisflow-core-ops-mcp \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --service-account "${RUNTIME_SA}" \
  --ingress internal-and-cloud-load-balancing \
  --no-allow-unauthenticated \
  --min-instances 0 \
  --command "python" --args "-m,services.core_ops_mcp.server"

# 4. Deploy Google ADK Orchestrator + Ops Copilot Web UI + Live Model Armor
gcloud run deploy aegisflow-orchestrator \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --service-account "${RUNTIME_SA}" \
  --ingress internal-and-cloud-load-balancing \
  --no-allow-unauthenticated \
  --min-instances 0 \
  --set-env-vars "GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GENAI_LOCATION=global,VECTOR_BACKEND=local,GUARDRAIL_BACKEND=model_armor,MODEL_ARMOR_TEMPLATE=${MA_TEMPLATE}"

# 5. Deploy Synchronous A2A v1.0 Server (for CX Agent Studio RemoteAgentTool)
gcloud run deploy aegisflow-a2a \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --service-account "${RUNTIME_SA}" \
  --ingress internal-and-cloud-load-balancing \
  --no-allow-unauthenticated \
  --min-instances 0 \
  --command "python" --args "-m,services.agent_orchestrator.a2a_server" \
  --set-env-vars "GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GENAI_LOCATION=global,A2A_PUBLIC_PROTOCOL=https"
```

---

## 4. Terraform Reference Sketch (Private Cloud Run + Least-Privilege IAM OIDC)

```hcl
# Dedicated least-privilege Service Accounts (zero static JSON keys!)
resource "google_service_account" "orchestrator_sa" {
  account_id   = "aegisflow-orchestrator-sa"
  display_name = "AegisFlow Google ADK Orchestrator Runtime"
}

resource "google_service_account" "rag_mcp_sa" {
  account_id   = "aegisflow-rag-mcp-sa"
  display_name = "AegisFlow Zero-Trust RAG FastMCP Service"
}

# Private Cloud Run RAG FastMCP Service (internal Shared VPC ingress only)
resource "google_cloud_run_v2_service" "rag_mcp" {
  name     = "aegisflow-rag-mcp"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"

  template {
    service_account = google_service_account.rag_mcp_sa.email
    vpc_access {
      network_interfaces {
        network    = var.shared_vpc_network
        subnetwork = var.shared_vpc_subnetwork
      }
      egress = "PRIVATE_RANGES_ONLY"
    }
    containers {
      image   = var.aegisflow_image
      command = ["python", "-m", "services.rag_mcp.server"]
    }
  }
}

# Grant ONLY the Orchestrator (and CXAS service agent) IAM OIDC invoke permission
resource "google_cloud_run_v2_service_iam_member" "orchestrator_invokes_rag" {
  name     = google_cloud_run_v2_service.rag_mcp.name
  location = google_cloud_run_v2_service.rag_mcp.location
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.orchestrator_sa.email}"
}
```
