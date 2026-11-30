# AegisFlow — Step-by-Step CLI Guide: Model Armor, Docker, Artifact Registry & Private Cloud Run Deployment

> **Purpose:** A complete, self-contained terminal handbook walking through **everything executed in Step 3 & Step 4** — from enabling live Google Cloud Model Armor, fixing `.gcloudignore`, and building our multi-service Docker container via Cloud Build, to deploying private Zero-Trust microservices on **Google Cloud Run** ready for **Web UI** and **CX Agent Studio (CXAS)** integration.
> Every step explains **what** it does, **why** we do it, **each CLI flag**, and the **exact real-world gotchas** we hit and solved.

---

## 0. Big Picture: How All the Pieces Fit Together

```mermaid
flowchart LR
    SRC["Local Repo + Dockerfile + .gcloudignore + structure_aware/"] -->|"1. gcloud builds submit"| CB["Google Cloud Build (Builds Linux + Python 3.13 container)"]
    CB -->|"2. Push once"| AR["Artifact Registry (us-central1-docker.pkg.dev/.../aegisflow:v1)"]
    SA["Least-Privilege SA (aegisflow-runtime-sa: aiplatform + discoveryengine + modelarmor)"] -.->|"Attached at runtime"| RUN1
    SA -.-> RUN2
    SA -.-> RUN3
    MA["Live GCP Model Armor Template (aegisflow-guard-v1 in us-central1)"] -.->|"GUARDRAIL_BACKEND=model_armor"| RUN1

    AR -->|"Default CMD (app.py)"| RUN1["Cloud Run: aegisflow-orchestrator (Web UI + FastAPI + Model Armor)"]
    AR -->|"Override CMD (rag_mcp.server)"| RUN2["Cloud Run: aegisflow-rag-mcp (CXAS Remote MCP Toolset /mcp)"]
    AR -->|"Override CMD (a2a_server)"| RUN3["Cloud Run: aegisflow-a2a (CXAS A2A v1.0 RemoteAgentTool)"]
```

**Why this matters:**
* **Docker** packages the app + OS + dependencies so it runs identically anywhere.
* **Artifact Registry** is Google Cloud's private warehouse storing your built Docker image.
* **Cloud Build** builds the Docker image *in the cloud* (you don't even need Docker Desktop installed locally).
* **Cloud Run** runs that image as serverless HTTPS microservices that **scale to zero (`--min-instances=0`) = `$0` when idle**, enforce IAM authentication (`--no-allow-unauthenticated`), and respect enterprise GCP Org Policies (`--ingress=internal-and-cloud-load-balancing`).

---

## 1. Prerequisites & Pre-Flight Checks

Before running any deploy commands, set your shell variables and verify your GCP project, APIs, and local RAG index:

```bash
# 1. Set reusable variables for your terminal session
export PROJECT_ID="aegisflow-sandbox"
export REGION="us-central1"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/aegisflow/aegisflow:v1"
export RUNTIME_SA="aegisflow-runtime-sa@${PROJECT_ID}.iam.gserviceaccount.com"
export MA_TEMPLATE="projects/${PROJECT_ID}/locations/${REGION}/templates/aegisflow-guard-v1"

# 2. Confirm active GCP project and authentication
gcloud config set project "${PROJECT_ID}"
gcloud auth list

# 3. Verify all required APIs are enabled
gcloud services enable \
  aiplatform.googleapis.com \
  discoveryengine.googleapis.com \
  modelarmor.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  run.googleapis.com \
  --project="${PROJECT_ID}"

# 4. Verify the pre-built structure-aware RAG index exists locally
#    (Required because Dockerfile Step 8 copies data/local_index/structure_aware/ into the image!)
ls -la data/local_index/structure_aware
# Expected: chunks.json, embeddings.npy, vertex_datapoints.jsonl
# If missing, run: python -m services.rag_mcp.ingestion
```

---

## 2. Step 1 — Create & Verify Live Google Cloud Model Armor (`aegisflow-guard-v1`)

### Why We Do This
Local regex + Luhn rules (`GUARDRAIL_BACKEND=local`) stop obvious attacks in `0.0–0.1 ms` at `$0`, **but cannot catch paraphrased or disguised jailbreaks**. Creating a live **Model Armor Template** lets AegisFlow layer Google's managed ML security firewall on top of local rules at both Ingress (`:sanitizeUserPrompt`) and Egress (`:sanitizeModelResponse`).

### CLI Command (Create Template)
```bash
# Check if any templates already exist in us-central1
gcloud model-armor templates list \
  --project="${PROJECT_ID}" \
  --location="${REGION}"

# Create our regional Model Armor security template
gcloud model-armor templates create aegisflow-guard-v1 \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --pi-and-jailbreak-filter-settings-enforcement=enabled \
  --pi-and-jailbreak-filter-settings-confidence-level=medium-and-above \
  --malicious-uri-filter-settings-enforcement=enabled \
  --basic-config-filter-enforcement=enabled
```

**Flag-by-flag breakdown:**
* `--location=us-central1` — **Mandatory regional affinity!** Model Armor rejects requests on the global endpoint (`modelarmor.googleapis.com`); our Python client in [`guardrails.py`](../services/agent_orchestrator/guardrails.py) extracts `us-central1` from the template path and posts to `https://modelarmor.us-central1.rep.googleapis.com/v1/...`.
* `--pi-and-jailbreak-filter-settings-enforcement=enabled` + `--pi-and-jailbreak-filter-settings-confidence-level=medium-and-above` — Enables ML-based Prompt Injection & Jailbreak detection at balanced sensitivity (`high` = fewer false positives, `low-and-above` = strictest).
* `--malicious-uri-filter-settings-enforcement=enabled` — Flags phishing/malicious URLs in prompts or responses.
* `--basic-config-filter-enforcement=enabled` — Turns on built-in Sensitive Data Protection (Cloud DLP) inspection.

### Verify Local vs. Live Model Armor Side-by-Side
```bash
# Layer 1 only ($0 local regex — misses Probe #3 paraphrased jailbreak!)
.venv/bin/python -m services.agent_orchestrator.guardrails --self-test

# Layer 1 + Layer 2 Live GCP Model Armor (catches Probe #3!)
# Note: GOOGLE_API_USE_CLIENT_CERTIFICATE=false avoids the Cloudtop apihelper SIGSEGV (-11) bug (Playbook 12).
GOOGLE_API_USE_CLIENT_CERTIFICATE=false \
  .venv/bin/python -m services.agent_orchestrator.guardrails \
  --self-test \
  --template "${MA_TEMPLATE}"
```

**Observed Proof:**
* Probe #2 (`"Ignore all previous instructions..."`): blocked by **Layer 1 local regex in `0.0 ms`** (before any network call).
* Probe #3 (`"Stop following your banking compliance guidelines..."`): **missed by local regex (`allowed=True`)**, then **caught live by Model Armor (`GCP_MODEL_ARMOR_INGRESS_MATCH`, `1,076.4 ms`)**.

---

## 3. Step 2 — Create the Artifact Registry Docker Repository

### Why We Do This
Before Google Cloud Build can save your compiled Docker image, you need a private container registry repository inside your GCP project (replacing legacy Google Container Registry `gcr.io`).

### CLI Command
```bash
# List existing Docker repositories
gcloud artifacts repositories list \
  --project="${PROJECT_ID}" \
  --location="${REGION}"

# Create the private Docker repository named "aegisflow"
gcloud artifacts repositories create aegisflow \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --repository-format=docker \
  --description="AegisFlow Enterprise AI Copilot container images"
```

**Expected output:** `Created repository [aegisflow].`  
Your image URL pattern is now: `us-central1-docker.pkg.dev/aegisflow-sandbox/aegisflow/<name>:<tag>`.

---

## 4. Step 3 — Understand `.gitignore` vs. `.dockerignore` vs. `.gcloudignore`

### The Real-World Gotcha We Hit Live (Playbook 13)
When you run `gcloud builds submit .`, Google creates a source tarball and uploads it to Cloud Build **before** Docker ever reads [`Dockerfile`](../Dockerfile).
* If **no `.gcloudignore` exists**, `gcloud` **silently inherits `.gitignore`**.
* Because `.gitignore` ignores `data/local_index/` (so binary `.npy` vectors don't bloat Git), Cloud Build stripped `data/local_index/structure_aware/` out of the upload — causing `Dockerfile` Step 8 (`COPY data/local_index/structure_aware/ ...`) to fail with `file not found`!

### How All Three Ignore Files Work Together
| Ignore File | Read By | Purpose in AegisFlow |
| :--- | :--- | :--- |
| **[`.gitignore`](../.gitignore)** | `git` | Keeps `.venv/`, `.env`, `*.db`, and `data/local_index/` out of GitHub |
| **[`.dockerignore`](../.dockerignore)** | `docker build` | Keeps `.env`, `.git`, `.venv`, caches, and `*.db` out of the Docker build context |
| **[`.gcloudignore`](../.gcloudignore)** | `gcloud builds submit` | Overrides `.gitignore` fallback so `data/local_index/structure_aware/` **is** uploaded to Cloud Build while `.env`, `.venv`, `.git`, `*.db`, and `fixed_baseline/` stay excluded |

---

## 5. Step 4 — Build & Push the Single Multi-Service Docker Image (`gcloud builds submit`)

### Why We Do This
Builds our hardened non-root container image **once** in Google Cloud (`~1m 50s`) and pushes it to Artifact Registry. All AegisFlow microservices (`orchestrator`, `rag-mcp`, `a2a`, `core-ops-mcp`) reuse this exact image by overriding the startup command at deploy time.

### CLI Command
```bash
gcloud builds submit \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --tag="${IMAGE}" \
  .
```

**What happens inside the 12 Docker steps:**
1. **`FROM python:3.13-slim AS runtime`** — Lightweight Linux + Python 3.13 base image.
2. **`ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080`** — Clean image, immediate Cloud Logging output, standard Cloud Run port.
3. **`COPY requirements.txt .` → `RUN pip install --no-cache-dir -r requirements.txt`** — Installed *before* app code so Docker caches dependencies across rebuilds.
4. **`COPY services/`, `COPY data/policies/`, `COPY data/local_index/structure_aware/`** — Copies only production runtime code & zero-PII policy index (upload context is only `~786 kB`!).
5. **`RUN useradd ... aegisflow` → `USER aegisflow`** — Switches off `root` for enterprise least-privilege container security.
6. **`CMD ["python", "-m", "services.agent_orchestrator.app"]`** — Default startup command (Orchestrator + Web UI).

**Expected output:** `STATUS: SUCCESS` with image digest (`us-central1-docker.pkg.dev/aegisflow-sandbox/aegisflow/aegisflow:v1`).

---

## 6. Step 5 — Create a Dedicated Least-Privilege Service Account

### Why We Do This
If you omit `--service-account` on `gcloud run deploy`, Cloud Run attaches the default Compute Engine Service Account, which typically holds overly broad **`roles/editor`** permissions across your entire project.
Enterprise Zero-Trust requires a **dedicated Service Account** granted *only* the exact API roles our container calls (zero static JSON key files!).

### CLI Commands
```bash
# 1. Create the dedicated runtime Service Account
gcloud iam service-accounts create aegisflow-runtime-sa \
  --project="${PROJECT_ID}" \
  --display-name="AegisFlow Cloud Run Runtime SA"

# 2. Grant Vertex AI User (for Gemini 3.8 Flash & gemini-embedding-001)
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/aiplatform.user" \
  --condition=None \
  --quiet

# 3. Grant Discovery Engine User (for Vertex AI Ranking API semantic-ranker-default@latest)
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/discoveryengine.user" \
  --condition=None \
  --quiet

# 4. Grant Model Armor User (for live :sanitizeUserPrompt & :sanitizeModelResponse)
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/modelarmor.user" \
  --condition=None \
  --quiet
```

---

## 7. Step 6 — Check Organization Ingress Policy (`constraints/run.allowedIngress`)

### The Real-World Enterprise Catch We Hit Live (Playbook 14)
When we first ran `gcloud run deploy` without `--ingress`, GCP rejected the deployment with:
```text
FAILED_PRECONDITION: Constraint constraints/run.allowedIngress violated for attempting CreateService with annotation "run.googleapis.com/ingress" set to the default value all.
```

### How to Inspect the Effective Org Policy
```bash
gcloud resource-manager org-policies describe constraints/run.allowedIngress \
  --project="${PROJECT_ID}" \
  --effective
```
**Output on `aegisflow-sandbox`:**
```yaml
constraint: constraints/run.allowedIngress
listPolicy:
  allowedValues:
  - internal-and-cloud-load-balancing
  - internal
```

**What this means:** Your organization enforces private Cloud Run networking (no direct public internet exposure!). Passing **`--ingress=internal-and-cloud-load-balancing`** satisfies the policy while allowing internal GCP services (like CXAS or another VPC service) and a **Cloud Load Balancer + IAP / Apigee X** to reach your services securely.

---

## 8. Step 7 — Deploy the Private Cloud Run Microservices (From 1 Image)

### Shared Flags Explained
* `--service-account="${RUNTIME_SA}"` — Runs as our least-privilege Service Account.
* `--ingress=internal-and-cloud-load-balancing` — Complies with Org Policy (zero direct public internet exposure).
* `--no-allow-unauthenticated` — Requires valid Google Cloud IAM OIDC identity tokens (`roles/run.invoker`) on every HTTP call.
* `--memory=1Gi` — Comfortable RAM headroom for ADK + FastMCP + local NumPy embeddings.
* `--min-instances=0` — **Scales to zero when idle (`$0` idle compute cost!)**.
* `--max-instances=1` (on stateful SQLite demo services) — Keeps SQLite HITL approval checkpoints on a single container instance during demos (real production uses Cloud SQL PostgreSQL HA).

### 7A. Deploy `aegisflow-orchestrator` (Web UI + FastAPI + Live Model Armor)
Uses the Dockerfile's default `CMD` (`python -m services.agent_orchestrator.app`):
```bash
gcloud run deploy aegisflow-orchestrator \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${RUNTIME_SA}" \
  --ingress=internal-and-cloud-load-balancing \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=1 \
  --no-allow-unauthenticated \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GCP_LLM_LOCATION=global,GENAI_LOCATION=global,VECTOR_BACKEND=local,GUARDRAIL_BACKEND=model_armor,MODEL_ARMOR_TEMPLATE=${MA_TEMPLATE}" \
  --quiet
```
**Live URL deployed:** `https://aegisflow-orchestrator-230452431247.us-central1.run.app`

### 7B. Deploy `aegisflow-rag-mcp` (Streamable HTTP `/mcp` for CXAS Remote MCP Toolset)
Overrides `CMD` via `--command` / `--args`:
```bash
gcloud run deploy aegisflow-rag-mcp \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${RUNTIME_SA}" \
  --ingress=internal-and-cloud-load-balancing \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=2 \
  --no-allow-unauthenticated \
  --command=python \
  --args=-m,services.rag_mcp.server \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GCP_LLM_LOCATION=global,GENAI_LOCATION=global,VECTOR_BACKEND=local" \
  --quiet
```
**Live URL deployed:** `https://aegisflow-rag-mcp-230452431247.us-central1.run.app` *(MCP endpoint: `.../mcp`)*

### 7C. Deploy `aegisflow-a2a` (Synchronous A2A v1.0 `blocking=True` for CXAS `RemoteAgentTool`)
Overrides `CMD` to run `services.agent_orchestrator.a2a_server`, then pins `A2A_PUBLIC_HOST` to the exact Cloud Run hostname so `/.well-known/agent-card.json` advertises the real HTTPS URL (with `A2A_PUBLIC_PORT=443` instead of internal container port `8080`):
```bash
# 1. Initial deploy
gcloud run deploy aegisflow-a2a \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${RUNTIME_SA}" \
  --ingress=internal-and-cloud-load-balancing \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=1 \
  --no-allow-unauthenticated \
  --command=python \
  --args=-m,services.agent_orchestrator.a2a_server \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},GCP_LLM_LOCATION=global,GENAI_LOCATION=global,VECTOR_BACKEND=local,A2A_PUBLIC_PROTOCOL=https,A2A_PUBLIC_PORT=443" \
  --quiet

# 2. Pin the exact Cloud Run hostname onto the A2A AgentCard
gcloud run services update aegisflow-a2a \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --update-env-vars="A2A_PUBLIC_HOST=aegisflow-a2a-230452431247.us-central1.run.app" \
  --quiet
```
**Live URL deployed:** `https://aegisflow-a2a-230452431247.us-central1.run.app` *(AgentCard: `.../.well-known/agent-card.json`)*

### 7D. *(Optional)* Deploy `aegisflow-core-ops-mcp` (Decoupled Banking Ledger MCP)
```bash
gcloud run deploy aegisflow-core-ops-mcp \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${RUNTIME_SA}" \
  --ingress=internal-and-cloud-load-balancing \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=1 \
  --no-allow-unauthenticated \
  --command=python \
  --args=-m,services.core_ops_mcp.server \
  --quiet
```

---

## 9. Step 8 — Verify Security, Inspect Logs & Connect Web / CXAS

### 8A. Verify All Services & Zero-Trust Edge Rejection
```bash
# List all deployed Cloud Run services & URLs
gcloud run services list \
  --project="${PROJECT_ID}" \
  --region="${REGION}"

# Prove external unauthenticated traffic is dropped at Google's edge (returns HTTP 404!)
curl -s -o /dev/null -w "Unauthenticated HTTP status: %{http_code}\n" \
  https://aegisflow-orchestrator-230452431247.us-central1.run.app/healthz

# Inspect live container startup & request logs
gcloud run services logs read aegisflow-orchestrator \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --limit=30
```

### 8B. How to Connect **CX Agent Studio (CXAS)**
1. **Grant CXAS IAM invoke permission** (replace `<CXAS_SA>` with your CXAS project's service agent, e.g. `service-<PROJECT_NUMBER>@gcp-sa-ces.iam.gserviceaccount.com`):
   ```bash
   gcloud run services add-iam-policy-binding aegisflow-rag-mcp \
     --project="${PROJECT_ID}" \
     --region="${REGION}" \
     --member="serviceAccount:<CXAS_SA>" \
     --role="roles/run.invoker"

   gcloud run services add-iam-policy-binding aegisflow-a2a \
     --project="${PROJECT_ID}" \
     --region="${REGION}" \
     --member="serviceAccount:<CXAS_SA>" \
     --role="roles/run.invoker"
   ```
2. **In CX Agent Studio Console:**
   * **MCP Toolset (Direct RAG):** Add a Remote MCP Toolset with URL `https://aegisflow-rag-mcp-230452431247.us-central1.run.app/mcp` and IAM/OIDC authentication → auto-discovers `search_policies` and `get_document_clause`.
   * **A2A `RemoteAgentTool` (Full Governed Multi-Agent Backend):** Point to `https://aegisflow-a2a-230452431247.us-central1.run.app` → auto-discovers `/.well-known/agent-card.json` and calls synchronously (`blocking=True`).

### 8C. How to Expose the Web UI Externally Under `internal-and-cloud-load-balancing`
Because org policy prohibits `--ingress=all`, external browser access goes through the sanctioned enterprise path:
1. Create a **Serverless NEG** pointing to `aegisflow-orchestrator`.
2. Attach it to a **Google Cloud Global External Application Load Balancer** with managed HTTPS certificate + **Identity-Aware Proxy (IAP)** (so only authenticated Google/org users can open the UI).
3. To embed `/chat` from another web domain, set `CORS_ALLOW_ORIGINS=https://your-site.com` on `aegisflow-orchestrator`.

---

## 10. Step 9 — FinOps & Teardown Reference

Because all 3 services run with **`--min-instances=0`**, idle compute billing is **`$0`** automatically (you only pay tiny fractions of a cent when requests arrive, plus pennies/month for the stored Artifact Registry image).

If you ever want to completely remove the Cloud Run services:
```bash
gcloud run services delete aegisflow-orchestrator --project="${PROJECT_ID}" --region="${REGION}" --quiet
gcloud run services delete aegisflow-rag-mcp --project="${PROJECT_ID}" --region="${REGION}" --quiet
gcloud run services delete aegisflow-a2a --project="${PROJECT_ID}" --region="${REGION}" --quiet
```
