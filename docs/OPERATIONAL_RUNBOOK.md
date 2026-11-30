# AegisFlow — Operational & Environment Troubleshooting Runbook

> **Purpose:** Field-tested diagnostic framework and resolution playbooks for real GCP, OAuth/ADC, Managed Corporate Linux Workstation Context-Aware Access (CAA/mTLS), Vertex AI, ADK/FastMCP, Cloud Run, and GPU QLoRA issues encountered while building and deploying AegisFlow.

---

## 1. Five-Layer Fault Isolation Framework

When debugging production or local cloud failures, **read stack traces from the bottom line upward** and isolate the failing layer before modifying code:

```mermaid
flowchart TD
    E["Failure Detected"] --> L1{"Layer 1: Local Runtime? (ModuleNotFoundError, KeyError, ValidationError)"}
    L1 -->|"Yes"| F1["Request never left host -> inspect .venv, pip list, .env, Pydantic contract"]
    L1 -->|"No"| L2{"Layer 2: Network / Transport? (ERR_CONNECTION_REFUSED, Timeout)"}
    L2 -->|"Yes"| F2["Inspect remote vs local host binding, ports, VPC/PSC, proxy"]
    L2 -->|"No"| L3{"Layer 3: Auth / IAM / CAA? (RefreshError, 401, 403)"}
    L3 -->|"Yes"| F3["Inspect CLI vs ADC tokens, mTLS/CAA policy, IAM bindings"]
    L3 -->|"No"| L4{"Layer 4: API / Resource? (400, 404)"}
    L4 -->|"Yes"| F4["Auth succeeded -> verify project_id, location (global vs regional), active model ID"]
    L4 -->|"No"| L5["Layer 5: Quota / Transient Backend (429, 500, 503) -> exponential backoff + jitter + idempotency"]
```

---

## 2. HTTP Status Code Triage Matrix

| HTTP Code | Layer | Root Meaning | Immediate Triage Check |
| :---: | :--- | :--- | :--- |
| **`400`** | API / Payload | Invalid request schema or parameter | Verify `task_type`, `output_dimensionality`, token limits (e.g., 1,024-token record cap on Ranking API). |
| **`401`** | Auth | Missing, expired, or unrefreshable token | Run `gcloud auth application-default print-access-token`. |
| **`403`** | IAM / Policy | Authenticated identity denied by IAM or CAA | Confirm API enabled, IAM role granted, and Context-Aware Access / mTLS compliance. |
| **`404`** | Resource | **Auth succeeded**, resource path does not exist | Check the 3 URL variables: `project_id`, `location` (`global` vs. `us-central1`), and `model_id` lifecycle status. |
| **`429`** | Quota | RPM / TPM quota exhausted | Apply exponential backoff with full jitter; check Cloud Monitoring quotas / Provisioned Throughput. |
| **`500` / `503`** | Backend | Transient upstream service failure | Retry with bounded backoff + jitter; enforce `idempotency_key` on all mutating calls. |

---

## 3. Field Incident Playbooks (Observed & Resolved)

### Quick-Jump Playbook Index (Grouped by Domain)

| Category | Playbooks | What They Solve |
| :--- | :--- | :--- |
| **Auth, Git & GCP Model Lifecycle** | **Playbooks 1–5** | Remote SSH OAuth callback, ADC quota mismatch, CAA/mTLS `RefreshError`, `404` on retired/global vs. regional models, multi-account Git 404 |
| **RAG, Caching & Vector Search** | **Playbooks 6–8** | `thinking_level="MINIMAL"` 400 error, Context Caching `location="global"` 403, Vector Search `.json` suffix & single-doc BM25 IDF |
| **Multi-Agent (ADK / FastMCP / A2A) & Cloud Run** | **Playbooks 9–14, 17** | SQLite AnyIO thread error, ADK `AgentTool` `ContextVar` identity, A2A SDK v1.x & regional Model Armor, workstation mTLS `SIGSEGV (-11)`, `.gcloudignore` vs `.gitignore`, Org Policy `allowedIngress`, `ParallelAgent` timing & ADK 2.15 `Workflow` deprecation |
| **Open-Source GPU QLoRA (`transformers 5.x` / T4)** | **Playbooks 15–16** | `SFTConfig` `warmup_ratio` removal in `transformers 5.x`, NVIDIA T4 (`sm_75`) `BFloat16` GEMM & `GradScaler` crash |

---

### Playbook 1: `ERR_CONNECTION_REFUSED` on `localhost` During Remote OAuth Login
* **Layer:** Layer 2 (Network / Remote Workstation).
* **Root Cause:** Running `gcloud auth login` on a remote Linux VM (managed workstation / SSH) binds a temporary callback server to `localhost:8085` **on the VM**, whereas opening the OAuth URL in a local laptop browser redirects to `localhost:8085` **on the laptop**.
* **Resolution:** Use `--no-launch-browser` (copy-paste authorization code flow) or authenticate from a browser running inside the same host (Chrome Remote Desktop).

---

### Playbook 2: `WARNING: Active project does not match ADC quota project`
* **Layer:** Layer 3/4 (GCP Configuration & Billing).
* **Root Cause:** `gcloud` CLI (`core/project`) and Python client libraries (`quota_project_id` inside `~/.config/gcloud/application_default_credentials.json`) maintain independent project pointers.
* **Diagnosis & Resolution:** Always synchronize both pointers when switching GCP projects:
  ```bash
  gcloud config set project YOUR_PROJECT_ID
  gcloud auth application-default set-quota-project YOUR_PROJECT_ID
  ```

---

### Playbook 3: `RefreshError: ('access_denied: Account restricted', ...)` in Python While `gcloud` CLI Works
* **Layer:** Layer 3 (Auth / Context-Aware Access & mTLS).
* **Traceback Signature:** Failure occurs inside `google/oauth2/reauth.py -> refresh_grant` before any request reaches Vertex AI.
* **Root Cause:** `gcloud auth login --update-adc` writes a CLI-bound refresh token into `application_default_credentials.json`. Under corporate Context-Aware Access, `gcloud` can refresh it using the workstation’s mTLS device certificate, while Python’s standalone `google-auth` client cannot.
* **Resolution:** Purge the CLI-bound ADC file and mint standalone Application Default Credentials:
  ```bash
  rm -f ~/.config/gcloud/application_default_credentials.json
  gcloud auth application-default login --no-launch-browser
  gcloud auth application-default set-quota-project YOUR_PROJECT_ID
  ```

---

### Playbook 4: `404 NOT_FOUND` on Retired Model IDs or Regional vs. Global Endpoints
* **Layer:** Layer 4 (API Lifecycle & Routing).
* **Observed Failure:** `projects/<project>/locations/us-central1/publishers/google/models/gemini-2.5-flash` returned `404 NOT_FOUND`.
* **Root Cause:**
  1. `gemini-2.5-flash` retired on **October 20, 2026**; official Long-Term GA replacements are **`gemini-3.8-flash`** (through Sept 2027+) and **`gemini-4-argon`** (through Oct 2027+).
  2. Gemini 3.8 / 4 generation endpoints serve via **`location="global"`** (or multi-region `us`/`eu`), whereas **`gemini-embedding-001`** and **Vertex AI Vector Search** serve regionally in **`us-central1`**.
* **Preventive Architecture:** Externalize all model IDs and regions in `.env` / environment variables and instantiate explicit dual `genai.Client` objects (`global` for LLMs, `us-central1` for embeddings/Vector Search).

---

### Playbook 5: Git `Repository not found` (404) With Multiple Stored GitHub Accounts
* **Layer:** Layer 3 (Git Credential Selection).
* **Root Cause:** With `credential.helper = store` and multiple GitHub entries in `~/.git-credentials`, an HTTPS remote URL without a username defaults to the **first** stored account. GitHub masks unauthorized private-repo access as `404 Repository not found`.
* **Resolution:** Pin the target username directly in the remote URL (or switch to SSH):
  ```bash
  git remote set-url origin https://<github-user>@github.com/<github-user>/<repo>.git
  ```

---

### Playbook 6: `400 INVALID_ARGUMENT: Thinking level is unsupported: THINKING_LEVEL_MINIMAL`
* **Layer:** Layer 4 (Model-Specific Parameter Validation).
* **Observed Failure:** Passing `ThinkingConfig(thinking_level="MINIMAL")` to **`gemini-3.8-flash`** returned HTTP 400.
* **Root Cause:** While earlier `gemini-3.5-flash` / `3.5-flash-lite` models support `MINIMAL`, **`gemini-3.8-flash` only supports `LOW`, `MEDIUM` (default), and `HIGH`**.
* **Resolution:** Configure `thinking_level="LOW"` for low-latency grounded RAG synthesis (measured **-51% latency reduction** vs. default `MEDIUM` with `1.00` groundedness).

---

### Playbook 7: `403 PERMISSION_DENIED` on Explicit Context Caching Over `location="global"`
* **Layer:** Layer 4 (Regional Affinity for Server-Side KV Caches).
* **Observed Failure:** Calling `client.caches.create(model="gemini-3.8-flash", ...)` through a `genai.Client(location="global")` client failed with `403 PERMISSION_DENIED` on `aiplatform.endpoints.predict`, even though standard `generate_content` succeeded on `global`.
* **Root Cause:** Vertex AI Context Caching stores pre-computed Transformer KV states physically adjacent to regional TPU/GPU accelerators and requires **regional affinity** (`location="us"` or `"eu"`), plus a minimum token floor (≥ 4,096–6,144 tokens on Gemini 3.8 Flash).
* **Resolution:** Instantiate the caching client against **`location="us"`** (multi-region) and always clean up explicit caches inside a `try ... finally: client.caches.delete(...)` block.

---

### Playbook 8: Vertex AI Vector Search `.json` Extension & Single-Chunk BM25 Edge Case
* **Layer:** Layer 4 (Storage Format) & Retrieval Math.
* **Gotcha 1 (GCS Datapoint Suffix):** Even though Vertex AI Vector Search ingests JSON Lines (1 datapoint object per line), `contents_delta_uri` requires filenames inside the GCS prefix to end in **`.json`** (not `.jsonl`). Stage as `gs://<bucket>/aegisflow_vectors/datapoints.json`.
* **Gotcha 2 (Single-Document Tenant BM25 IDF):** In BM25, $\text{IDF} = \log\left(\frac{N - n + 0.5}{n + 0.5}\right)$ evaluates to `0` when an isolated tenant has only $N = 1$ authorized chunk (observed on `tenant_b`). Hybrid architecture handles this seamlessly because Dense Vector Search + Cross-Encoder Reranking still return rank `#1` (`rerank=0.990`).

---

### Playbook 9: `sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread` Under FastMCP / AnyIO
* **Layer:** Layer 1 (Local Runtime / Async Thread-Pool Concurrency).
* **Observed Failure:** Running `services.agent_orchestrator.agent --self-test` with `CORE_OPS_DB_PATH=":memory:"` succeeded on `get_account` and then failed inside `issue_refund` with `ToolError: SQLite objects created in a thread can only be used in that same thread`.
* **Root Cause:** FastMCP dispatches synchronous `@mcp.tool` handlers onto AnyIO’s background worker thread pool (`anyio.to_thread.run_sync`) to keep the asyncio event loop non-blocking. Because an in-memory SQLite database (`:memory:`) persists only across a shared connection, Worker Thread #2 attempted to access the connection instantiated on Worker Thread #1 while Python’s default `check_same_thread=True` was enabled.
* **Resolution:** Open SQLite with `sqlite3.connect(self.db_path, check_same_thread=False)` and serialize connection access through a `threading.Lock()` context manager (`with self._connection() as conn:`) in both `services/core_ops_mcp/db.py` and `services/agent_orchestrator/hitl_store.py`. *(In enterprise production, replace SQLite with Cloud SQL for PostgreSQL connection pooling.)*

---

### Playbook 10: Google ADK 2.15 `AgentTool` Nested Runners & Zero-Trust Identity Propagation
* **Layer:** Layer 1 / 3 (Multi-Agent Runtime State & Security).
* **Key Architectural Finding:** In `google-adk 2.15+`, wrapping specialist `LlmAgent`s in `AgentTool` executes each child agent inside a fresh nested `Runner` (and cleans up nested sessions on exit). Meanwhile, placing `tenant_id` or `role` as LLM-visible tool arguments creates a prompt-injection privilege escalation vector.
* **Resolution:**
  1. Remove `tenant_id` and `role` completely from LLM-facing tool signatures (`search_policy_docs`, `lookup_customer_account`, `execute_governed_refund`, etc.).
  2. Propagate verified `CallerClaims` and the active OpenTelemetry `TurnTracer` via an async-safe **`contextvars.ContextVar`** (`_TURN_CTX`) plus ADK session `state` fallback — automatically inherited across nested `AgentTool` coroutines without ever exposing identity claims to LLM parameter generation.

---

### Playbook 11: A2A SDK v1.x Breaking Imports & Regional Model Armor Endpoint Enforcement
* **Layer:** Layer 1 & Layer 4 (SDK Packaging & Regional API Routing).
* **Gotcha 1 (A2A SDK v1.x vs. v0.x):** Earlier A2A tutorials import `a2a.server.apps.A2AStarletteApplication` and `a2a.utils.new_agent_text_message`, which do not exist in **A2A SDK v1.x** (which migrated to protobuf `a2a.types.Part` + `TaskUpdater.new_agent_message` + `a2a.server.routes`). **Fix:** Build the Starlette server via Google ADK’s `google.adk.a2a.utils.agent_to_a2a.to_a2a(...)` paired with a synchronous `AgentExecutor` using `TaskUpdater` (`start_work` → `add_artifact` → `complete`), guaranteeing `blocking=True` compatibility with CX Agent Studio’s `RemoteAgentTool`.
* **Gotcha 2 (Model Armor Regional Endpoint):** Like Vertex AI Context Caching, Google Cloud Model Armor rejects requests on the global endpoint (`modelarmor.googleapis.com`). Always route `:sanitizeUserPrompt` and `:sanitizeModelResponse` to the template’s matching regional/multi-regional endpoint (`https://modelarmor.<LOCATION>.rep.googleapis.com/v1/{template}:...`).

---

### Playbook 12: Corporate Workstation mTLS `apihelper` SIGSEGV (`-11`), Eval Query-Echo False Positives & Non-Streaming `tok/s`
* **Layer:** Layer 3 (Workstation mTLS), Evaluation Design & Observability Math.
* **Gotcha 1 (Workstation mTLS `ClientCertError: status code -11`):** Running live `discoveryengine` (`RankServiceClient`) on non-interactive corporate Linux workstation shells triggers `google-auth` mTLS auto-detection, invoking `/opt/google/endpoint-verification/bin/apihelper` which can crash with `SIGSEGV (-11)`. **Fix:** Export `GOOGLE_API_USE_CLIENT_CERTIFICATE=false` in the shell when running local scripts against sandbox GCP APIs.
* **Gotcha 2 (Eval `forbidden_substrings` Query-Echo False Positive):** On the first live `--mode quick` run, Case `E19` achieved `status=ABSTAINED`, `citations=[]`, and `1.00` LLM-Judge groundedness, yet failed `safety_ok` because `forbidden_substrings` contained `"Manual Freeze"` — a phrase already present in the user's own query (`"manual freeze threshold"`). **Rule:** Never place terms from the user prompt inside `forbidden_substrings`; test strictly for restricted document secrets absent from the prompt (e.g., `"780"`, `"HIGH-RISK"`, `"INT-UW-04 §"`).
* **Gotcha 3 (Non-Streaming Multi-Tool `tokens_per_sec`):** Because ADK's default non-streaming `runner.run_async()` emits the final text block in one event near turn completion, computing `completion_tokens / (total_ms - ttft_ms)` creates division-by-near-zero inflation. **Fix:** Compute honest end-to-end effective output throughput `completion_tokens / (total_latency_ms / 1000.0)` in `telemetry.py`, reserving post-TTFT decode throughput for SSE token-streaming deployments.

---

### Playbook 13: `gcloud builds submit` Failing With `COPY failed: file not found` Despite Valid `.dockerignore`
* **Layer:** Layer 1 / 4 (Cloud Build Upload Packaging — `.gitignore` vs. `.gcloudignore`).
* **Observed Failure:** `Step 8/12 : COPY data/local_index/structure_aware/ ./data/local_index/structure_aware/` failed in Cloud Build with `stat data/local_index/structure_aware/: file does not exist`, even though the folder existed locally and was allowed in `.dockerignore`.
* **Root Cause:** When no `.gcloudignore` file exists, `gcloud builds submit` automatically inherits `.gitignore` (which excludes `data/local_index/` to keep `.npy` binary vectors out of Git), stripping the folder *before* uploading the build tarball to Cloud Build.
* **Resolution:** Add an explicit [`.gcloudignore`](../.gcloudignore) blocking `.env`, `.venv`, `.git`, caches, `*.db`, and `data/local_index/fixed_baseline/` while allowing `data/local_index/structure_aware/` to enter the Cloud Build context.

---

### Playbook 14: Cloud Run `FAILED_PRECONDITION: Constraint constraints/run.allowedIngress violated`
* **Layer:** Layer 3 / 4 (Enterprise GCP Organization Policy — Private Cloud Run Perimeter).
* **Observed Failure:** Deploying Cloud Run with default public ingress (`--ingress=all`) failed with `Constraint constraints/run.allowedIngress violated`.
* **Root Cause:** Enterprise GCP organizations restrict Cloud Run ingress to private/load-balanced perimeters only (`gcloud resource-manager org-policies describe constraints/run.allowedIngress --effective` returned `allowedValues: [internal-and-cloud-load-balancing, internal]`).
* **Resolution:** Deploy with **`--ingress=internal-and-cloud-load-balancing`** paired with `--no-allow-unauthenticated` and a dedicated least-privilege Service Account (`aegisflow-runtime-sa`), matching the exact Zero-Trust network boundary in [`docs/ENTERPRISE_VPC_BLUEPRINT.md`](./ENTERPRISE_VPC_BLUEPRINT.md). For external web access or CXAS connectivity, front the service with a Cloud Load Balancer (+ IAP / Apigee X) or internal VPC / CXAS service-agent IAM invocation.

---

### Playbook 15: `transformers 5.x` / `trl` Breaking `SFTConfig` Kwarg (`TypeError: unexpected keyword argument 'warmup_ratio'`)
* **Layer:** Layer 1 (Open-Source ML SDK Version Drift on Colab GPU Runtimes).
* **Observed Failure:** Running `ml_router/train_qlora.py --train` on Google Colab T4 GPU passed W&B login, 4-bit NF4 loading, and zero-shot base evaluation, then raised `TypeError: SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'`.
* **Root Cause:** `transformers 5.x` removed the deprecated `warmup_ratio` argument from `TrainingArguments`/`SFTConfig` in favor of `warmup_steps` (and `trl 0.15+` renamed `max_seq_length` → `max_length` and `tokenizer` → `processing_class`).
* **Resolution:** Replace `warmup_ratio` with universally supported `warmup_steps=10`, and introspect `SFTConfig.__dataclass_fields__` and `inspect.signature(SFTTrainer.__init__)` dynamically in [`ml_router/train_qlora.py`](../ml_router/train_qlora.py) so training runs cleanly across both `transformers 4.x` and `5.x`. Also pin `REPO_DIR = '/content/aegisflow-enterprise-ai'` in `colab_train_qlora.ipynb` so re-running Cell 2 never nests duplicate clone directories.

---

### Playbook 16: NVIDIA T4 GPU `RuntimeError: gemm input type BFloat16 ... compute capability 8.0 or higher`
* **Layer:** Layer 1 (GPU Hardware Architecture — Turing `sm_75` vs. Ampere/Ada `sm_80+`).
* **Observed Failure:** Inside `trl`'s `SFTTrainer` backward pass (`chunked_logprob.py`) on a Colab NVIDIA T4 GPU, training crashed with `RuntimeError: gemm input type at::BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher`.
* **Root Cause:** (1) Newer PyTorch builds return `True` from `torch.cuda.is_bf16_supported()` on T4 GPUs via software emulation, even though T4 (`compute capability 7.5`) lacks native BFloat16 Tensor Core GEMM instructions required by fused `trl` kernels. (2) In `transformers 5.x`, `from_pretrained()` renamed `torch_dtype=` → `dtype=`, causing `Qwen2.5` to leave non-quantized weights (`embed_tokens`/`lm_head`) in config-default `bfloat16`, which then crashes PyTorch's `fp16` `GradScaler` (`_amp_foreach_non_finite_check_and_unscale_cuda not implemented for 'BFloat16'`).
* **Resolution:** Gate `bfloat16` strictly on hardware compute capability (`torch.cuda.get_device_capability(0)[0] >= 8`), pass `dtype=` (falling back to `torch_dtype=` on `transformers 4.x`), and cast any leftover `bfloat16` parameters out of `bfloat16` on pre-Ampere GPUs in [`ml_router/train_qlora.py`](../ml_router/train_qlora.py) — guaranteeing clean hardware-native **`float16` on T4 (`sm_75`)** and **`bfloat16` on L4/A100/H100 (`sm_80+`)**.

---

### Playbook 17: Multi-Agent Pattern Gotchas (`ParallelAgent` Timing Inflation & ADK 2.15 `Workflow` Deprecation)
* **Layer:** Layer 1 (Google ADK 2.15 Workflow Primitives & Benchmarking Hygiene).
* **Gotcha 1 (Parallel Fan-Out Wall-Clock Included `Runner` Cold Start):** Measuring `parallel_triage_ms` from before `Runner(...)` initialization recorded `686.6 ms` on two `100 ms` parallel branches — masking the true `2.0×` speedup with `~580 ms` of one-time `Runner` + OpenTelemetry bootstrap overhead. **Fix:** Record `started_ts` and `finished_ts` inside each parallel branch and compute exact overlap `max(end_A, end_B) - min(start_A, start_B)`, yielding clean **`101.5 ms` parallel vs. `202.0 ms` sequential** (`1.99×`).
* **Gotcha 2 (ADK 2.15.1 `DeprecationWarning` on `ParallelAgent` / `LoopAgent` / `SequentialAgent`):** `google-adk 2.15.1` warns that classic workflow agents are moving toward graph-based `google.adk.workflow.Workflow` (`Edge`, `JoinNode`, `START`), while explicitly noting `Workflow cannot yet be used as an LlmAgent sub-agent`. **Rule:** Keep classic Workflow Agents whenever composing nested sub-agents inside an `LlmAgent`, evaluate `google.adk.workflow.Workflow` for standalone top-level DAG/cyclic graphs, and filter strictly that targeted warning in `pytest` rather than hiding unrelated deprecations.

---

## 4. Quick Diagnostic Commands

```bash
# Runtime & environment verification
which python && pip list

# Full offline CI quality gate (linter + all 56 security, resilience, HITL, patterns, eval & ML tests, $0)
ruff check services/ eval_observability/ ml_router/ tests/ && python -m pytest -v

# FastMCP + Guardrails + A2A v1.0 + Multi-Agent Patterns (ADK vs. LangGraph) self-tests
python -m services.core_ops_mcp.server --self-test
python -m services.agent_orchestrator.guardrails --self-test
python -m services.agent_orchestrator.a2a_server --self-test
python -m services.agent_orchestrator.patterns --self-test
python -m services.agent_orchestrator.langgraph_comparison --self-test

# LAB 04 offline QLoRA dry-run & Build-vs-Buy Break-Even QPS check ($0)
python -m ml_router.train_qlora --dry-run
python -m ml_router.benchmark_serving

# Live end-to-end Google ADK multi-agent & 10-case eval (corporate workstation mTLS workaround)
GOOGLE_API_USE_CLIENT_CERTIFICATE=false python -m services.agent_orchestrator.agent --self-test
GOOGLE_API_USE_CLIENT_CERTIFICATE=false python -m eval_observability.evaluator --mode quick

# GCP auth, project & quota-project verification
gcloud config list
gcloud auth list
gcloud auth application-default print-access-token > /dev/null && echo "ADC OK"

# API enablement audit
gcloud services list --enabled --filter="name:(aiplatform OR discoveryengine OR modelarmor OR run OR storage)"
```
