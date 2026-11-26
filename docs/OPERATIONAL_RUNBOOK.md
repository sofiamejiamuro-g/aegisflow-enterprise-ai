# AegisFlow — Operational & Environment Troubleshooting Runbook

> **Purpose:** Field-tested diagnostic framework and resolution playbooks for real GCP, OAuth/ADC, Cloudtop Context-Aware Access (CAA), and Vertex AI model-lifecycle issues encountered while building and deploying AegisFlow.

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

### Playbook 1: `ERR_CONNECTION_REFUSED` on `localhost` During Remote OAuth Login
* **Layer:** Layer 2 (Network / Remote Workstation).
* **Root Cause:** Running `gcloud auth login` on a remote VM (Cloudtop / SSH) binds a temporary callback server to `localhost:8085` **on the VM**, whereas opening the OAuth URL in a local laptop browser redirects to `localhost:8085` **on the laptop**.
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

## 4. Quick Diagnostic Commands

```bash
# Runtime & environment verification
which python && pip list

# GCP auth, project & quota-project verification
gcloud config list
gcloud auth list
gcloud auth application-default print-access-token > /dev/null && echo "ADC OK"

# API enablement audit
gcloud services list --enabled --filter="name:(aiplatform OR discoveryengine OR modelarmor OR run OR storage)"
```
