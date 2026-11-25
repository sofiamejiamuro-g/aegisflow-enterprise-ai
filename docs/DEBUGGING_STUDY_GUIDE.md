# FDE Debugging Study Guide & Lessons Learned

A living troubleshooting handbook capturing real errors encountered while building **AegisFlow** on Google Cloud, how to diagnose each one manually, and the mental models senior Forward Deployed Engineers use under pressure.

---

## 1. The Golden Rule of Debugging: Isolate the Layer First

When Python prints a 40-line traceback, **always read the VERY LAST line first**, then figure out **which layer failed** so you don’t waste time debugging the wrong thing:

```mermaid
flowchart TD
    E["Error Occurs"] --> L1{"Layer 1: Local Python? (ModuleNotFoundError, KeyError, SyntaxError)"}
    L1 -->|"Yes"| F1["Code never left your machine -> check .venv, pip list, .env"]
    L1 -->|"No"| L2{"Layer 2: Network? (ERR_CONNECTION_REFUSED, Timeout)"}
    L2 -->|"Yes"| F2["Check localhost vs remote VM, ports, firewall, proxy"]
    L2 -->|"No"| L3{"Layer 3: Auth / IAM? (RefreshError, 401, 403)"}
    L3 -->|"Yes"| F3["Check gcloud auth vs ADC token, CAA/mTLS, IAM roles"]
    L3 -->|"No"| L4{"Layer 4: API / Resource? (400, 404)"}
    L4 -->|"Yes"| F4["Auth WORKED -> inspect project, location, model ID, API enabled"]
    L4 -->|"No"| L5["Layer 5: Quota / Backend (429, 500, 503) -> backoff + jitter retry"]
```

---

## 2. HTTP Status Code Cheat Sheet (Memorize for FDE Interviews!)

| Status Code | Meaning | First Question to Ask |
| :---: | :--- | :--- |
| **`400` Bad Request** | Your request payload/parameters are invalid | Did I pass an unsupported `task_type`, schema, or parameter for this model? |
| **`401` Unauthorized** | Missing, expired, or invalid credentials | Did my ADC / OAuth token expire or fail to refresh? |
| **`403` Forbidden** | Identity is known, but permission/policy denied | Is the API enabled? Do I have the IAM role? Is Context-Aware Access blocking me? |
| **`404` Not Found** | **Auth succeeded**, but that exact URL/resource doesn’t exist | Check the 3 URL variables: `project_id`, `location` (`global` vs. `us-central1`), and `model_id` (is it retired?). |
| **`429` Too Many Requests** | Rate limit or quota exhausted | Did I hit RPM/TPM quota? Add exponential backoff with jitter + check quota limits. |
| **`500` / `503`** | Transient Google/backend server error | Retry safely with exponential backoff + jitter (and idempotency keys on writes!). |

---

## 3. Day 1 Real Errors — Root Cause, Manual Diagnosis & Fix

### Case 1: `ERR_CONNECTION_REFUSED` on `localhost` During `gcloud auth login`
* **Symptom:** Clicking the OAuth login link from Cloudtop showed `This site can’t be reached — localhost refused to connect`.
* **Layer:** Layer 2 (Network / Remote VM vs. Laptop).
* **Why it happened:** `gcloud` ran on **Cloudtop** and opened a temporary callback server on `localhost:8085` *inside Cloudtop*. Clicking the link in your **laptop’s** browser redirected to `localhost:8085` *on your laptop*, where nothing was listening.
* **How to diagnose manually:** Whenever you see `localhost` fail while working over SSH / Cloudtop / remote containers, ask: *"Which machine is `localhost` referring to?"*
* **Fix:**
  * Use `--no-launch-browser` (redirects to a Google page with a copy-pasteable auth code instead of `localhost`), **or**
  * Run the login command inside **Chrome Remote Desktop** so the browser and `gcloud` live on the same machine.

---

### Case 2: `WARNING: Your active project does not match the quota project in your local ADC file`
* **Symptom:** Warning right after running `gcloud config set project aegisflow-sandbox`.
* **Layer:** Layer 3/4 (GCP Configuration & Billing).
* **Why it happened:** Google Cloud keeps **two separate project pointers** on your machine:
  1. **CLI project** (`core/project`) — used by `gcloud ...` terminal commands.
  2. **ADC quota project** (stored inside `~/.config/gcloud/application_default_credentials.json`) — used by **Python SDKs** (`google-genai`, Vertex AI) to decide which project handles billing and quota.
* **How to diagnose manually:**
  ```bash
  gcloud config list                                                # Check CLI project
  grep quota_project_id ~/.config/gcloud/application_default_credentials.json  # Check Python ADC project
  ```
* **Fix:** Always sync both when switching projects:
  ```bash
  gcloud config set project YOUR_PROJECT_ID
  gcloud auth application-default set-quota-project YOUR_PROJECT_ID
  ```

---

### Case 3: `ModuleNotFoundError: No module named 'dotenv'`
* **Symptom:** Python crashed on line 2 (`from dotenv import load_dotenv`).
* **Layer:** Layer 1 (Local Python / Virtual Environment).
* **Why it happened:** The `.venv` virtual environment existed, but only `pip` was installed inside it — `python-dotenv` hadn't been installed yet. (This also happens if you forget to activate `.venv` and accidentally run system `/usr/bin/python3`.)
* **How to diagnose manually:**
  ```bash
  which python   # Must print .../.venv/bin/python
  pip list       # Lists every package installed in the active environment
  ```
* **Fix:** Activate `.venv` (`source .venv/bin/activate`) and install the missing package (`pip install python-dotenv`).

---

### Case 4: `google.auth.exceptions.RefreshError: ('access_denied: Account restricted', ...)`
* **Symptom:** `gcloud` commands worked fine, but Python crashed inside `google/oauth2/reauth.py` → `credentials.refresh` with `access_denied: Account restricted`.
* **Layer:** Layer 3 (Auth / Enterprise Context-Aware Access).
* **Clues in the traceback:** Look 5 lines above the bottom — `Bearer {self._access_token()}` → `refresh_auth` → `reauth.refresh_grant`. That proved the request **never reached Vertex AI**; it failed while Python tried to refresh an OAuth token.
* **Why it happened:** Using `gcloud auth login --update-adc` writes a CLI-bound refresh token into `application_default_credentials.json`. On corporate Cloudtop, Context-Aware Access allows `gcloud` to refresh that token (because `gcloud` uses your device mTLS certificate), but blocks Python’s standard `google-auth` library.
* **How to diagnose manually:**
  1. Test CLI auth vs. Python ADC auth separately:
     ```bash
     gcloud auth print-access-token                      # Tests gcloud CLI token
     gcloud auth application-default print-access-token  # Tests Python ADC token
     ```
  2. Search the exact quoted error in internal docs (Moma / YAQS) or public docs: `"access_denied: Account restricted" "application-default" cloudtop`.
* **Fix:** Delete the cached file and create a clean standalone ADC token *without* `--update-adc`:
  ```bash
  rm -f ~/.config/gcloud/application_default_credentials.json
  gcloud auth application-default login --no-launch-browser
  gcloud auth application-default set-quota-project aegisflow-sandbox
  ```

---

### Case 5: `ClientError: 404 NOT_FOUND` on `gemini-2.5-flash` in `us-central1`
* **Symptom:** `Publisher model projects/aegisflow-sandbox/locations/us-central1/publishers/google/models/gemini-2.5-flash was not found...`
* **Layer:** Layer 4 (API / Model Lifecycle & Endpoint Region).
* **Clues in the error:**
  * `404` immediately proved **authentication succeeded** and Vertex AI received the call.
  * The failing path contains only **3 variables**: `project` (`aegisflow-sandbox`), `location` (`us-central1`), and `model` (`gemini-2.5-flash`).
* **Why it happened:**
  1. `gemini-2.5-flash` was **retired on October 20, 2026**.
  2. Its GA replacement (**`gemini-3.8-flash`**) is served on the **`global`** (or multi-region `us`/`eu`) endpoint — not single-region `us-central1` — while **`gemini-embedding-001`** and **Vertex AI Vector Search** run in `us-central1`.
* **How to diagnose manually:**
  1. Check active models and retirement dates on the official **Model Versions & Lifecycle** docs (`docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions`) or internal go/vertex-gemini-models-availability.
  2. Check enabled APIs on your project:
     ```bash
     gcloud services list --enabled --filter="name:(aiplatform OR discoveryengine OR modelarmor)"
     ```
  3. Inspect **Model Garden** in Google Cloud Console for your project to confirm active model IDs and supported locations.
* **Fix + Best Practice:**
  * Store model IDs and locations in `.env` (never hardcode them so model migrations are a 1-line config change).
  * Use explicit dual `genai.Client` instances: `llm_client` (`location="global"`) + `embed_client` (`location="us-central1"`).

---

## 4. Quick Diagnostic Command Reference

Keep these handy whenever something fails in Python or GCP:

```bash
# Python & virtual environment checks
which python                                         # Confirm active interpreter (.venv)
pip list                                             # Confirm installed packages

# GCP config & auth checks
gcloud config list                                   # Active account, project, region
gcloud config configurations list                    # All named gcloud profiles
gcloud auth list                                     # Signed-in CLI accounts
gcloud auth application-default print-access-token   # Test Python ADC token directly

# GCP project & API checks
gcloud projects list                                 # Available GCP projects
gcloud services list --enabled                       # Enabled APIs on active project
```

---

## 5. Template for Future Days (Append as You Build!)

```markdown
### Case N: <Short Error Message>
* **Symptom:** <Exact bottom line of traceback>
* **Layer:** <Local Python | Network | Auth/IAM | API/Resource | Quota/Backend>
* **Why it happened:** <Root cause in 1–2 sentences>
* **How to diagnose manually:** <Exact command or doc check>
* **Fix + Preventive Habit:** <What fixed it and how to prevent it next time>
```
