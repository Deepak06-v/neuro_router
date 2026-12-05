# NeuroRoute — Self-Optimizing AI Inference Architecture (SNH-AI-02)

**Track:** SpectoV National Hackathon — AI Track (Solo Entry)  
**Use Case:** College Student Helpdesk *(backed by synthetic sample campus policy documents)*

NeuroRoute is a dynamic inference router that inspects every incoming student query and builds a custom execution graph (DAG) at runtime—deciding which model runs, whether local policy retrieval or safe arithmetic computation is required, whether an independent verifier checks the draft, and when to escalate or refer unsupported questions to campus staff within strict step, cost, and time budgets.

> **Sample Data Notice:** All documents under `data/sample_policies/` and queries in `data/eval_queries.json` are synthetic **SAMPLE DATA** created solely for this hackathon demonstration.

---

## Architecture Diagram

```mermaid
flowchart TD
    U[Student Query] --> AD[SQLite Adaptation Engine<br/>Checks similar past failures & feedback]
    U --> EST[Complexity Estimator<br/>GPT-OSS 20B JSON + Rule Fallback]
    AD --> PL[Dynamic DAG Planner<br/>Compositional Tool/Model Graph]
    EST --> PL

    PL -->|needs_retrieval| RET[BM25 + TF-IDF Retriever<br/>6 Sample Policy Docs]
    PL -->|needs_calculator| CALC[Safe AST Calculator<br/>No eval / exec]
    RET --> GEN
    CALC --> GEN
    PL --> GEN{Primary Model}

    GEN -->|low/med complexity| SM[Small Model<br/>openai/gpt-oss-20b]
    GEN -->|high risk/complexity or adapted| LG[Large Model<br/>openai/gpt-oss-120b]

    SM --> VER[Independent Verifier<br/>Grounding & Contradiction Check]
    LG --> VER
    RET --> VER

    VER --> CONF[Multi-Signal Confidence Check<br/>Verifier Support + Retrieval Score + Agreement]
    CONF -->|conf >= threshold| OUT[Final Answer + SQLite Telemetry Log]
    CONF -->|conf < threshold within budget| ESC[Escalation Manager<br/>Retry on 120B + Re-verify]
    ESC -->|resolved| OUT
    ESC -->|still unsupported or budget cap| STAFF[Honest Staff Referral<br/>Campus Office Contact]
    STAFF --> OUT
```

---

## Core Capabilities

1. **Complexity Estimator + Rule-Based Fallback (`src/estimator.py`):** Uses `openai/gpt-oss-20b` in JSON mode to return `{complexity, risk, needs_retrieval, needs_calculator, reason}` and automatically falls back to deterministic keyword/pattern heuristics if the API fails or emits invalid JSON.
2. **Dynamic DAG Planner (`src/planner.py`):** Builds a query-specific DAG (including parallel `retrieve` + `calculate` fan-in, conditional verification, and conditional escalation edges) rather than a fixed 3-route switch.
3. **Local Hybrid Retriever (`src/retriever.py`):** Combines BM25 Okapi, `scikit-learn` TF-IDF cosine similarity, and query-token coverage weighting over 6 clearly labeled sample policy files.
4. **Safe AST Calculator (`src/calculator.py`):** Evaluates arithmetic strictly via Python's `ast` module (never `eval()` or `exec()`), blocking imports, function calls, attribute access, division by zero, and oversized exponents.
5. **Multi-Signal Confidence & Verifier (`src/verifier.py`):** Computes confidence from `verifier_support`, calibrated `retrieval_signal`, and deterministic numeric/lexical `answer_agreement`—never relying on model self-rating alone—with hard caps when information is missing or contradicted.
6. **Budgeted Escalation & Staff Referral (`src/executor.py`, `src/escalation.py`):** Enforces `max_steps`, `max_cost_usd`, and `max_time_seconds` before each step; escalates low-confidence small-model drafts to `openai/gpt-oss-120b`; and honestly refers unsupported queries to the right sample campus office instead of hallucinating.
7. **SQLite Logging & Adaptation (`src/storage.py`, `src/adaptation.py`):** Logs every query's path, tokens, latency, cost, and user feedback (`👍` / `👎`) in `neuroroute.db`, routing future similar queries straight to the large model with a stricter confidence threshold.
8. **Streamlit UI (`app.py`, `src/ui_helpers.py`):** Interactive student chat, color-coded SVG decision graph, estimator/confidence explanations, SQLite history dashboard with Altair charts, evaluation benchmark view, and sample policy browser.

---

## Repository Structure (Judge Reference)

| Path | Purpose |
| :--- | :--- |
| [config.py](config.py) | Central model IDs (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`), per-1M-token prices, budget guardrails, and file paths. |
| [src/llm_client.py](src/llm_client.py) | Groq SDK wrapper with latency timing, USD cost calculation, account model check, and exponential-backoff retries. |
| [src/schemas.py](src/schemas.py) | Typed dataclasses (`QueryEstimate`, `GraphNode`, `ExecutionGraph`, `StepTrace`, `ExecutionResult`) + Mermaid export. |
| [src/estimator.py](src/estimator.py) | Small-LLM JSON complexity/risk classifier with deterministic rule-based fallback. |
| [src/planner.py](src/planner.py) | Compositional DAG generator based on query signals and adaptation hints. |
| [src/executor.py](src/executor.py) | Topological DAG runner enforcing step, cost, and wall-clock budgets. |
| [src/retriever.py](src/retriever.py) | Local BM25 + TF-IDF policy search across `data/sample_policies/*.md`. |
| [src/calculator.py](src/calculator.py) | AST-only safe calculator + word-problem formula extraction. |
| [src/verifier.py](src/verifier.py) | Grounding verifier and 3-signal confidence scorer. |
| [src/escalation.py](src/escalation.py) | Low-confidence large-model escalation and non-hallucinating staff referral. |
| [src/adaptation.py](src/adaptation.py) | TF-IDF + Jaccard similarity matcher over SQLite failure and negative-feedback logs. |
| [src/storage.py](src/storage.py) | SQLite logger (`neuroroute.db`) for query traces, telemetry, and feedback. |
| [src/pipeline.py](src/pipeline.py) | Unified `NeuroRoutePipeline` orchestrator. |
| [src/evaluator.py](src/evaluator.py) | 40-query benchmark comparing NeuroRoute against an Always-Large RAG baseline + chart generator. |
| [src/ui_helpers.py](src/ui_helpers.py) | Inline SVG execution DAG renderer and policy file loader. |
| [app.py](app.py) | 4-tab Streamlit application (Chat + Graph, History, Evaluation & Adaptation, Sample Policies). |
| [data/sample_policies/](data/sample_policies/) | 6 synthetic sample campus policy markdown documents. |
| [data/eval_queries.json](data/eval_queries.json) | 40 labelled evaluation queries across 5 categories. |
| [tests/](tests/) | Unit and UI smoke tests (`37` tests covering client, routing, calculator safety, escalation, storage, UI, and adaptation). |

---

## Evaluation Results (40 Labelled Queries, Real Groq Runs)

Results saved in [data/eval_results.json](data/eval_results.json) and plotted in [outputs/eval_comparison.png](outputs/eval_comparison.png), comparing `NeuroRoutePipeline` against `AlwaysLargeBaseline` (`openai/gpt-oss-120b` + top-3 local retrieval on every query):

| Metric | NeuroRoute | Always-Large Baseline | Comparison |
| :--- | :---: | :---: | :--- |
| **Overall Accuracy** | **40 / 40 (100.0%)** | **40 / 40 (100.0%)** | Equal accuracy with zero errors (`error_count = 0`) |
| **Simple-Query Cost (6 queries)** | **\$0.001011** | **\$0.002755** | **63.3% cheaper** on simple queries (`1,115 ms` vs `1,324 ms`) |
| **Total Cost (all 40 queries)** | **\$0.019280** | **\$0.013304** | **-44.92%** (NeuroRoute costs more overall due to multi-step verification) |
| **Avg Latency (all 40 queries)** | **6,684.92 ms** | **937.17 ms** | **-613.31%** (sequential Estimator + Generator + Verifier + Escalation calls) |
| **Escalation / Staff Referral** | **20.0% / 15.0%** | *N/A* | Explicitly caught & referred 6/6 out-of-scope queries via confidence gating |

### Honest Analysis of the Cost/Latency Trade-off
On Groq, `openai/gpt-oss-120b` (`$0.33 / $0.71` per 1M tokens) is roughly 2× the price of `openai/gpt-oss-20b` (`$0.17 / $0.36` per 1M tokens). Because NeuroRoute executes sequential LLM calls (Estimator + Small Generator + Verifier + occasional Calculator/Escalation) on policy and math queries, it uses more total tokens (`83,281` vs `29,960`) and higher latency on those queries in exchange for **verified grounding, deterministic AST math, and formal staff referral**. Switching the UI toggle to rule-based estimation (`use_llm_estimator=False`) eliminates estimator latency/cost completely, and in deployments with a larger small-vs-large price gap (e.g., 10×), multi-stage routing yields net overall cost savings too.

---

## Setup & Deployment Steps

### 1. Local Setup
```powershell
# Clone or open the project directory
cd c:\Users\ADMIN\OneDrive\Desktop\SNH_AI

# Install dependencies
pip install -r requirements.txt

# Configure your Groq API key (NEVER commit .env)
copy .env.example .env
# Edit .env and set GROQ_API_KEY=your_real_key
```

### 2. Verify Models, Tests, and Benchmark
```powershell
# Check that openai/gpt-oss-20b and openai/gpt-oss-120b work on your Groq account
python scripts/verify_phase1.py

# Run all 37 unit & Streamlit UI tests
python -m pytest -v

# Run the 40-query evaluation benchmark (paced for Groq rate limits)
python scripts/run_evaluation.py
```

### 3. Launch the Streamlit App
```powershell
python -m streamlit run app.py
```

### 4. Cloud Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (verify `.gitignore` excludes `.env`, `*.db`, and `__pycache__/`).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `app.py`.
3. Under **App Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_real_groq_api_key"
   ```
4. Deploy. `config.py` reads `os.getenv("GROQ_API_KEY")`, which Streamlit Community Cloud populates automatically from Secrets.

---

## Future Work (Explicitly Out of Scope for Hackathon Build)

- **Vision & Audio Routing Nodes:** Adding OCR/multimodal receipt & transcript understanding (`vision`) and voice helpdesk transcription (`audio`) as gated DAG nodes was intentionally left out of scope for this text-only core build.
- **Zero-Cost Rule/Tiny Classifier:** Distilling the Complexity Estimator into a local tiny classifier to eliminate estimator LLM latency/cost completely.
- **Persistent Vector Store & Staff Ticketing Webhook:** Replacing sample markdown files with live campus CMS/SIS connectors and forwarding staff referrals directly to a helpdesk ticket queue.

---

## Disclosure of APIs, Models, Data, and AI Tools

- **Inference API:** Groq Cloud API (`groq` Python SDK).
- **Language Models:** `openai/gpt-oss-20b` (small routing/estimation/drafting/verification model) and `openai/gpt-oss-120b` (large reasoning/escalation & baseline model).
- **Local Retrieval & ML Libraries:** `scikit-learn` (TF-IDF), custom pure-Python BM25 Okapi, `matplotlib`, `altair`, `pandas`, `streamlit`, `sqlite3`.
- **Policy Data:** All 6 campus policy documents (`data/sample_policies/*.md`) and 40 benchmark queries (`data/eval_queries.json`) are synthetic sample data created for demonstration.
- **AI Engineering Assistance:** Built iteratively with assistance from a Gemini AI coding assistant, with all architecture design, code execution, 37 automated tests, and 40 live API benchmark runs verified in this repository.
