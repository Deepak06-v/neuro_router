# NeuroRoute — Self-Optimizing AI Inference Architecture (SNH-AI-02)

**Track:** SpectoV National Hackathon — AI Track (Solo Entry)  
**Use Case:** College Student Helpdesk *(backed by synthetic sample campus policy documents)*

NeuroRoute is a dynamic inference router that inspects every incoming student query and builds a custom execution graph (DAG) at runtime—deciding which model runs, whether local policy retrieval or safe arithmetic computation is required, whether deterministic checks suffice or an LLM verifier must inspect the draft, and when to escalate or refer unsupported questions to campus staff within strict step, cost, and time budgets.

> **Sample Data Notice:** All documents under `data/sample_policies/` and queries in `data/eval_queries.json` are synthetic **SAMPLE DATA** created solely for this hackathon demonstration.

---

## Architecture Diagram

```mermaid
flowchart TD
    U[Student Query] --> AD[SQLite Adaptation Engine<br/>Checks similar past failures & feedback]
    U --> EST[Hybrid Complexity Estimator<br/>Clear cases: Rules / Ambiguous: GPT-OSS 20B JSON]
    AD --> PL[Dynamic DAG Planner<br/>Compositional Tool/Model Graph]
    EST --> PL

    PL -->|needs_retrieval| RET[BM25 + TF-IDF Retriever<br/>6 Sample Policy Docs]
    RET -->|retrieve -> calculate| CALC[Safe AST Calculator<br/>No eval / exec]
    PL -->|math only| CALC
    RET --> GEN
    CALC --> GEN
    PL --> GEN{Primary Model}

    GEN -->|low/med complexity| SM[Small Model<br/>openai/gpt-oss-20b]
    GEN -->|high risk/complexity or adapted| LG[Large Model<br/>openai/gpt-oss-120b]

    SM --> VER[Tiered Verifier<br/>Low-risk passing deterministic checks skip LLM;<br/>otherwise LLM Grounding Check]
    LG --> VER
    RET --> VER

    VER --> CONF[Multi-Signal Confidence Check<br/>Verifier Support + Retrieval Score + Agreement]
    CONF -->|conf >= threshold| OUT[Final Answer + SQLite Telemetry Log]
    CONF -->|conf < threshold within budget| ESC[Escalation Manager<br/>Retry on 120B + Re-verify]
    ESC -->|resolved| OUT
    ESC -->|still unsupported or budget cap| STAFF[Student-Friendly Staff Referral<br/>Campus Office Contact]
    STAFF --> OUT
```

---

## Core Capabilities

1. **Hybrid Complexity Estimator (`src/estimator.py`):** Handles clear queries via zero-cost deterministic rules (`rule_clear`), invokes `openai/gpt-oss-20b` in JSON mode only for ambiguous queries, and falls back to rules automatically if the API fails or emits invalid JSON. Any query about a specific campus service, office, process, or eligibility—including high-risk topics—must use retrieval; only clearly general advice or greetings may skip it.
2. **Dynamic DAG Planner (`src/planner.py`):** Builds a query-specific DAG from complexity, risk, retrieval, calculation, and adaptation signals rather than picking from 3 fixed routes. Whenever both retrieval and calculation are required, it adds a `retrieve -> calculate` dependency so policy rules load before math runs.
3. **Local Hybrid Retriever (`src/retriever.py`):** Combines BM25 Okapi, `scikit-learn` TF-IDF cosine similarity, and query-token coverage weighting over 6 clearly labeled sample policy files.
4. **Safe AST Calculator (`src/calculator.py`):** Evaluates arithmetic strictly via Python's `ast` module (never `eval()` or `exec()`), blocking imports, function calls, attribute access, division by zero, and oversized exponents.
5. **Tiered Verifier & Multi-Signal Confidence (`src/verifier.py`):** Skips the LLM verifier call for low-risk answers only when deterministic grounding, uncertainty/hedging checks, and strict normalized number/time checks (`9:00 AM` vs `9 AM`, `$1.50` vs `$1.5`) all pass against the retrieved text, query, or calculator output; otherwise invokes the LLM verifier. Confidence combines active signals (`verifier_support`, `retrieval_signal`, `answer_agreement`)—never relying on model self-rating alone—and caps confidence at `0.45` whenever a campus-specific answer lacks supporting retrieved text (`no_supporting_retrieved_policy`).
   - **Quick-Check Limitation:** Because `_passes_low_risk_deterministic_checks()` checks set membership of extracted numbers/times rather than semantic pairing, **it can mix up values that both appear in the documents** (for example, swapping Saturday and Sunday hours when both appear in the retrieved excerpt). Medium/high-risk queries and any ungrounded values always fall back to the LLM verifier.
6. **Budgeted Escalation & Staff Referral (`src/executor.py`, `src/escalation.py`):** Enforces `max_steps`, `max_cost_usd`, and `max_time_seconds` before each step; escalates low-confidence small-model drafts to `openai/gpt-oss-120b`; matches campus offices by whole-word boundaries; and gives student-friendly staff referrals when unsupported.
7. **SQLite Logging & Adaptation (`src/storage.py`, `src/adaptation.py`):** Logs every query's path, tokens, model latency, retry wait time, cost, and user feedback (`👍` / `👎`) in `neuroroute.db`, routing future similar queries straight to the large model with a stricter confidence threshold.
8. **Streamlit UI (`app.py`, `src/ui_helpers.py`):** Interactive student chat, color-coded SVG decision graph, estimator/confidence explanations, SQLite history dashboard with Altair charts, evaluation benchmark view (automatically disabled on public deployments), and sample policy browser.

---

## Repository Structure (Judge Reference)

| Path | Purpose |
| :--- | :--- |
| [config.py](config.py) | Central model IDs (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`), per-1M-token prices, budget guardrails, public deployment detection, and file paths. |
| [src/llm_client.py](src/llm_client.py) | Groq SDK wrapper separating model execution latency from rate-limit retry wait time (`retry_wait_ms`), USD cost calculation, and exponential-backoff retries. |
| [src/schemas.py](src/schemas.py) | Typed dataclasses (`QueryEstimate`, `GraphNode`, `ExecutionGraph`, `StepTrace`, `ExecutionResult`) + Mermaid export. |
| [src/estimator.py](src/estimator.py) | Hybrid clear-rule / ambiguous-LLM complexity classifier with deterministic rule fallback. |
| [src/planner.py](src/planner.py) | Compositional DAG generator enforcing `retrieve -> calculate` ordering for policy math. |
| [src/executor.py](src/executor.py) | Topological DAG runner enforcing step, cost, and wall-clock budgets. |
| [src/retriever.py](src/retriever.py) | Local BM25 + TF-IDF policy search across `data/sample_policies/*.md`. |
| [src/calculator.py](src/calculator.py) | AST-only safe calculator + word-problem formula extraction. |
| [src/verifier.py](src/verifier.py) | Deterministic low-risk fast check + LLM grounding verifier and multi-signal confidence scorer. |
| [src/escalation.py](src/escalation.py) | Low-confidence large-model escalation, whole-word office routing, and student-friendly staff referral. |
| [src/adaptation.py](src/adaptation.py) | TF-IDF + Jaccard similarity matcher over SQLite failure and negative-feedback logs. |
| [src/storage.py](src/storage.py) | SQLite logger (`neuroroute.db`) for query traces, latency, retry wait time, cost, and feedback. |
| [src/pipeline.py](src/pipeline.py) | Unified `NeuroRoutePipeline` orchestrator. |
| [src/evaluator.py](src/evaluator.py) | 40-query benchmark comparing NeuroRoute against an Always-Large RAG baseline + chart generator. |
| [src/ui_helpers.py](src/ui_helpers.py) | Inline SVG execution DAG renderer and policy file loader. |
| [app.py](app.py) | 4-tab Streamlit application (Chat + Graph, History, Evaluation & Adaptation, Sample Policies). |
| [data/sample_policies/](data/sample_policies/) | 6 synthetic sample campus policy markdown documents. |
| [data/eval_queries.json](data/eval_queries.json) | 40 labelled evaluation queries across 5 categories. |
| [tests/](tests/) | 43 automated unit and Streamlit UI tests covering routing, calculator safety, numeric/time verifier checks, escalation, retry timing, public UI guardrails, and adaptation. |

---

## Evaluation Results (40 Labelled Queries, Real Groq Runs)

Results saved in [data/eval_results.json](data/eval_results.json) and plotted below in [outputs/eval_comparison.png](outputs/eval_comparison.png), comparing `NeuroRoutePipeline` against `AlwaysLargeBaseline` (`openai/gpt-oss-120b` + top-3 local retrieval on every query) on the final code (`inter_query_delay_s=2.5`, `rate_limit_cooldown_s=20.0`):

![NeuroRoute vs Always-Large Benchmark](outputs/eval_comparison.png)

| Metric | NeuroRoute | Always-Large Baseline | Comparison |
| :--- | :---: | :---: | :--- |
| **Overall Accuracy** | **31 / 40 (77.5%)** | **40 / 40 (100.0%)** | **-22.5%** (`error_count = 9` from Groq `200,000` TPD quota cap on `gpt-oss-20b`; **31/31 = 100.0%** on non-quota queries including `Q38`) |
| **Simple General (6 queries)** | **6 / 6 (100.0%)** | **6 / 6 (100.0%)** | **64.1% cheaper** (`$0.000953` vs `$0.002654`) & **25.6% faster** (`1,049.14 ms` vs `1,410.16 ms`) |
| **Policy Lookup (14 queries)** | **14 / 14 (100.0%)** | **14 / 14 (100.0%)** | **33.2% cheaper** (`$0.002696` vs `$0.004033`) & faster (`722.46 ms` vs `765.25 ms`) |
| **Policy Calculation (9 queries)** | **6 / 9 (66.7%)** | **9 / 9 (100.0%)** | 3 queries (`Q27`–`Q29`) hit `gpt-oss-20b` TPD limit (`$0.003825` vs `$0.003153`) |
| **High-Risk Appeal (5 queries)** | **4 / 5 (80.0%)** | **5 / 5 (100.0%)** | 1 query (`Q34`) hit `gpt-oss-20b` TPD limit (`$0.002761` vs `$0.001782`) |
| **Out of Scope (6 queries)** | **1 / 6 (16.7%)** | **6 / 6 (100.0%)** | `Q38` passed via `120B` referral; `Q35`–`Q37`, `Q39`, `Q40` hit `gpt-oss-20b` TPD limit (`$0.004035` vs `$0.001856`) |
| **Total Cost (all 40 queries)** | **\$0.014271** | **\$0.013477** | **-5.89%** (`49,075` vs `31,387` tokens across run) |
| **Avg Model Latency (excl. retries)** | **1,277.15 ms** | **944.93 ms** | **-35.16%** (median `1,063.69 ms` vs `873.95 ms`) |
| **Avg Retry Wait (rate-limit sleep)** | **5,841.51 ms** | **0.00 ms** | Tracked separately from model execution latency (`233,660 ms` total backoff on `20b`) |
| **Escalation / Staff Referral** | **22.5% / 22.5%** | *N/A* | Includes graceful staff referrals on `Q38` and quota-capped queries |

### Honest Analysis of Trade-offs, Quota Limits & Quick-Check Limitation
- **Where NeuroRoute wins:** On the 20 `simple_general` + `policy_lookup` queries (half the benchmark), NeuroRoute achieved **100.0% accuracy (20/20)** while cutting cost by **45.5%** (`$0.003649` vs `$0.006687`) and running faster (`820.5 ms` vs `958.7 ms` weighted avg). And with campus-service retrieval + missing-context confidence capping enabled, `Q38` (Student Union legal clinic) now retrieved policies, capped confidence at `0.48`, escalated, and referred cleanly to staff.
- **Why overall NeuroRoute accuracy dropped to 77.5% (`error_count = 9`):** After multiple full 40-query runs on the same day, the free/on-demand Groq account hit the **200,000 tokens-per-day (TPD) cap on `openai/gpt-oss-20b`** starting at `Q27`. All 9 errors (`Q27`–`Q29`, `Q34`–`Q37`, `Q39`–`Q40`) were HTTP `429 rate_limit_exceeded` on `20b`, while `gpt-oss-120b` still had remaining daily quota (`always_large error_count = 0`). NeuroRoute handled all 9 quota errors gracefully without crashing.
- **Quick-Check Limitation:** When `risk == "low"` and deterministic checks pass, NeuroRoute skips the LLM verifier. However, `_passes_low_risk_deterministic_checks()` only verifies that every number/time in the answer appears *somewhere* in the retrieved text, query, or calculator output—**it can mix up values that both appear in the documents** (e.g., swapping two different fees or two days' hours from the same section).
- **Where Always-Large wins:** Higher reliability under `20b` daily quota saturation in this run (`100.0%` vs `77.5%`), lower avg model latency (`944.93 ms` vs `1,277.15 ms`), and slightly lower total token cost (`$0.013477` vs `$0.014271`).

---

## Setup & Deployment Steps

### 1. Local Setup
```powershell
# Clone the repository and open its folder
cd SNH_AI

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

# Run all 43 unit & Streamlit UI tests
python -m pytest -v

# Run the 40-query evaluation benchmark (rate-limit paced)
python -u scripts/run_evaluation.py
```

### 3. Launch the Streamlit App
```powershell
python -m streamlit run app.py
```

### 4. Cloud Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (verify `.gitignore` excludes `.env`, `*.db`, and `__pycache__/`, while keeping `outputs/eval_comparison.png` and `data/eval_results.json` committed).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `app.py`.
3. Under **App Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_real_groq_api_key"
   NEUROROUTE_PUBLIC_DEPLOYMENT = "true"
   ```
4. Deploy. `NEUROROUTE_PUBLIC_DEPLOYMENT = "true"` (or Streamlit Cloud's `/mount/src/` path detection) automatically disables the live 40-query benchmark re-run button to protect API rate limits while keeping saved benchmark results viewable.

---

## Future Work (Explicitly Out of Scope for Hackathon Build)

- **Vision & Audio Routing Nodes:** Adding OCR/multimodal receipt & transcript understanding (`vision`) and voice helpdesk transcription (`audio`) as gated DAG nodes was intentionally left out of scope for this text-only core build.
- **High-Risk Policy Grounding:** Ensuring high-risk campus-service questions (such as legal-clinic queries like `Q38`) also trigger policy retrieval so out-of-scope gaps are caught before answering.
- **Persistent Vector Store & Staff Ticketing Webhook:** Replacing sample markdown files with live campus SIS connectors and forwarding staff referrals directly to a helpdesk ticket queue.

---

## Disclosure of APIs, Models, Data, and AI Tools

- **Inference API:** Groq Cloud API (`groq` Python SDK).
- **Language Models:** `openai/gpt-oss-20b` (small routing/estimation/drafting/verification model) and `openai/gpt-oss-120b` (large reasoning/escalation & baseline model).
- **Local Retrieval & ML Libraries:** `scikit-learn` (TF-IDF), custom pure-Python BM25 Okapi, `matplotlib`, `altair`, `pandas`, `streamlit`, `sqlite3`.
- **Policy Data:** All 6 campus policy documents (`data/sample_policies/*.md`) and 40 benchmark queries (`data/eval_queries.json`) are synthetic sample data created for demonstration.
- **AI Tools Used:** Built iteratively with **Antigravity** (Google DeepMind's agentic AI coding assistant powered by Gemini), with architecture review, live debugging, 43 automated tests, and 40 live Groq API benchmark runs executed and verified in this repository.
