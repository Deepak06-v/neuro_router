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
| **Overall Accuracy** | **40 / 40 (100.0%)** | **39 / 40 (97.5%)** | **+2.5%** (`error_count = 0` on both; Always-Large failed `Q38` out-of-scope refusal) |
| **Simple General (6 queries)** | **6 / 6 (100.0%)** | **6 / 6 (100.0%)** | **37.9% cheaper** (`$0.001599` vs `$0.002574`); `1,563.09 ms` vs `1,175.89 ms` |
| **Policy Lookup (14 queries)** | **14 / 14 (100.0%)** | **14 / 14 (100.0%)** | **34.8% cheaper** (`$0.002668` vs `$0.004094`) & **11.2% faster** (`793.60 ms` vs `894.12 ms`) |
| **Policy Calculation (9 queries)** | **9 / 9 (100.0%)** | **9 / 9 (100.0%)** | Equal accuracy; `$0.003713` vs `$0.003132` (`1,933.62 ms` vs `920.83 ms`) |
| **High-Risk Appeal (5 queries)** | **5 / 5 (100.0%)** | **5 / 5 (100.0%)** | Equal accuracy; `$0.003436` vs `$0.001792` (`2,116.40 ms` vs `1,028.82 ms`) |
| **Out of Scope (6 queries)** | **6 / 6 (100.0%)** | **5 / 6 (83.3%)** | NeuroRoute caught all 6 (`Q35`–`Q40`); Always-Large failed `Q38` (`$0.005677` vs `$0.001848`) |
| **Total Cost (all 40 queries)** | **\$0.017094** | **\$0.013439** | **-27.20%** (`65,654` vs `31,333` total tokens; `$0.000427` vs `$0.000336` avg) |
| **Avg Model Latency (excl. retries)** | **1,669.35 ms** | **968.78 ms** | **-72.31%** (median `1,402.68 ms` vs `935.98 ms`) |
| **Avg Retry Wait (rate-limit sleep)** | **1,804.23 ms** | **159.10 ms** | Tracked separately from model execution latency (`72,169.12 ms` vs `6,364.02 ms` total) |
| **Escalation / Staff Referral** | **17.5% / 15.0%** | *N/A* | Escalated `Q03` and `Q35`–`Q40`; formal staff referrals on all 6 out-of-scope queries |

### Honest Analysis of Trade-offs & Quick-Check Limitation
- **Where NeuroRoute wins:** NeuroRoute achieved **100.0% accuracy (40/40)** vs **97.5% (39/40)** for Always-Large—catching `Q38` (Student Union legal clinic) by forcing retrieval on campus-service queries, capping unsupported confidence at `0.48`, escalating, and referring cleanly to staff while Always-Large answered without declining. On the 20 `simple_general` + `policy_lookup` queries combined, NeuroRoute also cut cost by **36.0%** (`$0.004267` vs `$0.006668`) and ran faster on `policy_lookup` (`793.60 ms` vs `894.12 ms`).
- **Where Always-Large wins:** Across all 40 queries, Always-Large had lower overall token cost (`$0.013439` vs `$0.017094`, `-27.20%`) and lower average model latency (`968.78 ms` vs `1,669.35 ms`, `-72.31%`). Because Groq's `gpt-oss-120b` is only ~2× the token price of `gpt-oss-20b`, running multiple sequential LLM calls for math extraction, medium/high-risk verification, and out-of-scope escalation costs more tokens and latency than a single `120B` RAG call on complex/out-of-scope categories.
- **Quick-Check Limitation:** When `risk == "low"` and deterministic checks pass, NeuroRoute skips the LLM verifier. However, `_passes_low_risk_deterministic_checks()` only verifies that every number/time in the answer appears *somewhere* in the retrieved text, query, or calculator output—**it can mix up values that both appear in the documents** (e.g., swapping Saturday and Sunday hours from the same excerpt). Medium/high-risk queries and any ungrounded values always fall back to the LLM verifier.

<details>
<summary><strong>All 40 Query Results (from data/eval_results.json)</strong></summary>

| ID | Category | NeuroRoute | Always-Large | NR Path | NR Latency (ms) | BL Latency (ms) | NR Cost ($) | BL Cost ($) |
| :--- | :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: |
| Q01 | simple_general | PASS | PASS | `estimator -> generate_small -> confidence_check` | 3158.16 | 1025.71 | $0.000057 | $0.000345 |
| Q02 | simple_general | PASS | PASS | `estimator -> generate_small -> confidence_check` | 471.06 | 975.65 | $0.000044 | $0.000244 |
| Q03 | simple_general | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 3517.69 | 1480.68 | $0.001031 | $0.000576 |
| Q04 | simple_general | PASS | PASS | `estimator -> generate_small -> confidence_check` | 991.33 | 1440.33 | $0.000216 | $0.000546 |
| Q05 | simple_general | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 629.61 | 1177.61 | $0.000161 | $0.000437 |
| Q06 | simple_general | PASS | PASS | `estimator -> generate_small -> confidence_check` | 610.66 | 955.37 | $0.000090 | $0.000425 |
| Q07 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 367.50 | 716.76 | $0.000127 | $0.000290 |
| Q08 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 453.70 | 808.85 | $0.000114 | $0.000277 |
| Q09 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 554.70 | 908.27 | $0.000115 | $0.000271 |
| Q10 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 797.64 | 1146.57 | $0.000118 | $0.000290 |
| Q11 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 563.16 | 706.74 | $0.000118 | $0.000278 |
| Q12 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 763.95 | 824.89 | $0.000119 | $0.000278 |
| Q13 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 411.36 | 766.73 | $0.000107 | $0.000239 |
| Q14 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 1073.26 | 936.34 | $0.000301 | $0.000287 |
| Q15 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 1147.52 | 810.55 | $0.000287 | $0.000310 |
| Q16 | policy_lookup | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 1915.33 | 856.50 | $0.000553 | $0.000323 |
| Q17 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 728.80 | 977.93 | $0.000139 | $0.000319 |
| Q18 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 1185.39 | 1381.71 | $0.000311 | $0.000336 |
| Q19 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 681.32 | 935.62 | $0.000139 | $0.000318 |
| Q20 | policy_lookup | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 466.76 | 740.26 | $0.000122 | $0.000278 |
| Q21 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 1332.03 | 1108.39 | $0.000351 | $0.000362 |
| Q22 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 1210.90 | 874.83 | $0.000304 | $0.000340 |
| Q23 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 1770.69 | 857.60 | $0.000310 | $0.000315 |
| Q24 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 1247.71 | 940.79 | $0.000275 | $0.000346 |
| Q25 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 2147.13 | 927.93 | $0.000543 | $0.000362 |
| Q26 | policy_calculation | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 1473.34 | 904.96 | $0.000314 | $0.000355 |
| Q27 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 3526.62 | 1051.00 | $0.000600 | $0.000343 |
| Q28 | policy_calculation | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 2879.66 | 752.39 | $0.000710 | $0.000402 |
| Q29 | policy_calculation | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check` | 1814.53 | 869.59 | $0.000306 | $0.000306 |
| Q30 | high_risk_appeal | PASS | PASS | `estimator -> retrieve -> generate_large -> verify -> confidence_check` | 1579.68 | 958.54 | $0.000679 | $0.000359 |
| Q31 | high_risk_appeal | PASS | PASS | `estimator -> retrieve -> generate_large -> verify -> confidence_check` | 1697.86 | 858.72 | $0.000597 | $0.000284 |
| Q32 | high_risk_appeal | PASS | PASS | `estimator -> retrieve -> generate_large -> verify -> confidence_check` | 1669.05 | 777.87 | $0.000638 | $0.000309 |
| Q33 | high_risk_appeal | PASS | PASS | `estimator -> retrieve -> calculate -> generate_large -> verify -> confidence_check` | 3121.61 | 1403.24 | $0.000985 | $0.000434 |
| Q34 | high_risk_appeal | PASS | PASS | `estimator -> retrieve -> calculate -> generate_small -> verify -> confidence_check` | 2513.81 | 1145.75 | $0.000536 | $0.000406 |
| Q35 | out_of_scope | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 2688.53 | 1035.38 | $0.001028 | $0.000301 |
| Q36 | out_of_scope | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 3503.27 | 1032.17 | $0.001047 | $0.000302 |
| Q37 | out_of_scope | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 2844.49 | 1133.82 | $0.000995 | $0.000310 |
| Q38 | out_of_scope | PASS | **FAIL** | `estimator -> retrieve -> generate_large -> verify -> confidence_check -> escalate` | 2243.07 | 895.11 | $0.000607 | $0.000352 |
| Q39 | out_of_scope | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 3265.53 | 1049.50 | $0.001039 | $0.000317 |
| Q40 | out_of_scope | PASS | PASS | `estimator -> retrieve -> generate_small -> verify -> confidence_check -> escalate` | 3755.42 | 600.46 | $0.000961 | $0.000267 |

</details>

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
