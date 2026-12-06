# NeuroRoute — 3-Minute Hackathon Demo Video Script

**Target Duration:** 3:00 (180 seconds)  
**App URL:** Run `python -m streamlit run app.py` before recording.  
**Pre-check:** Have Tab 1 (*Live Helpdesk & Decision Graph*), Tab 3 (*Evaluation & Adaptation*), and `data/sample_policies/` ready.

---

## 0:00 – 0:25 | Hook & Problem (25s)
- **Visual:** Show title banner of NeuroRoute Streamlit UI (`app.py`).
- **Narration:**
  > "Most AI apps use one static pipeline for every prompt—either a cheap small model that hallucinates on hard rules, or an expensive large model that wastes time and tokens on simple questions. For SpectoV track SNH-AI-02, I built **NeuroRoute**, a self-optimizing AI inference architecture demonstrated on a college student helpdesk with sample campus policy documents."

---

## 0:25 – 0:55 | Hybrid Estimator & Fast Path Demo (30s)
- **Visual:** Click the first sidebar demo button: *"Hi! What can this student helpdesk help me with?"* and point to the **Live Decision Graph** SVG + KPI strip.
- **Narration:**
  > "Watch what happens on a simple greeting. Clear queries use our zero-cost rule estimator—only ambiguous queries invoke the LLM estimator. Because complexity and risk are both low, our dynamic DAG planner skips retrieval and verification, routes straight to the small model `gpt-oss-20b`, and skips escalation. Model execution latency is shown separately from any API retry wait time."

---

## 0:55 – 1:40 | Sequential Policy Retrieval -> Safe Calculator Demo (45s)
- **Visual:** Click the 3rd sidebar demo button: *"My hostel rent is 9 days past the due date. Including the grace period, how much late hostel fee do I owe?"* Scroll to show the `Retrieve Campus Policy -> Safe Calculator -> Small Model` DAG, the Confidence Breakdown, and the `$100.00` answer.
- **Narration:**
  > "Now watch a policy plus math query. The planner adds a `retrieve -> calculate` edge so local BM25 plus TF-IDF retrieval fetches the sample Hostel Policy—which has a 5-day grace period and a \$25 per-day fine—before our **Safe AST Calculator** runs. We never use `eval()`. Python's AST evaluator computes `(9 - 5) * 25 = 100` deterministically. Because risk is low and deterministic numeric checks pass, we skip the extra LLM verifier call and compute confidence from retrieval and agreement signals."

---

## 1:40 – 2:20 | Low-Confidence Escalation, Staff Referral & Adaptation (40s)
- **Visual:** Click the 5th sidebar demo button (*"Does the university cover international visa renewal reimbursement..."*). Show the dashed `escalate` node turning green, `Staff Referral`, the student-friendly reason, and `helpdesk@sample-campus.edu`. Then click `👎 Inaccurate / Escalate` or switch to the **Evaluation & Adaptation** tab to show SQLite failure memory.
- **Narration:**
  > "What if a student asks something not in our campus policies? Retrieval scores low and the LLM verifier flags missing information, capping confidence below our 0.72 threshold. NeuroRoute escalates to `gpt-oss-120b` within step, cost, and time budgets—and when it is still unsupported, it gives a clear, student-friendly referral to campus staff. Every run and thumbs-down feedback is logged in SQLite so similar future queries escalate directly to the large model."

---

## 2:20 – 3:00 | Real 40-Query Benchmark & Honest Takeaways (40s)
- **Visual:** Switch to **Evaluation & Adaptation** tab showing the 40-query metrics, Altair comparison charts, and per-category table (or show `outputs/eval_comparison.png`). Notice the benchmark re-run button is automatically disabled on public deployments to protect API quota.
- **Narration:**
  > "Finally, we benchmarked NeuroRoute against an Always-Large RAG baseline across 40 labelled queries on live Groq APIs with zero API errors. NeuroRoute scored 100% accuracy (40 out of 40) compared to 97.5% (39 out of 40) for Always-Large, which failed to decline out-of-scope query `Q38` while NeuroRoute caught it and referred cleanly to staff. On our 20 simple and policy-lookup queries, NeuroRoute cut cost by 36%—and ran faster on policy lookups. Across all 40 queries, multi-step math extraction, verification, and 120B escalation resulted in 1,669 ms average model latency vs 969 ms and 27.2% higher total cost, which we report transparently. We also note our deterministic quick check can mix up values that both appear in a document, so medium and high-risk queries always run the LLM verifier. Vision and audio nodes are scoped as future work. Thank you!"

---

## Quick Judge Q&A Cheat Sheet
- **Why not just 3 fixed routes?** `GraphPlanner` composes nodes dynamically from complexity, risk, retrieval, calculation, and SQLite adaptation signals—and enforces `retrieve -> calculate` ordering whenever calculations depend on campus policies.
- **How do you prevent calculator code injection?** `src/calculator.py` parses with `ast.parse(..., mode="eval")` and allows only numeric constants and arithmetic operators—zero `eval()` or `exec()`.
- **How did you cut latency and cost without losing safety, and what are the limits?** Clear queries use zero-cost rules (`rule_clear`), LLM estimation runs only on ambiguous queries, and low-risk answers pass deterministic grounding + strict number/time checks (`deterministic_checks`) before skipping the LLM verifier. Limitation: the quick check only verifies that numbers/times appear in the source, so it can mix up two values that both appear in the documents; medium/high-risk queries always invoke the LLM verifier, and campus-specific answers without retrieved support are capped at `0.45` confidence.
- **Why was overall cost higher than Always-Large in the 40-query test?** On Groq, `gpt-oss-120b` is only ~2× the price of `gpt-oss-20b`, while calculation, high-risk, and out-of-scope queries trigger extra verification or 120B escalation calls (`$0.017094` vs `$0.013439` overall). In exchange, NeuroRoute reached 40/40 (100%) accuracy vs 39/40 (97.5%) for Always-Large, and saved 36.0% cost on the 20 simple and policy-lookup queries (`$0.004267` vs `$0.006668`).
