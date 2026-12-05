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

## 0:25 – 0:55 | Architecture & Fast Path Demo (30s)
- **Visual:** Click the first sidebar demo button: *"Hi! What can this student helpdesk help me with?"* and point to the **Live Decision Graph** SVG + KPI strip.
- **Narration:**
  > "Watch what happens on a simple greeting. First, the Complexity Estimator classifies complexity, risk, and whether retrieval or calculation is needed—with a deterministic rule-based fallback if the API ever fails. Because complexity and risk are both low, our dynamic DAG planner skips retrieval and verification, routes straight to the small model `gpt-oss-20b`, and skips escalation—keeping cost around a fraction of a cent."

---

## 0:55 – 1:40 | Dynamic Tool Fan-In & Safe Calculator Demo (45s)
- **Visual:** Click the 3rd sidebar demo button: *"My hostel rent is 9 days past the due date. Including the grace period, how much late hostel fee do I owe?"* Scroll to show the parallel `retrieve` + `calculate` fan-in nodes in the SVG graph, the 3-signal Confidence Breakdown, and the `$100.00` answer.
- **Narration:**
  > "Now watch a policy plus math query. The planner dynamically generates a diamond DAG: local BM25 plus TF-IDF retrieval fetches the sample Hostel Policy—which has a 5-day grace period and a \$25 per-day fine—and feeds that into our **Safe AST Calculator**. We never use `eval()`. Python's AST evaluator computes `(9 - 5) * 25 = 100` deterministically. Next, an independent verifier checks the draft, and confidence combines verifier support, retrieval score, and numeric agreement—not model self-rating."

---

## 1:40 – 2:20 | Low-Confidence Escalation, Staff Referral & Adaptation (40s)
- **Visual:** Click the 5th sidebar demo button (*"Does the university cover international visa renewal reimbursement..."*). Show the dashed `escalate` node turning green, `Staff Referral`, and `helpdesk@sample-campus.edu`. Then click `👎 Inaccurate / Escalate` or switch to the **Evaluation & Adaptation** tab to show SQLite failure memory.
- **Narration:**
  > "What if a student asks something not in our campus policies? Retrieval scores low and the verifier flags missing information, capping confidence below our 0.72 threshold. NeuroRoute escalates to `gpt-oss-120b` within our step, cost, and time budgets—and when it is still unsupported, it refuses to guess and refers the student to campus staff. Every run and thumbs-down feedback is stored in SQLite so similar future queries escalate directly to the large model."

---

## 2:20 – 3:00 | Real 40-Query Benchmark & Honest Takeaways (40s)
- **Visual:** Switch to **Evaluation & Adaptation** tab showing the 40-query metrics, Altair comparison charts, and per-category table (or show `outputs/eval_comparison.png`).
- **Narration:**
  > "Finally, we benchmarked NeuroRoute against an Always-Large RAG baseline across 40 labelled queries on live Groq APIs. Both systems hit 100% accuracy with zero errors. On simple queries, NeuroRoute cut cost by 63% and reduced latency by 16%. Across all 40 queries, multi-step verification added latency and ~45% total token cost—which we report transparently—while giving us deterministic math, confidence gating, and 100% safe staff referrals. Vision and audio nodes are scoped as future work. Thank you!"

---

## Quick Judge Q&A Cheat Sheet
- **Why not just 3 fixed routes?** `GraphPlanner` composes nodes independently from 4 estimator signals + SQLite adaptation hints, generating distinct DAG shapes including parallel `retrieve + calculate` fan-in and conditional `escalate` edges.
- **How do you prevent calculator code injection?** `src/calculator.py` parses with `ast.parse(..., mode="eval")` and allows only numeric constants and arithmetic operators—zero `eval()` or `exec()`.
- **How is confidence computed?** Weighted combination of `verifier_support` (0.45), calibrated `retrieval_signal` (0.30), and deterministic/verifier `answer_agreement` (0.25), hard-capped below threshold if info is missing or contradicted.
- **Why was overall cost higher than Always-Large in the 40-query test?** On Groq, `gpt-oss-120b` is only ~2× the price of `gpt-oss-20b`, while NeuroRoute runs 3–4 LLM calls (Estimator + Draft + Verifier) on policy/math queries. Disabling LLM estimation (`use_llm_estimator=False`) removes estimator overhead immediately.
