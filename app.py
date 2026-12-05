"""NeuroRoute Streamlit Application — Self-Optimizing AI Student Helpdesk."""

from __future__ import annotations

import json
import pandas as pd
import altair as alt
import streamlit as st

from config import BUDGET, BudgetConfig, DB_PATH, MODELS, get_groq_api_key, is_public_deployment
from src.evaluator import EVAL_CHART_PATH, EVAL_RESULTS_PATH, run_evaluation
from src.llm_client import GroqLLMClient
from src.pipeline import NeuroRoutePipeline
from src.schemas import ExecutionResult
from src.storage import QueryStorage
from src.ui_helpers import load_sample_policy_files, render_execution_dag_svg

st.set_page_config(
    page_title="NeuroRoute — Self-Optimizing AI Router",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def get_storage() -> QueryStorage:
    return QueryStorage(DB_PATH)


def build_pipeline(
    confidence_threshold: float,
    max_steps: int,
    max_cost_usd: float,
    max_time_seconds: float,
    use_llm_estimator: bool,
    storage: QueryStorage | None = None,
) -> NeuroRoutePipeline:
    budget = BudgetConfig(
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        max_time_seconds=max_time_seconds,
        confidence_threshold=confidence_threshold,
    )
    client = GroqLLMClient()
    return NeuroRoutePipeline(
        llm_client=client,
        budget=budget,
        use_llm_estimator=use_llm_estimator,
        storage=storage,
    )


def _render_result_inspector(result: ExecutionResult, log_id: int | None, storage: QueryStorage) -> None:
    """Render live KPIs, decision graph, confidence breakdown, and feedback controls."""
    conf = result.confidence if result.confidence is not None else 0.0
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Confidence", f"{conf:.2f}")
    col2.metric("Total Cost", f"${result.total_cost_usd:.6f}")
    col3.metric(
        "Model Latency",
        f"{result.total_latency_ms:.0f} ms",
        delta=f"Retry wait: {result.total_retry_wait_ms:.0f} ms" if result.total_retry_wait_ms else None,
        delta_color="off",
    )
    col4.metric("Tokens", f"{result.total_tokens}")
    status_label = "Staff Referral" if result.referred_to_staff else ("Escalated" if result.escalated else "Direct")
    col5.metric("Outcome", status_label)

    # Feedback buttons persisted to SQLite
    if log_id is not None:
        fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 4])
        if fb_col1.button("👍 Helpful", key=f"fb_up_{log_id}"):
            storage.update_feedback(log_id, 1, "Marked helpful in UI")
            st.toast("Saved positive feedback to SQLite.")
        if fb_col2.button("👎 Inaccurate / Escalate", key=f"fb_down_{log_id}"):
            storage.update_feedback(log_id, -1, "Flagged inaccurate in UI")
            st.toast("Saved negative feedback to SQLite for future adaptation.")
        fb_col3.caption(f"Logged to SQLite as run #{log_id}")

    if result.adaptation_hint:
        st.info(f"**Adaptation Triggered:** {result.adaptation_hint.get('reason', '')}")

    st.subheader("Live Decision Graph")
    svg_html = render_execution_dag_svg(result.graph, result.steps)
    st.markdown(svg_html, unsafe_allow_html=True)
    st.caption(
        "Legend: Green = executed | Gray = skipped (e.g. escalation not needed) | "
        "Amber = budget stopped | Red = failed | Dashed arrow = conditional if_low_confidence"
    )

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:
        st.subheader("Complexity Estimator & Routing Reasons")
        est = result.estimate
        st.json(
            {
                "complexity": est.complexity,
                "risk": est.risk,
                "needs_retrieval": est.needs_retrieval,
                "needs_calculator": est.needs_calculator,
                "source": est.source,
                "reason": est.reason,
            }
        )
        st.markdown("**Node Reasons:**")
        for node in result.graph.nodes:
            st.markdown(f"- `{node.id}`: {node.reason}")

    with detail_col2:
        st.subheader("Multi-Signal Confidence Breakdown")
        bd = result.confidence_breakdown or {}
        v_sup = bd.get("verifier_support")
        r_sig = bd.get("retrieval_signal")
        a_agr = bd.get("answer_agreement")

        if v_sup is not None:
            st.write(f"Verifier Support: **{float(v_sup):.2f}**")
            st.progress(min(1.0, max(0.0, float(v_sup))))
        else:
            st.write("Verifier Support: **N/A** (fast path skipped verification)")

        if r_sig is not None:
            st.write(f"Retrieval Relevance: **{float(r_sig):.2f}** (raw={float(bd.get('raw_retrieval_score') or 0.0):.2f})")
            st.progress(min(1.0, max(0.0, float(r_sig))))
        else:
            st.write("Retrieval Relevance: **N/A** (retrieval not required)")

        if a_agr is not None:
            st.write(f"Answer Agreement: **{float(a_agr):.2f}**")
            st.progress(min(1.0, max(0.0, float(a_agr))))
        else:
            st.write("Answer Agreement: **N/A** (no grounding context)")

        if bd.get("cap_reason"):
            st.warning(f"Confidence capped due to: `{bd['cap_reason']}`")

    with st.expander("Step-by-Step Execution Trace & Telemetry"):
        trace_rows = [
            {
                "Step": s.node_id,
                "Component": s.component,
                "Status": s.status,
                "Latency (ms)": s.latency_ms,
                "Retry Wait (ms)": s.retry_wait_ms,
                "Tokens": s.total_tokens,
                "Cost ($)": round(s.cost_usd, 6),
                "Summary": s.output_summary,
            }
            for s in result.steps
        ]
        st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)


def render_sidebar() -> tuple[float, int, float, float, bool, str | None]:
    st.sidebar.title("🧠 NeuroRoute")
    st.sidebar.caption("SNH-AI-02 | Self-Optimizing AI Inference Router")
    st.sidebar.info(
        "**Use Case:** College Student Helpdesk\n\n"
        "**Dataset:** 6 synthetic sample policy documents (labeled as sample data)."
    )

    api_key = get_groq_api_key()
    if not api_key or api_key == "your_groq_api_key_here":
        st.sidebar.error("GROQ_API_KEY not found in .env. Add it before running queries.")
    else:
        st.sidebar.success(
            f"Models ready:\n- Small: `{MODELS['small'].model_id}`\n- Large: `{MODELS['large'].model_id}`"
        )

    st.sidebar.subheader("Budget & Routing Controls")
    conf_thresh = st.sidebar.slider(
        "Confidence Threshold", 0.40, 0.95, float(BUDGET.confidence_threshold), 0.02
    )
    max_steps = st.sidebar.slider("Max Execution Steps", 2, 10, int(BUDGET.max_steps), 1)
    max_cost = st.sidebar.number_input(
        "Max Cost Budget ($)", min_value=0.001, max_value=0.10, value=float(BUDGET.max_cost_usd), step=0.002, format="%.3f"
    )
    max_time = st.sidebar.slider("Max Time Budget (s)", 5.0, 45.0, float(BUDGET.max_time_seconds), 1.0)
    use_llm_est = st.sidebar.checkbox("Use LLM Estimator (fallback always active)", value=True)

    st.sidebar.subheader("Demo Prompts")
    sample_prompts = [
        "Hi! What can this student helpdesk help me with?",
        "When is the library open on Saturdays and Sundays?",
        "My hostel rent is 9 days past the due date. Including the grace period, how much late hostel fee do I owe?",
        "I missed my final exam due to hospitalization 24 hours ago. What is the medical appeal deadline and next step?",
        "Does the university cover international visa renewal reimbursement for part-time evening students?",
    ]
    clicked_prompt: str | None = None
    for idx, sp in enumerate(sample_prompts):
        short = sp[:46] + ("..." if len(sp) > 46 else "")
        if st.sidebar.button(short, key=f"demo_btn_{idx}", width="stretch"):
            clicked_prompt = sp

    st.sidebar.divider()
    st.sidebar.caption(
        "**Future Work:** Vision (receipt/transcript OCR) and Audio (voice helpdesk) "
        "routing nodes are intentionally scoped out for this release."
    )

    return conf_thresh, max_steps, max_cost, max_time, use_llm_est, clicked_prompt


def render_history_tab(storage: QueryStorage) -> None:
    st.header("Query History & Telemetry Dashboard")
    metrics = storage.get_summary_metrics()
    total = int(metrics.get("total_queries") or 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Queries", total)
    c2.metric("Avg Cost", f"${float(metrics.get('avg_cost_usd') or 0.0):.6f}")
    c3.metric("Avg Latency", f"{float(metrics.get('avg_latency_ms') or 0.0):.0f} ms")
    esc_rate = (int(metrics.get("escalated_count") or 0) / total * 100.0) if total else 0.0
    c4.metric("Escalation Rate", f"{esc_rate:.1f}%")
    ref_rate = (int(metrics.get("staff_referral_count") or 0) / total * 100.0) if total else 0.0
    c5.metric("Staff Referral Rate", f"{ref_rate:.1f}%")

    logs = storage.get_recent_logs(limit=100)
    if not logs:
        st.info("No queries logged yet. Ask a question in the Live Helpdesk tab to populate telemetry.")
        return

    df = pd.DataFrame(
        [
            {
                "ID": row["id"],
                "Timestamp": row["created_at"],
                "Query": row["query"],
                "Complexity": row["complexity"],
                "Risk": row["risk"],
                "Path": " -> ".join(row["path_taken"]),
                "Confidence": row["confidence"],
                "Tokens": row["total_tokens"],
                "Latency (ms)": row["total_latency_ms"],
                "Cost ($)": row["total_cost_usd"],
                "Escalated": row["escalated"],
                "Staff Ref": row["referred_to_staff"],
                "Feedback": row["feedback"],
            }
            for row in logs
        ]
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        cost_chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("ID:O", title="Query Run ID"),
                y=alt.Y("Cost ($):Q", title="Cost (USD)"),
                color=alt.Color("Escalated:N", title="Escalated"),
                tooltip=["ID", "Query", "Cost ($)", "Latency (ms)", "Confidence"],
            )
            .properties(title="Cost per Query", height=260)
        )
        st.altair_chart(cost_chart, width="stretch")

    with chart_col2:
        lat_chart = (
            alt.Chart(df)
            .mark_line(point=True)
            .encode(
                x=alt.X("ID:O", title="Query Run ID"),
                y=alt.Y("Latency (ms):Q", title="Latency (ms)"),
                tooltip=["ID", "Query", "Latency (ms)", "Path"],
            )
            .properties(title="Latency per Query", height=260)
        )
        st.altair_chart(lat_chart, width="stretch")

    st.subheader("Logged Runs")
    st.dataframe(df, width="stretch", hide_index=True)


def render_policies_tab() -> None:
    st.header("Sample Campus Policy Documents")
    st.warning("All documents below are synthetic SAMPLE DATA created for the hackathon helpdesk demo.")
    for doc in load_sample_policy_files():
        with st.expander(doc["filename"]):
            st.markdown(doc["content"])


def render_eval_and_adaptation_tab(storage: QueryStorage) -> None:
    st.header("Evaluation (NeuroRoute vs Always-Large) & Adaptation Memory")

    st.subheader("1. Benchmark Results (40 Labelled Queries)")
    public_mode = is_public_deployment()
    if st.button(
        "Run Fresh Benchmark (Rate-Limit Paced)",
        key="run_eval_btn",
        disabled=public_mode,
        help="Disabled on public deployments to protect API quota; showing saved benchmark results below."
        if public_mode
        else None,
    ):
        progress_bar = st.progress(0.0, text="Running evaluation...")

        def _cb(idx: int, total: int, rec: dict) -> None:
            progress_bar.progress(idx / total, text=f"Evaluated {idx}/{total}: {rec['id']}")

        run_evaluation(progress_callback=_cb)
        st.success("Benchmark completed and saved!")
    if public_mode:
        st.caption("Live benchmark re-runs are disabled in public deployment mode to protect API rate limits.")

    if EVAL_RESULTS_PATH.exists():
        payload = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        summary = payload.get("summary", {})
        nr = summary.get("neuroroute", {})
        bl = summary.get("always_large", {})

        if nr and bl:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "NeuroRoute Accuracy",
                f"{nr['accuracy'] * 100:.1f}%",
                delta=f"{(nr['accuracy'] - bl['accuracy']) * 100:+.1f}% vs Large",
            )
            m2.metric(
                "Always-Large Accuracy",
                f"{bl['accuracy'] * 100:.1f}%",
            )
            m3.metric(
                "Avg Cost Savings",
                f"{summary.get('cost_savings_pct', 0.0):.1f}%",
                delta=f"${nr['total_cost_usd']:.5f} vs ${bl['total_cost_usd']:.5f}",
            )
            m4.metric(
                "Avg Latency",
                f"{nr['avg_latency_ms']:.0f} ms",
                delta=f"{nr['avg_latency_ms'] - bl['avg_latency_ms']:+.0f} ms vs Large",
                delta_color="inverse",
            )

            comp_df = pd.DataFrame(
                [
                    {
                        "System": "NeuroRoute",
                        "Accuracy (%)": round(nr["accuracy"] * 100, 2),
                        "Avg Latency (ms)": nr["avg_latency_ms"],
                        "Total Cost ($)": nr["total_cost_usd"],
                    },
                    {
                        "System": "Always-Large",
                        "Accuracy (%)": round(bl["accuracy"] * 100, 2),
                        "Avg Latency (ms)": bl["avg_latency_ms"],
                        "Total Cost ($)": bl["total_cost_usd"],
                    },
                ]
            )
            c_left, c_right = st.columns(2)
            with c_left:
                st.altair_chart(
                    alt.Chart(comp_df)
                    .mark_bar()
                    .encode(x="System:N", y="Accuracy (%):Q", color="System:N")
                    .properties(title="Accuracy Comparison", height=240),
                    width="stretch",
                )
            with c_right:
                st.altair_chart(
                    alt.Chart(comp_df)
                    .mark_bar()
                    .encode(x="System:N", y="Total Cost ($):Q", color="System:N")
                    .properties(title="Total Cost Comparison (USD)", height=240),
                    width="stretch",
                )

            if EVAL_CHART_PATH.exists():
                with st.expander("Saved 3-Panel Benchmark Chart (PNG)"):
                    st.image(str(EVAL_CHART_PATH))

            cat_rows = [
                {
                    "Category": cat,
                    "Queries": vals["count"],
                    "NeuroRoute Acc %": round(vals["neuroroute_accuracy"] * 100, 1),
                    "Always-Large Acc %": round(vals["always_large_accuracy"] * 100, 1),
                    "NR Avg Latency (ms)": vals["neuroroute_avg_latency_ms"],
                    "Large Avg Latency (ms)": vals["always_large_avg_latency_ms"],
                    "NR Cost ($)": vals["neuroroute_cost_usd"],
                    "Large Cost ($)": vals["always_large_cost_usd"],
                }
                for cat, vals in summary.get("by_category", {}).items()
            ]
            st.subheader("Per-Category Breakdown")
            st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

            with st.expander("All Evaluated Queries"):
                rec_rows = [
                    {
                        "ID": r["id"],
                        "Category": r["category"],
                        "Query": r["query"],
                        "NR Pass": r["neuroroute"]["correct"],
                        "Large Pass": r["always_large"]["correct"],
                        "NR Path": " -> ".join(r["neuroroute"]["path_taken"]),
                        "NR Conf": r["neuroroute"]["confidence"],
                        "NR Cost ($)": r["neuroroute"]["cost_usd"],
                        "Large Cost ($)": r["always_large"]["cost_usd"],
                    }
                    for r in payload.get("records", [])
                ]
                st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)
    else:
        st.info("No saved benchmark results yet. Run `python scripts/run_evaluation.py` or click the button above.")

    st.divider()
    st.subheader("2. Adaptation Memory (SQLite Failure & Feedback Cases)")
    failures = storage.get_failure_cases(limit=50)
    if failures:
        st.caption(
            "Future queries similar to these cases automatically route directly to the large model "
            "with a stricter confidence threshold."
        )
        st.dataframe(pd.DataFrame(failures), width="stretch", hide_index=True)
    else:
        st.info("No failure, negative-feedback, or escalation cases stored yet.")


def main() -> None:
    storage = get_storage()
    conf_thresh, max_steps, max_cost, max_time, use_llm_est, clicked_prompt = render_sidebar()

    st.title("NeuroRoute: Self-Optimizing AI Inference Architecture")
    st.caption(
        "Dynamic Complexity Estimation → Model/Tool DAG Generation → Execution → "
        "Multi-Signal Confidence Check → Automatic Escalation & Staff Referral"
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "latest_log_id" not in st.session_state:
        st.session_state["latest_log_id"] = None

    tab_chat, tab_history, tab_eval, tab_policies = st.tabs(
        [
            "💬 Live Helpdesk & Decision Graph",
            "📊 History Dashboard",
            "📈 Evaluation & Adaptation",
            "📚 Sample Policy Docs",
        ]
    )

    with tab_chat:
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_prompt = st.chat_input("Ask a student helpdesk question (e.g., library hours, hostel late fee, GPA)...")
        active_prompt = clicked_prompt or typed_prompt

        if active_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Estimating complexity, building DAG, and executing..."):
                    pipeline = build_pipeline(
                        conf_thresh, max_steps, max_cost, max_time, use_llm_est, storage=storage
                    )
                    result = pipeline.run(active_prompt)
                    log_id = storage.log_result(result)
                    st.session_state["latest_result"] = result
                    st.session_state["latest_log_id"] = log_id
                    st.session_state["chat_history"].append({"role": "assistant", "content": result.answer})
                    st.markdown(result.answer)

        if st.session_state["latest_result"] is not None:
            st.divider()
            _render_result_inspector(
                st.session_state["latest_result"],
                st.session_state["latest_log_id"],
                storage,
            )

    with tab_history:
        render_history_tab(storage)

    with tab_eval:
        render_eval_and_adaptation_tab(storage)

    with tab_policies:
        render_policies_tab()


if __name__ == "__main__":
    main()
