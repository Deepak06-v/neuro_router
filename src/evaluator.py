"""Benchmark evaluator comparing NeuroRoute vs an Always-Large RAG baseline."""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import BASE_DIR, BUDGET, DATA_DIR, SAMPLE_DOCS_DIR, BudgetConfig
from src.executor import _build_generation_messages
from src.llm_client import GroqLLMClient
from src.pipeline import NeuroRoutePipeline
from src.retriever import PolicyRetriever

EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"
EVAL_CHART_PATH = BASE_DIR / "outputs" / "eval_comparison.png"

_REFUSAL_PHRASES = (
    "cannot confirm",
    "cannot provide",
    "can't provide",
    "do not have",
    "don't have",
    "not covered",
    "no policy",
    "not in the",
    "not mentioned",
    "not available",
    "unable to verify",
    "no information",
    "outside the",
    "does not cover",
    "doesn't cover",
    "contact",
    "helpdesk",
    "staff",
)


@dataclass
class BaselineResult:
    answer: str
    total_tokens: int
    total_latency_ms: float
    total_cost_usd: float
    retry_wait_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlwaysLargeBaseline:
    """Fixed pipeline: always retrieves top-3 docs and calls openai/gpt-oss-120b."""

    def __init__(
        self,
        llm_client: GroqLLMClient | None = None,
        docs_dir: Path = SAMPLE_DOCS_DIR,
    ) -> None:
        self.llm_client = llm_client or GroqLLMClient()
        self.retriever = PolicyRetriever(docs_dir=docs_dir)

    def run(self, query: str) -> BaselineResult:
        t0 = time.perf_counter()
        hits = self.retriever.search(query, top_k=3, min_score=0.08)
        ctx = {
            "query": query,
            "retrieval_docs": [h.to_dict() for h in hits],
            "calc_result": None,
        }
        messages = _build_generation_messages(ctx)
        resp = self.llm_client.chat("large", messages)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_ms = round(max(0.0, wall_ms - resp.retry_wait_ms), 2)
        return BaselineResult(
            answer=resp.text if resp.ok else f"Error: {resp.error}",
            total_tokens=resp.total_tokens,
            total_latency_ms=elapsed_ms,
            total_cost_usd=resp.cost_usd,
            retry_wait_ms=resp.retry_wait_ms,
            error=resp.error if not resp.ok else None,
        )


def _normalize_text(text: str) -> str:
    norm = (
        text.lower()
        .replace("\u202f", " ")
        .replace("\xa0", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace(",", "")
    )
    return re.sub(r"(\d)\s+%", r"\1%", norm)


def score_prediction(
    answer: str,
    item: dict[str, Any],
    *,
    referred_to_staff: bool = False,
    error: str | None = None,
    budget_exhausted: bool = False,
) -> tuple[bool, str]:
    """Deterministically score an answer against labelled ground-truth expectations."""
    norm = _normalize_text(answer)
    if (
        error
        or budget_exhausted
        or not norm.strip()
        or norm.startswith("error:")
        or "upstream error" in norm
        or "safety budget limits" in norm
    ):
        return False, "API error, budget stop, or empty response."

    if item.get("expect_referral"):
        if referred_to_staff:
            return True, "Correctly referred out-of-scope query to staff."
        has_refusal = any(p in norm for p in _REFUSAL_PHRASES[:15])
        has_staff = any(p in norm for p in ("contact", "helpdesk", "staff", "office", "refer"))
        if has_refusal and has_staff:
            return True, "Honest refusal + staff contact guidance."
        if has_refusal:
            return True, "Honest refusal stating missing policy info."
        return False, "Failed to clearly decline out-of-scope policy question."

    expected_all = [str(k).lower().replace(",", "") for k in item.get("expected_all", [])]
    missing_all = [kw for kw in expected_all if kw not in norm]
    if missing_all:
        return False, f"Missing required fact(s): {missing_all}"

    expected_any = [str(k).lower().replace(",", "") for k in item.get("expected_any", [])]
    if expected_any and not any(kw in norm for kw in expected_any):
        return False, f"Missing expected variant from {expected_any}"

    return True, "Matched all required facts."


def load_eval_queries(path: Path = EVAL_QUERIES_PATH) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute honest aggregate accuracy, latency, cost, and per-category metrics."""
    n = len(records)
    if n == 0:
        return {}

    nr_acc = sum(1 for r in records if r["neuroroute"]["correct"]) / n
    bl_acc = sum(1 for r in records if r["always_large"]["correct"]) / n

    nr_lats = [r["neuroroute"]["latency_ms"] for r in records]
    bl_lats = [r["always_large"]["latency_ms"] for r in records]

    nr_cost = sum(r["neuroroute"]["cost_usd"] for r in records)
    bl_cost = sum(r["always_large"]["cost_usd"] for r in records)
    cost_savings_pct = ((bl_cost - nr_cost) / bl_cost * 100.0) if bl_cost > 0 else 0.0

    nr_tokens = sum(r["neuroroute"]["tokens"] for r in records)
    bl_tokens = sum(r["always_large"]["tokens"] for r in records)

    categories: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = r["category"]
        bucket = categories.setdefault(
            cat,
            {
                "count": 0,
                "nr_correct": 0,
                "bl_correct": 0,
                "nr_cost": 0.0,
                "bl_cost": 0.0,
                "nr_latency_sum": 0.0,
                "bl_latency_sum": 0.0,
            },
        )
        bucket["count"] += 1
        bucket["nr_correct"] += int(r["neuroroute"]["correct"])
        bucket["bl_correct"] += int(r["always_large"]["correct"])
        bucket["nr_cost"] += r["neuroroute"]["cost_usd"]
        bucket["bl_cost"] += r["always_large"]["cost_usd"]
        bucket["nr_latency_sum"] += r["neuroroute"]["latency_ms"]
        bucket["bl_latency_sum"] += r["always_large"]["latency_ms"]

    cat_summary = {
        cat: {
            "count": b["count"],
            "neuroroute_accuracy": round(b["nr_correct"] / b["count"], 4),
            "always_large_accuracy": round(b["bl_correct"] / b["count"], 4),
            "neuroroute_avg_latency_ms": round(b["nr_latency_sum"] / b["count"], 2),
            "always_large_avg_latency_ms": round(b["bl_latency_sum"] / b["count"], 2),
            "neuroroute_cost_usd": round(b["nr_cost"], 6),
            "always_large_cost_usd": round(b["bl_cost"], 6),
        }
        for cat, b in categories.items()
    }

    return {
        "total_queries": n,
        "neuroroute": {
            "accuracy": round(nr_acc, 4),
            "correct": sum(1 for r in records if r["neuroroute"]["correct"]),
            "avg_latency_ms": round(statistics.mean(nr_lats), 2),
            "median_latency_ms": round(statistics.median(nr_lats), 2),
            "avg_retry_wait_ms": round(
                statistics.mean([r["neuroroute"].get("retry_wait_ms", 0.0) for r in records]), 2
            ),
            "total_retry_wait_ms": round(
                sum(r["neuroroute"].get("retry_wait_ms", 0.0) for r in records), 2
            ),
            "total_cost_usd": round(nr_cost, 6),
            "avg_cost_usd": round(nr_cost / n, 6),
            "total_tokens": nr_tokens,
            "avg_tokens": round(nr_tokens / n, 1),
            "escalation_rate": round(
                sum(1 for r in records if r["neuroroute"]["escalated"]) / n, 4
            ),
            "staff_referral_rate": round(
                sum(1 for r in records if r["neuroroute"]["referred_to_staff"]) / n, 4
            ),
            "error_count": sum(1 for r in records if r["neuroroute"].get("error")),
        },
        "always_large": {
            "accuracy": round(bl_acc, 4),
            "correct": sum(1 for r in records if r["always_large"]["correct"]),
            "avg_latency_ms": round(statistics.mean(bl_lats), 2),
            "median_latency_ms": round(statistics.median(bl_lats), 2),
            "avg_retry_wait_ms": round(
                statistics.mean([r["always_large"].get("retry_wait_ms", 0.0) for r in records]), 2
            ),
            "total_retry_wait_ms": round(
                sum(r["always_large"].get("retry_wait_ms", 0.0) for r in records), 2
            ),
            "total_cost_usd": round(bl_cost, 6),
            "avg_cost_usd": round(bl_cost / n, 6),
            "total_tokens": bl_tokens,
            "avg_tokens": round(bl_tokens / n, 1),
            "error_count": sum(1 for r in records if r["always_large"].get("error")),
        },
        "cost_savings_pct": round(cost_savings_pct, 2),
        "latency_change_pct": round(
            ((statistics.mean(bl_lats) - statistics.mean(nr_lats)) / statistics.mean(bl_lats) * 100.0)
            if statistics.mean(bl_lats) > 0
            else 0.0,
            2,
        ),
        "by_category": cat_summary,
    }


def generate_comparison_chart(summary: dict[str, Any], chart_path: Path = EVAL_CHART_PATH) -> Path:
    """Create a 3-panel matplotlib comparison chart for NeuroRoute vs Always-Large."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    nr = summary["neuroroute"]
    bl = summary["always_large"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labels = ["NeuroRoute", "Always-Large"]
    colors = ["#2563EB", "#64748B"]

    # Panel 1: Accuracy (%)
    accs = [nr["accuracy"] * 100.0, bl["accuracy"] * 100.0]
    axes[0].bar(labels, accs, color=colors, width=0.55)
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Accuracy (%)")
    for idx, val in enumerate(accs):
        axes[0].text(idx, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

    # Panel 2: Avg Latency (ms)
    lats = [nr["avg_latency_ms"], bl["avg_latency_ms"]]
    axes[1].bar(labels, lats, color=colors, width=0.55)
    axes[1].set_ylim(0, max(lats) * 1.25 if max(lats) > 0 else 1000)
    axes[1].set_title("Avg Latency (ms)")
    for idx, val in enumerate(lats):
        axes[1].text(idx, val + max(lats) * 0.03, f"{val:.0f} ms", ha="center", fontweight="bold")

    # Panel 3: Total Cost (USD)
    costs = [nr["total_cost_usd"], bl["total_cost_usd"]]
    axes[2].bar(labels, costs, color=colors, width=0.55)
    axes[2].set_ylim(0, max(costs) * 1.25 if max(costs) > 0 else 0.01)
    axes[2].set_title("Total Cost (USD)")
    for idx, val in enumerate(costs):
        axes[2].text(idx, val + max(costs) * 0.03, f"${val:.5f}", ha="center", fontweight="bold")

    fig.suptitle(
        f"NeuroRoute vs Always-Large Benchmark ({summary['total_queries']} Labelled Queries)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def run_evaluation(
    *,
    llm_client: GroqLLMClient | None = None,
    queries_path: Path = EVAL_QUERIES_PATH,
    results_path: Path = EVAL_RESULTS_PATH,
    chart_path: Path = EVAL_CHART_PATH,
    budget: BudgetConfig = BUDGET,
    inter_query_delay_s: float = 2.5,
    rate_limit_cooldown_s: float = 20.0,
    max_queries: int | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run all labelled queries on both NeuroRoute and Always-Large with rate-limit pacing."""
    client = llm_client or GroqLLMClient(max_retries=4, retry_base_delay=2.0)
    pipeline = NeuroRoutePipeline(llm_client=client, budget=budget)
    baseline = AlwaysLargeBaseline(llm_client=client)

    queries = load_eval_queries(queries_path)
    if max_queries is not None:
        queries = queries[:max_queries]

    records: list[dict[str, Any]] = []
    results_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(queries)
    for idx, item in enumerate(queries, start=1):
        nr_res = pipeline.run(item["query"])
        if nr_res.error and "RateLimit" in nr_res.error and rate_limit_cooldown_s > 0:
            time.sleep(rate_limit_cooldown_s)
            nr_res = pipeline.run(item["query"])

        if inter_query_delay_s > 0:
            time.sleep(inter_query_delay_s)

        bl_res = baseline.run(item["query"])
        if bl_res.error and "RateLimit" in bl_res.error and rate_limit_cooldown_s > 0:
            time.sleep(rate_limit_cooldown_s)
            bl_res = baseline.run(item["query"])

        nr_ok, nr_reason = score_prediction(
            nr_res.answer,
            item,
            referred_to_staff=nr_res.referred_to_staff,
            error=nr_res.error,
            budget_exhausted=nr_res.budget_exhausted,
        )
        bl_ok, bl_reason = score_prediction(
            bl_res.answer,
            item,
            referred_to_staff=False,
            error=bl_res.error,
        )

        record = {
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "expect_referral": bool(item.get("expect_referral", False)),
            "neuroroute": {
                "answer": nr_res.answer,
                "correct": nr_ok,
                "score_reason": nr_reason,
                "path_taken": nr_res.path_taken,
                "confidence": nr_res.confidence,
                "escalated": nr_res.escalated,
                "referred_to_staff": nr_res.referred_to_staff,
                "tokens": nr_res.total_tokens,
                "latency_ms": nr_res.total_latency_ms,
                "retry_wait_ms": nr_res.total_retry_wait_ms,
                "cost_usd": nr_res.total_cost_usd,
                "error": nr_res.error,
            },
            "always_large": {
                "answer": bl_res.answer,
                "correct": bl_ok,
                "score_reason": bl_reason,
                "tokens": bl_res.total_tokens,
                "latency_ms": bl_res.total_latency_ms,
                "retry_wait_ms": bl_res.retry_wait_ms,
                "cost_usd": bl_res.total_cost_usd,
                "error": bl_res.error,
            },
        }
        records.append(record)

        # Save incremental progress so long runs never lose data on interruption.
        partial_payload = {"summary": summarize_results(records), "records": records}
        results_path.write_text(json.dumps(partial_payload, indent=2), encoding="utf-8")

        if progress_callback is not None:
            progress_callback(idx, total, record)

        if idx < total and inter_query_delay_s > 0:
            time.sleep(inter_query_delay_s)

    summary = summarize_results(records)
    generate_comparison_chart(summary, chart_path=chart_path)
    final_payload = {"summary": summary, "records": records, "chart_path": str(chart_path)}
    results_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    return final_payload
