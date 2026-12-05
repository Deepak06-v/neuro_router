"""SQLite logging and feedback persistence for NeuroRoute."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH
from src.schemas import ExecutionResult


class QueryStorage:
    """Persists every query's routing path, telemetry, and user feedback in SQLite."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    complexity TEXT NOT NULL,
                    risk TEXT NOT NULL,
                    needs_retrieval INTEGER NOT NULL,
                    needs_calculator INTEGER NOT NULL,
                    estimator_source TEXT NOT NULL,
                    estimator_reason TEXT NOT NULL,
                    planned_dag TEXT NOT NULL,
                    path_taken TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    total_prompt_tokens INTEGER NOT NULL,
                    total_completion_tokens INTEGER NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    total_retry_wait_ms REAL NOT NULL DEFAULT 0.0,
                    total_cost_usd REAL NOT NULL,
                    confidence REAL,
                    confidence_breakdown TEXT NOT NULL,
                    escalated INTEGER NOT NULL,
                    referred_to_staff INTEGER NOT NULL,
                    budget_exhausted INTEGER NOT NULL,
                    steps_json TEXT NOT NULL,
                    error TEXT,
                    feedback INTEGER,
                    feedback_note TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs(created_at DESC)"
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(query_logs)").fetchall()
            }
            if "total_retry_wait_ms" not in cols:
                conn.execute(
                    "ALTER TABLE query_logs ADD COLUMN total_retry_wait_ms REAL NOT NULL DEFAULT 0.0"
                )
            conn.commit()

    def log_result(self, result: ExecutionResult) -> int:
        """Insert an ExecutionResult row and return its new record ID."""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        est = result.estimate
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_logs (
                    created_at, query, answer, complexity, risk,
                    needs_retrieval, needs_calculator, estimator_source, estimator_reason,
                    planned_dag, path_taken, total_tokens, total_prompt_tokens,
                    total_completion_tokens, total_latency_ms, total_retry_wait_ms, total_cost_usd,
                    confidence, confidence_breakdown, escalated, referred_to_staff,
                    budget_exhausted, steps_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    result.query,
                    result.answer,
                    est.complexity,
                    est.risk,
                    int(est.needs_retrieval),
                    int(est.needs_calculator),
                    est.source,
                    est.reason,
                    json.dumps(result.graph.to_dict()),
                    json.dumps(result.path_taken),
                    int(result.total_tokens),
                    int(result.total_prompt_tokens),
                    int(result.total_completion_tokens),
                    float(result.total_latency_ms),
                    float(result.total_retry_wait_ms),
                    float(result.total_cost_usd),
                    result.confidence,
                    json.dumps(result.confidence_breakdown),
                    int(result.escalated),
                    int(result.referred_to_staff),
                    int(result.budget_exhausted),
                    json.dumps([s.to_dict() for s in result.steps]),
                    result.error,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_feedback(self, log_id: int, rating: int, note: str = "") -> None:
        """Store user feedback (+1 helpful, -1 unhelpful/failed) for a logged query."""
        if rating not in (-1, 0, 1):
            raise ValueError("Feedback rating must be -1, 0, or 1.")
        with self._connect() as conn:
            conn.execute(
                "UPDATE query_logs SET feedback = ?, feedback_note = ? WHERE id = ?",
                (rating, note.strip(), log_id),
            )
            conn.commit()

    def get_recent_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent query log rows with JSON fields parsed."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

        parsed: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["needs_retrieval"] = bool(item["needs_retrieval"])
            item["needs_calculator"] = bool(item["needs_calculator"])
            item["escalated"] = bool(item["escalated"])
            item["referred_to_staff"] = bool(item["referred_to_staff"])
            item["budget_exhausted"] = bool(item["budget_exhausted"])
            item["planned_dag"] = json.loads(item["planned_dag"])
            item["path_taken"] = json.loads(item["path_taken"])
            item["confidence_breakdown"] = json.loads(item["confidence_breakdown"])
            item["steps"] = json.loads(item["steps_json"])
            parsed.append(item)
        return parsed

    def get_summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate dashboard KPIs across all logged queries."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(total_cost_usd), 0.0) AS avg_cost_usd,
                    COALESCE(SUM(total_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(total_tokens), 0.0) AS avg_tokens,
                    COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                    COALESCE(SUM(escalated), 0) AS escalated_count,
                    COALESCE(SUM(referred_to_staff), 0) AS staff_referral_count,
                    SUM(CASE WHEN feedback = 1 THEN 1 ELSE 0 END) AS positive_feedback,
                    SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END) AS negative_feedback
                FROM query_logs
                """
            ).fetchone()
        return dict(row) if row else {}

    def get_failure_cases(self, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch past queries with negative feedback, staff referral, escalation, or errors."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, query, complexity, risk, escalated,
                       referred_to_staff, confidence, error, feedback, feedback_note
                FROM query_logs
                WHERE feedback = -1 OR referred_to_staff = 1 OR error IS NOT NULL OR escalated = 1
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
