"""SQLite-backed query adaptation engine.

Learns from past failures, negative user feedback, and staff referrals so
similar future queries escalate sooner (routing straight to the large model
with a stricter confidence threshold).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.storage import QueryStorage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


@dataclass
class AdaptationHint:
    """Guidance produced by comparing a new query against past failure records."""

    escalate_sooner: bool = False
    force_large: bool = False
    confidence_threshold_boost: float = 0.0
    matched_log_id: int | None = None
    matched_query: str | None = None
    similarity: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptationEngine:
    """Finds similar prior failure/escalation cases in SQLite to adapt routing."""

    def __init__(self, storage: QueryStorage, similarity_threshold: float = 0.42) -> None:
        self.storage = storage
        self.similarity_threshold = similarity_threshold

    def check_query(self, query: str) -> AdaptationHint:
        """Compare query against logged failure cases; return escalation hint if similar."""
        failures = self.storage.get_failure_cases(limit=200)
        if not failures or not query.strip():
            return AdaptationHint()

        # Prioritize explicit negative feedback, errors, and staff referrals over routine escalations.
        candidate_texts = [f["query"] for f in failures]
        q_toks = _tokens(query)

        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            matrix = vectorizer.fit_transform([query] + candidate_texts)
            tfidf_sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        except ValueError:
            tfidf_sims = [0.0] * len(failures)

        best_idx = -1
        best_score = 0.0
        for idx, row in enumerate(failures):
            cand_toks = _tokens(row["query"])
            union = q_toks | cand_toks
            jaccard = (len(q_toks & cand_toks) / len(union)) if union else 0.0
            blended = 0.6 * float(tfidf_sims[idx]) + 0.4 * jaccard

            # Slight priority boost if user explicitly gave thumbs-down (-1)
            if row.get("feedback") == -1:
                blended = min(1.0, blended * 1.15)

            if blended > best_score:
                best_score = blended
                best_idx = idx

        if best_idx >= 0 and best_score >= self.similarity_threshold:
            matched = failures[best_idx]
            flags: list[str] = []
            if matched.get("feedback") == -1:
                flags.append("negative feedback")
            if matched.get("referred_to_staff"):
                flags.append("staff referral")
            if matched.get("error"):
                flags.append("upstream error")
            if matched.get("escalated"):
                flags.append("prior escalation")
            flag_desc = ", ".join(flags) or "prior issue"

            return AdaptationHint(
                escalate_sooner=True,
                force_large=True,
                confidence_threshold_boost=0.06,
                matched_log_id=int(matched["id"]),
                matched_query=str(matched["query"]),
                similarity=round(best_score, 4),
                reason=(
                    f"Matched past case #{matched['id']} ({flag_desc}, sim={best_score:.2f}); "
                    "routing directly to large model with stricter confidence threshold."
                ),
            )

        return AdaptationHint(similarity=round(best_score, 4))
