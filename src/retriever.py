"""Local policy retriever combining BM25 Okapi and TF-IDF cosine similarity."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import SAMPLE_DOCS_DIR

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "campus", "can", "college",
    "do", "does", "for", "from", "how", "i", "if", "in", "is", "it", "me", "my",
    "of", "on", "or", "student", "students", "the", "to", "university", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


@dataclass
class PolicyChunk:
    """A single section chunk extracted from a sample campus policy document."""

    chunk_id: str
    doc_title: str
    section: str
    text: str
    source_file: str


@dataclass
class RetrievedChunk:
    """A retrieved policy chunk with calibrated relevance score in [0.0, 1.0]."""

    chunk_id: str
    title: str
    section: str
    text: str
    source_file: str
    score: float
    bm25_raw: float
    tfidf_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_policy_chunks(docs_dir: Path = SAMPLE_DOCS_DIR) -> list[PolicyChunk]:
    """Load and section-split all markdown policy documents in docs_dir."""
    chunks: list[PolicyChunk] = []
    if not docs_dir.exists():
        return chunks

    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        doc_title = path.stem
        for line in lines:
            if line.startswith("# "):
                doc_title = line[2:].strip()
                break

        current_section = "Overview"
        current_lines: list[str] = []
        section_idx = 0

        for line in lines:
            if line.startswith("## "):
                body = "\n".join(current_lines).strip()
                if body and len(body) > 40 and "Notice:" not in body:
                    section_idx += 1
                    chunks.append(
                        PolicyChunk(
                            chunk_id=f"{path.stem}#{section_idx}",
                            doc_title=doc_title,
                            section=current_section,
                            text=body,
                            source_file=path.name,
                        )
                    )
                current_section = line[3:].strip()
                current_lines = []
            elif not line.startswith("# ") and not line.startswith("> **Notice:**"):
                current_lines.append(line)

        body = "\n".join(current_lines).strip()
        if body and len(body) > 20:
            section_idx += 1
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{path.stem}#{section_idx}",
                    doc_title=doc_title,
                    section=current_section,
                    text=body,
                    source_file=path.name,
                )
            )

    return chunks


class PolicyRetriever:
    """Hybrid local BM25 + TF-IDF retriever over sample student helpdesk policies."""

    def __init__(
        self,
        docs_dir: Path = SAMPLE_DOCS_DIR,
        chunks: list[PolicyChunk] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.docs_dir = docs_dir
        self.chunks = chunks if chunks is not None else load_policy_chunks(docs_dir)
        self.k1 = k1
        self.b = b

        self._tokenized_docs: list[list[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_counts: list[Counter[str]] = []
        self._avg_dl: float = 1.0
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None

        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        corpus_texts = [f"{c.doc_title} {c.section} {c.text}" for c in self.chunks]
        self._tokenized_docs = [_tokenize(t) for t in corpus_texts]
        self._doc_term_counts = [Counter(toks) for toks in self._tokenized_docs]

        for counts in self._doc_term_counts:
            for term in counts:
                self._doc_freqs[term] += 1

        total_len = sum(len(t) for t in self._tokenized_docs)
        self._avg_dl = max(1.0, total_len / len(self._tokenized_docs))

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        if not query_tokens:
            return 0.0
        n_docs = len(self.chunks)
        doc_len = max(1, len(self._tokenized_docs[doc_idx]))
        counts = self._doc_term_counts[doc_idx]

        score = 0.0
        for term in query_tokens:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = self._doc_freqs.get(term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_dl))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def search(self, query: str, top_k: int = 3, min_score: float = 0.0) -> list[RetrievedChunk]:
        """Return top-k matching policy chunks sorted by calibrated hybrid score."""
        if not self.chunks or not query.strip():
            return []

        q_tokens = _tokenize(query)
        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            tfidf_sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        else:
            tfidf_sims = [0.0] * len(self.chunks)

        scored: list[RetrievedChunk] = []
        unique_q = set(q_tokens)
        for idx, chunk in enumerate(self.chunks):
            bm25_raw = self._bm25_score(q_tokens, idx)
            bm25_norm = bm25_raw / (bm25_raw + 3.0) if bm25_raw > 0 else 0.0
            tfidf_raw = float(tfidf_sims[idx])
            hybrid = min(1.0, 0.65 * bm25_norm + 0.35 * tfidf_raw)
            if len(unique_q) >= 2:
                matched = sum(1 for t in unique_q if self._doc_term_counts[idx].get(t, 0) > 0)
                coverage = matched / len(unique_q)
                hybrid *= (0.25 + 0.75 * coverage)
            hybrid = round(hybrid, 4)

            if hybrid >= min_score:
                scored.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        title=f"{chunk.doc_title} — {chunk.section}",
                        section=chunk.section,
                        text=chunk.text,
                        source_file=chunk.source_file,
                        score=hybrid,
                        bm25_raw=round(bm25_raw, 4),
                        tfidf_score=round(tfidf_raw, 4),
                    )
                )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


def make_retrieve_handler(retriever: PolicyRetriever, top_k: int = 3):
    """Create a GraphExecutor tool handler for the 'retrieve' node."""

    def _handle(context: dict[str, Any]) -> dict[str, Any]:
        query = context["query"]
        hits = retriever.search(query, top_k=top_k, min_score=0.08)
        context["retrieval_docs"] = [h.to_dict() for h in hits]
        top_score = hits[0].score if hits else 0.0
        context["retrieval_score"] = top_score
        titles = ", ".join(f"{h.section} ({h.score:.2f})" for h in hits) or "none"
        return {
            "component": "bm25_tfidf_retriever",
            "summary": f"Retrieved {len(hits)} chunks (top={top_score:.2f}): {titles}",
        }

    return _handle
