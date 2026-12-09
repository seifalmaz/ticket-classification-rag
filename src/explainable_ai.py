"""
explainable_ai.py
-----------------
Provides human-readable explanations for RAG ticket classifications:
- Keyphrase extraction (KeyBERT reusing the shared SentenceTransformer model,
  with a lightweight stopword-filtered keyword fallback when KeyBERT is absent).
- Nearest-neighbor category agreement and average retrieval similarity.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Optional

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "my", "your", "our", "their", "this", "that", "these", "those", "it", "its",
    "i", "me", "we", "you", "they", "please", "help", "can", "not", "very", "just",
}


class ExplainableAI:
    """Generates keyword and retrieval-evidence explanations for predictions."""

    def __init__(self, embedding_model: Any = None, enable_keybert: bool = True):
        self._embedding_model = embedding_model
        self._enable_keybert = enable_keybert
        self._kw_model: Optional[Any] = None
        self._kw_initialized = False

    def _get_keybert(self):
        if not self._enable_keybert:
            return None
        if self._kw_initialized:
            return self._kw_model

        self._kw_initialized = True
        try:
            from keybert import KeyBERT

            if self._embedding_model is not None:
                self._kw_model = KeyBERT(model=self._embedding_model)
            else:
                from sentence_transformers import SentenceTransformer

                self._kw_model = KeyBERT(
                    model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                )
        except Exception as exc:
            logger.info("KeyBERT unavailable (%s); using lightweight keyword extractor.", exc)
            self._kw_model = None

        return self._kw_model

    @staticmethod
    def _fallback_keywords(ticket_text: str, top_n: int = 5) -> list[dict[str, Any]]:
        tokens = [
            tok
            for tok in re.findall(r"[a-zA-Z0-9]+", ticket_text.lower())
            if len(tok) > 2 and tok not in _STOPWORDS
        ]
        if not tokens:
            return []

        counts = Counter(tokens)
        total = max(sum(counts.values()), 1)
        ranked = counts.most_common(top_n)
        return [
            {"keyword": kw, "score": round(min(0.45 + (cnt / total) * 0.55, 0.99), 3)}
            for kw, cnt in ranked
        ]

    def _extract_keywords(self, ticket_text: str, top_n: int = 5) -> list[dict[str, Any]]:
        kw_model = self._get_keybert()
        if kw_model is not None:
            try:
                keywords = kw_model.extract_keywords(
                    ticket_text,
                    keyphrase_ngram_range=(1, 2),
                    stop_words="english",
                    top_n=top_n,
                )
                if keywords:
                    return [
                        {"keyword": kw, "score": round(float(score), 3)}
                        for kw, score in keywords
                    ]
            except Exception as exc:
                logger.warning("KeyBERT extraction failed (%s); using fallback.", exc)

        return self._fallback_keywords(ticket_text, top_n=top_n)

    def explain(self, ticket_text: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        """Produce structured explainability metrics for a classified ticket."""
        keyword_scores = self._extract_keywords(ticket_text)

        reasons = [
            f"Similar to previous '{item['category']}' ticket "
            f"(similarity: {item['similarity']:.1%})"
            for item in evidence[:3]
        ]

        if evidence:
            categories = [e["category"] for e in evidence]
            dominant = Counter(categories).most_common(1)[0][0]
            avg_sim = sum(float(e["similarity"]) for e in evidence) / len(evidence)
            agreement = categories.count(dominant)
        else:
            dominant = "Unknown"
            avg_sim = 0.0
            agreement = 0

        return {
            "keywords": keyword_scores,
            "reasons": reasons,
            "dominant_category": dominant,
            "average_similarity": round(avg_sim * 100, 1),
            "agreement": agreement,
            "total_neighbors": len(evidence),
        }
