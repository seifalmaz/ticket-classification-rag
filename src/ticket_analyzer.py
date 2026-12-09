"""
ticket_analyzer.py
------------------
Fast, deterministic text analysis helpers for extractive summarization
and urgency detection on incoming support tickets.
"""

from __future__ import annotations

import re


class TicketAnalyzer:
    """Lightweight rule-based ticket summarizer and urgency classifier."""

    _CRITICAL_PATTERNS = (
        r"\bproduction\b",
        r"\bsystem\s+down\b",
        r"\bserver\s+down\b",
        r"\bcritical\b",
        r"\bimmediately\b",
        r"\boutage\b",
        r"\bsecurity\s+breach\b",
        r"\bunauthorized\b",
        r"\bhacked\b",
    )
    _HIGH_PATTERNS = (
        r"\burgent\b",
        r"\basap\b",
        r"\btoday\b",
        r"\bblocked\b",
        r"\bcannot\s+log\s*in\b",
        r"\bcan't\s+log\s*in\b",
        r"\bcharged\s+twice\b",
        r"\bdouble\s+charged\b",
        r"\bcrashing\b",
        r"\b500\s+server\s+error\b",
    )
    _MEDIUM_PATTERNS = (
        r"\bsoon\b",
        r"\bplease\b",
        r"\bslow\b",
        r"\brefund\b",
        r"\btimeout\b",
    )

    def summarize(self, text: str, max_words: int = 25) -> str:
        """Return a concise extractive summary (first sentence, capped at `max_words`)."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if not cleaned:
            return ""

        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        first_sentence = sentences[0].strip() if sentences else cleaned
        words = first_sentence.split()
        if len(words) > max_words:
            return " ".join(words[:max_words]) + "..."
        return first_sentence

    def detect_urgency(self, text: str) -> str:
        """Classify ticket urgency into Critical, High, Medium, or Low."""
        lowered = (text or "").lower()

        if any(re.search(pattern, lowered) for pattern in self._CRITICAL_PATTERNS):
            return "Critical"
        if any(re.search(pattern, lowered) for pattern in self._HIGH_PATTERNS):
            return "High"
        if any(re.search(pattern, lowered) for pattern in self._MEDIUM_PATTERNS):
            return "Medium"
        return "Low"
