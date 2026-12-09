"""
sentiment.py
------------
Sentiment analysis for incoming support tickets.

Uses HuggingFace `distilbert-base-uncased-finetuned-sst-2-english` loaded
lazily on first call (preventing heavy downloads at import time), with an
instantaneous lexicon-based fallback when `transformers` is unavailable or
offline.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)

_POSITIVE_WORDS = {
    "thanks", "thank", "great", "awesome", "perfect", "love", "helpful",
    "resolved", "appreciate", "excellent", "good", "happy", "smooth",
}
_NEGATIVE_WORDS = {
    "crash", "crashes", "crashing", "error", "failed", "failing", "broken",
    "charged", "refund", "locked", "suspended", "freeze", "freezes", "slow",
    "angry", "frustrated", "terrible", "worst", "unacceptable", "problem",
    "issue", "bug", "unable", "cannot", "can't", "corrupted", "declined",
    "timeout", "wrong", "unauthorized", "disappointed",
}


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        from transformers import pipeline

        return pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
    except Exception as exc:
        logger.info("Transformer sentiment model unavailable (%s); using lexicon fallback.", exc)
        return None


def _lexicon_sentiment(text: str) -> dict:
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    pos = len(tokens & _POSITIVE_WORDS)
    neg = len(tokens & _NEGATIVE_WORDS)

    if neg > pos:
        confidence = min(0.65 + 0.08 * neg, 0.95)
        return {"sentiment": "Negative", "confidence": round(confidence, 3)}
    if pos > neg:
        confidence = min(0.65 + 0.08 * pos, 0.95)
        return {"sentiment": "Positive", "confidence": round(confidence, 3)}
    return {"sentiment": "Neutral", "confidence": 0.6}


def analyze_sentiment(text: str, use_transformer: bool = True) -> dict:
    """Return `{'sentiment': 'Positive'|'Negative'|'Neutral', 'confidence': float}`."""
    if not text or not text.strip():
        return {"sentiment": "Neutral", "confidence": 0.5}

    if use_transformer:
        clf = _load_pipeline()
        if clf is not None:
            try:
                result = clf(text, truncation=True, max_length=512)[0]
                label = result["label"].upper()
                confidence = round(float(result["score"]), 3)
                sentiment = "Positive" if label == "POSITIVE" else "Negative"
                return {"sentiment": sentiment, "confidence": confidence}
            except Exception as exc:
                logger.warning("Sentiment inference failed (%s); falling back to lexicon.", exc)

    return _lexicon_sentiment(text)
