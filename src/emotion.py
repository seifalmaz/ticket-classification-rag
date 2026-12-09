"""
emotion.py
----------
Emotion detection for incoming support tickets.

Uses HuggingFace `j-hartmann/emotion-english-distilroberta-base` loaded lazily
on first call, with a fast keyword-based fallback when `transformers` is
unavailable or offline.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)

_EMOTION_LEXICON = {
    "anger": {"angry", "furious", "unacceptable", "ridiculous", "worst", "charged", "twice", "refund", "frustrated"},
    "fear": {"hacked", "breach", "unauthorized", "someone", "stolen", "security", "suspended", "locked"},
    "sadness": {"disappointed", "unfortunately", "sorry", "lost", "unable", "cannot", "can't"},
    "joy": {"thanks", "thank", "great", "awesome", "love", "appreciate", "happy"},
    "surprise": {"unexpected", "suddenly", "weird", "strange", "higher"},
}


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        from transformers import pipeline

        return pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
        )
    except Exception as exc:
        logger.info("Transformer emotion model unavailable (%s); using lexicon fallback.", exc)
        return None


def _lexicon_emotion(text: str) -> dict:
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    best_emotion = "neutral"
    best_hits = 0

    for emotion, keywords in _EMOTION_LEXICON.items():
        hits = len(tokens & keywords)
        if hits > best_hits:
            best_hits = hits
            best_emotion = emotion

    confidence = min(0.55 + 0.12 * best_hits, 0.92) if best_hits > 0 else 0.6
    return {"emotion": best_emotion, "confidence": round(confidence, 3)}


def detect_emotion(text: str, use_transformer: bool = True) -> dict:
    """Return `{'emotion': str, 'confidence': float}`."""
    if not text or not text.strip():
        return {"emotion": "neutral", "confidence": 0.5}

    if use_transformer:
        clf = _load_pipeline()
        if clf is not None:
            try:
                raw = clf(text, truncation=True, max_length=512)
                top = raw[0][0] if isinstance(raw[0], list) else raw[0]
                return {
                    "emotion": str(top["label"]),
                    "confidence": round(float(top["score"]), 3),
                }
            except Exception as exc:
                logger.warning("Emotion inference failed (%s); falling back to lexicon.", exc)

    return _lexicon_emotion(text)
