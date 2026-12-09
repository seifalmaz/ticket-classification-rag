"""
gemini_ai.py
------------
Google Gemini integration for root-cause investigation and interactive
ticket Q&A.

The Gemini client is initialized lazily so the application starts cleanly
even when `GEMINI_API_KEY` is not configured or `google-genai` is not installed.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from .env import load_env

load_env()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def is_gemini_configured() -> bool:
    """Return True if a GEMINI_API_KEY is present in the environment."""
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


@lru_cache(maxsize=1)
def _get_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai

        return genai.Client(api_key=api_key)
    except Exception:
        return None


def chat_with_ai(prompt: str, model: Optional[str] = None) -> dict:
    """Send a prompt to Gemini and return `{'success': bool, 'text': str}`."""
    client = _get_client()
    if client is None:
        return {
            "success": False,
            "text": "GEMINI_API_KEY is not configured. Add it to your .env file to enable Gemini AI features.",
        }

    try:
        response = client.models.generate_content(
            model=model or DEFAULT_GEMINI_MODEL,
            contents=prompt,
        )
        return {
            "success": True,
            "text": (response.text or "").strip(),
        }
    except Exception as exc:
        return {
            "success": False,
            "text": f"Gemini Error: {exc}",
        }


def generate_ai_investigation(ticket: str, category: str, department: str) -> dict:
    """Generate a structured IT root-cause investigation and customer reply."""
    prompt = f"""
You are an expert IT Support Engineer.

A customer submitted this support ticket.

Ticket:
{ticket}

Predicted Category:
{category}

Assigned Department:
{department}

Analyze the issue and return ONLY using this format:

**Possible Root Cause:**
...

**Recommended Resolution:**
- ...
- ...
- ...

**Professional Reply:**
...
"""
    return chat_with_ai(prompt)
