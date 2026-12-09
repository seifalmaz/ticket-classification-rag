"""
rag_classifier.py
-----------------
Core Retrieval-Augmented Generation (RAG) pipeline for support ticket triage:

    new ticket -> embed -> retrieve top-k similar historical tickets (FAISS)
               -> check human-in-the-loop administrator feedback (with cached vectors)
               -> classify using either:
                    (a) an LLM (OpenAI gpt-4o-mini) reasoning over retrieved context, or
                    (b) similarity-weighted voting over retrieved neighbors (100% offline)
               -> enrich with explainable AI, sentiment, emotion, urgency, SLA & reply

Note: `classify()` is pure inference (no database write side-effects). Employee
workload assignment is performed explicitly by the caller when persisting a ticket.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from typing import Any, Optional, Sequence

import numpy as np

from .database import get_feedback_tickets
from .embedder import SentenceTransformerEmbedder, get_embedder
from .emotion import detect_emotion
from .env import load_env
from .explainable_ai import ExplainableAI
from .sentiment import analyze_sentiment
from .ticket_analyzer import TicketAnalyzer
from .vector_store import TicketVectorStore

load_env()

logger = logging.getLogger(__name__)

# Single source of truth for category routing, SLAs, playbooks, and auto-replies.
CATEGORY_CONFIG: dict[str, dict[str, Any]] = {
    "Billing": {
        "department": "Finance",
        "priority": "High",
        "eta": "24 Hours",
        "solutions": [
            "Verify payment history and invoice breakdown.",
            "Check for duplicate or failed transactions.",
            "Process refund or billing adjustment if verified.",
            "Notify customer with updated receipt.",
        ],
        "reply": "Your billing inquiry has been received and routed to our Finance team for review.",
    },
    "Technical Support": {
        "department": "Technical Support",
        "priority": "High",
        "eta": "2 Hours",
        "solutions": [
            "Reproduce the issue and inspect application/server logs.",
            "Verify the user is on the latest client version.",
            "Restart affected services or clear cached state.",
            "Escalate to engineering if the error persists.",
        ],
        "reply": "Our Technical Support team is actively investigating the issue you reported.",
    },
    "Account Access": {
        "department": "Account",
        "priority": "Medium",
        "eta": "4 Hours",
        "solutions": [
            "Verify account ownership and recent login attempts.",
            "Send a fresh password reset or 2FA recovery link.",
            "Unlock or reactivate the account once verified.",
        ],
        "reply": "Our Account team is reviewing your request and will help restore access shortly.",
    },
    "Account Management": {
        "department": "Account",
        "priority": "Medium",
        "eta": "4 Hours",
        "solutions": [
            "Verify account ownership.",
            "Review and apply the requested account changes.",
            "Confirm completion with the customer.",
        ],
        "reply": "We have received your account management request and are processing it now.",
    },
    "Feature Request": {
        "department": "Product Team",
        "priority": "Low",
        "eta": "7 Days",
        "solutions": [
            "Log the customer's feature request with use-case context.",
            "Check existing product roadmap for matching initiatives.",
            "Forward to the Product Team backlog and acknowledge receipt.",
        ],
        "reply": "Thank you for your suggestion! We have shared your feature request with our Product Team.",
    },
    "Refund request": {
        "department": "Finance",
        "priority": "Medium",
        "eta": "24 Hours",
        "solutions": [
            "Verify refund eligibility against billing policy.",
            "Confirm original payment method and amount.",
            "Initiate refund and notify the customer.",
        ],
        "reply": "Your refund request has been received and is currently under review by Finance.",
    },
    "Cancellation request": {
        "department": "Support",
        "priority": "Low",
        "eta": "24 Hours",
        "solutions": [
            "Verify active subscription status and billing cycle.",
            "Process cancellation and confirm end-of-access date.",
        ],
        "reply": "Your cancellation request has been received and is being processed.",
    },
    "Product inquiry": {
        "department": "Support",
        "priority": "Low",
        "eta": "48 Hours",
        "solutions": [
            "Review customer's product question.",
            "Share relevant documentation and feature comparison.",
        ],
        "reply": "Thank you for contacting us regarding our product. Our team will follow up shortly.",
    },
    "General Inquiry": {
        "department": "Support",
        "priority": "Low",
        "eta": "48 Hours",
        "solutions": [
            "Review the customer's question.",
            "Provide accurate policy or documentation links.",
            "Follow up to confirm the inquiry is resolved.",
        ],
        "reply": "Thank you for contacting support. We will respond to your inquiry shortly.",
    },
}

DEFAULT_CATEGORY_META: dict[str, Any] = {
    "department": "Support",
    "priority": "Medium",
    "eta": "24 Hours",
    "solutions": ["Review ticket details and follow up with the customer."],
    "reply": "Thank you for contacting us. Our support team will get back to you shortly.",
}

# Backwards-compatible mapping exports
CATEGORY_TO_DEPARTMENT = {k: v["department"] for k, v in CATEGORY_CONFIG.items()}
CATEGORY_PRIORITY = {k: v["priority"] for k, v in CATEGORY_CONFIG.items()}
CATEGORY_ETA = {k: v["eta"] for k, v in CATEGORY_CONFIG.items()}
CATEGORY_SOLUTIONS = {k: v["solutions"] for k, v in CATEGORY_CONFIG.items()}
CATEGORY_REPLY = {k: v["reply"] for k, v in CATEGORY_CONFIG.items()}


def _strip_json_fences(raw: str) -> str:
    """Remove optional ```json ... ``` markdown wrappers returned by LLMs."""
    cleaned = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    return match.group(1).strip() if match else cleaned


class RAGTicketClassifier:
    """End-to-end RAG classifier with offline voting, LLM reasoning, and HITL feedback."""

    def __init__(
        self,
        embedder_backend: str = "tfidf",
        top_k: int = 5,
        use_llm: Optional[bool] = None,
        enable_nlp_models: bool = True,
        historical_threshold: float = 0.60,
        feedback_threshold: float = 0.85,
    ):
        self.embedder_backend = embedder_backend.lower().strip()
        self.embedder = get_embedder(self.embedder_backend)
        self.top_k = top_k
        self.historical_threshold = historical_threshold
        self.feedback_threshold = feedback_threshold
        self.enable_nlp_models = enable_nlp_models
        self.store: Optional[TicketVectorStore] = None
        self.categories: list[str] = []
        self.analyzer = TicketAnalyzer()

        # Reuse the SentenceTransformer model in ExplainableAI to avoid loading a duplicate copy
        shared_model = (
            self.embedder.model
            if isinstance(self.embedder, SentenceTransformerEmbedder)
            else None
        )
        self.explainer = ExplainableAI(
            embedding_model=shared_model,
            enable_keybert=enable_nlp_models,
        )

        # Cached feedback embeddings (recomputed only when feedback entries change)
        self._feedback_cache_key: Optional[tuple[str, ...]] = None
        self._feedback_cache_items: list[dict[str, str]] = []
        self._feedback_cache_vectors: Optional[np.ndarray] = None

        if use_llm is None:
            use_llm = bool(os.getenv("OPENAI_API_KEY", "").strip())
        self.use_llm = bool(use_llm)
        self.client = None

        if self.use_llm:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if api_key:
                from openai import OpenAI

                self.client = OpenAI(api_key=api_key)
            else:
                logger.warning("use_llm=True requested without OPENAI_API_KEY; falling back to offline voting.")
                self.use_llm = False

    # ------------------------------------------------------------------ #
    # Index building & persistence
    # ------------------------------------------------------------------ #
    def build_index(
        self,
        texts: Sequence[str],
        categories: Sequence[str],
        ticket_ids: Optional[Sequence[Any]] = None,
    ) -> None:
        """Fit the embedder on historical tickets and populate the vector store."""
        if len(texts) != len(categories):
            raise ValueError("`texts` and `categories` must have the same length.")
        if not texts:
            raise ValueError("Cannot build an index from an empty dataset.")

        if ticket_ids is None:
            ticket_ids = list(range(len(texts)))

        self.categories = sorted(set(categories))
        vectors = self.embedder.fit_transform(list(texts))
        self.store = TicketVectorStore(dim=vectors.shape[1])

        metadata = [
            {"id": tid, "text": t, "category": c}
            for tid, t, c in zip(ticket_ids, texts, categories)
        ]
        self.store.add(vectors, metadata)
        self._invalidate_feedback_cache()

    def save(self, dir_path: str) -> None:
        if self.store is None:
            raise RuntimeError("No index built to save. Call build_index() first.")
        os.makedirs(dir_path, exist_ok=True)
        self.embedder.save(os.path.join(dir_path, "embedder.pkl"))
        self.store.save(
            os.path.join(dir_path, "index.faiss"),
            os.path.join(dir_path, "metadata.pkl"),
        )

    def load(self, dir_path: str, embedder_backend: Optional[str] = None) -> "RAGTicketClassifier":
        backend = (embedder_backend or self.embedder_backend).lower().strip()
        if backend != self.embedder_backend:
            self.embedder_backend = backend
            self.embedder = get_embedder(backend)
            shared_model = (
                self.embedder.model
                if isinstance(self.embedder, SentenceTransformerEmbedder)
                else None
            )
            self.explainer = ExplainableAI(
                embedding_model=shared_model,
                enable_keybert=self.enable_nlp_models,
            )

        embedder_path = os.path.join(dir_path, "embedder.pkl")
        if os.path.exists(embedder_path) or backend == "tfidf":
            self.embedder.load(embedder_path)

        self.store = TicketVectorStore.load(
            os.path.join(dir_path, "index.faiss"),
            os.path.join(dir_path, "metadata.pkl"),
        )
        self.categories = sorted({m["category"] for m in self.store.metadata})
        self._invalidate_feedback_cache()
        return self

    # ------------------------------------------------------------------ #
    # Retrieval & cached Human-in-the-Loop feedback
    # ------------------------------------------------------------------ #
    def retrieve(self, ticket_text: str) -> list[tuple[dict[str, Any], float]]:
        if self.store is None:
            raise RuntimeError("Vector store is not initialized. Call build_index() or load().")
        query_vector = self.embedder.transform([ticket_text])
        return self.store.search(query_vector, top_k=self.top_k)

    def _invalidate_feedback_cache(self) -> None:
        self._feedback_cache_key = None
        self._feedback_cache_items = []
        self._feedback_cache_vectors = None

    def search_feedback(self, ticket_text: str) -> Optional[dict[str, Any]]:
        """Find a matching administrator feedback correction using cached cosine vectors."""
        feedbacks = get_feedback_tickets()
        if not feedbacks:
            return None

        cache_key = tuple(f["ticket"] for f in feedbacks)
        if cache_key != self._feedback_cache_key:
            raw_vectors = self.embedder.transform(list(cache_key))
            self._feedback_cache_vectors = TicketVectorStore._normalize(raw_vectors)
            self._feedback_cache_items = feedbacks
            self._feedback_cache_key = cache_key

        query_vec = TicketVectorStore._normalize(self.embedder.transform([ticket_text]))[0]
        similarities = self._feedback_cache_vectors @ query_vec

        best_index = int(np.argmax(similarities))
        best_score = float(similarities[best_index])
        if best_score < self.feedback_threshold:
            return None

        best_feedback = dict(self._feedback_cache_items[best_index])
        best_feedback["similarity"] = best_score
        return best_feedback

    # ------------------------------------------------------------------ #
    # Classification
    # ------------------------------------------------------------------ #
    @staticmethod
    def _category_meta(category: str) -> dict[str, Any]:
        return CATEGORY_CONFIG.get(category, DEFAULT_CATEGORY_META)

    def classify(
        self,
        ticket_text: str,
        use_feedback: bool = True,
        include_enrichment: bool = True,
    ) -> dict[str, Any]:
        """Classify a single ticket and return structured prediction + explainability."""
        retrieved = self.retrieve(ticket_text)
        if not retrieved:
            return {"category": "Uncategorized", "confidence": 0.0, "evidence": []}

        top_meta, top_similarity = retrieved[0]
        similarity = float(top_similarity)
        historical_match = similarity >= self.historical_threshold

        feedback_match = self.search_feedback(ticket_text) if use_feedback else None

        if feedback_match is not None:
            corrected = feedback_match["corrected"]
            meta = self._category_meta(corrected)
            result: dict[str, Any] = {
                "category": corrected,
                "confidence": feedback_match["similarity"],
                "priority": meta["priority"],
                "department": meta["department"],
                "resolution_time": meta["eta"],
                "reason": "Learned from previous administrator feedback.",
                "solution": list(meta["solutions"]),
                "method": "human_feedback",
                "used_feedback": True,
                "feedback_similarity": round(feedback_match["similarity"] * 100, 2),
                "feedback_ticket": feedback_match["ticket"],
                "feedback_original": feedback_match["predicted"],
                "feedback_corrected": corrected,
            }
        else:
            if self.use_llm and self.client is not None:
                result = self._classify_with_llm(ticket_text, retrieved)
            else:
                result = self._classify_with_voting(retrieved)
            result["used_feedback"] = False

        cat_meta = self._category_meta(result["category"])
        result.setdefault("priority", cat_meta["priority"])
        result.setdefault("department", cat_meta["department"])
        result.setdefault("resolution_time", cat_meta["eta"])
        result.setdefault("reason", "")
        result.setdefault("solution", list(cat_meta["solutions"]))

        result["confidence"] = round(max(0.0, min(float(result["confidence"]), 1.0)), 3)
        result["evidence"] = [
            {
                "text": m["text"],
                "category": m["category"],
                "similarity": round(float(s), 3),
            }
            for m, s in retrieved
        ]

        # Historical duplicate/reference match
        result["historical_found"] = historical_match
        result["historical_ticket"] = top_meta["text"] if historical_match else None
        result["historical_category"] = top_meta["category"] if historical_match else None
        result["similarity_score"] = round(similarity * 100, 2) if historical_match else 0.0

        result["reply"] = cat_meta["reply"]

        if include_enrichment:
            result["summary"] = self.analyzer.summarize(ticket_text)
            result["urgency"] = self.analyzer.detect_urgency(ticket_text)
            result["explanation"] = self.explainer.explain(ticket_text, result["evidence"])

            sent = analyze_sentiment(ticket_text, use_transformer=self.enable_nlp_models)
            result["sentiment"] = sent["sentiment"]
            result["sentiment_confidence"] = sent["confidence"]

            emotion = detect_emotion(ticket_text, use_transformer=self.enable_nlp_models)
            result["emotion"] = emotion["emotion"]
            result["emotion_confidence"] = emotion["confidence"]

        return result

    def classify_batch(
        self,
        tickets: Sequence[str],
        use_feedback: bool = True,
        include_enrichment: bool = False,
    ) -> list[dict[str, Any]]:
        """Classify a batch of tickets cleanly."""
        return [
            self.classify(t, use_feedback=use_feedback, include_enrichment=include_enrichment)
            for t in tickets
        ]

    def _classify_with_voting(self, retrieved: list[tuple[dict[str, Any], float]]) -> dict[str, Any]:
        """Offline classifier using similarity-weighted voting over retrieved neighbors."""
        scores: dict[str, float] = defaultdict(float)
        for metadata, similarity in retrieved:
            scores[metadata["category"]] += max(float(similarity), 0.0)

        best_category = max(scores, key=scores.get)
        total_weight = sum(scores.values())

        winning_sims = [
            float(sim) for meta, sim in retrieved if meta["category"] == best_category
        ]
        avg_sim = sum(winning_sims) / len(winning_sims) if winning_sims else 0.0
        vote_share = (scores[best_category] / total_weight) if total_weight > 0 else 0.0
        # Blend retrieval similarity and vote consensus for well-calibrated confidence
        confidence = round(0.6 * avg_sim + 0.4 * vote_share, 3)

        meta = self._category_meta(best_category)
        return {
            "category": best_category,
            "priority": meta["priority"],
            "department": meta["department"],
            "resolution_time": meta["eta"],
            "confidence": confidence,
            "reason": (
                f"Predicted via similarity-weighted RAG voting "
                f"({len(winning_sims)}/{len(retrieved)} top neighbors matched '{best_category}')."
            ),
            "solution": list(meta["solutions"]),
            "method": "rag_similarity_voting",
        }

    def _classify_with_llm(
        self, ticket_text: str, retrieved: list[tuple[dict[str, Any], float]]
    ) -> dict[str, Any]:
        """Classify a ticket using OpenAI gpt-4o-mini grounded in retrieved RAG context."""
        context_lines = [
            f"{i}. Category: {metadata['category']} (similarity={similarity:.2f})\n   Ticket: {metadata['text']}"
            for i, (metadata, similarity) in enumerate(retrieved, start=1)
        ]
        context = "\n\n".join(context_lines)

        prompt = f"""
You are an AI Service Desk Assistant.

Available Categories:
{", ".join(self.categories)}

Retrieved Similar Tickets:
{context}

New Ticket:
{ticket_text}

Analyze the ticket carefully and return ONLY a valid JSON object with keys:
"category", "priority", "department", "resolution_time", "reason", "solution" (list of strings).
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw_content = _strip_json_fences(response.choices[0].message.content or "")
            data = json.loads(raw_content)
        except Exception as exc:
            logger.warning("LLM classification failed (%s); falling back to similarity voting.", exc)
            return self._classify_with_voting(retrieved)

        category = data.get("category")
        if category not in self.categories:
            category = self._classify_with_voting(retrieved)["category"]

        cat_meta = self._category_meta(category)
        confidence = round(max(0.0, min(float(retrieved[0][1]), 1.0)), 3)

        solution = data.get("solution")
        if not isinstance(solution, list) or not solution:
            solution = list(cat_meta["solutions"])

        return {
            "category": category,
            "priority": data.get("priority") or cat_meta["priority"],
            "department": data.get("department") or cat_meta["department"],
            "resolution_time": data.get("resolution_time") or cat_meta["eta"],
            "confidence": confidence,
            "reason": data.get("reason") or "Classified using LLM reasoning over retrieved tickets.",
            "solution": solution,
            "method": "llm_rag",
        }
