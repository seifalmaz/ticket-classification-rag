"""
main.py
-------
CLI entrypoint for the Ticket Classification RAG system.

Usage:
    # 1. Build the vector index from historical tickets
    python main.py build --data data/historical_tickets.csv --embedder sentence

    # 2. Classify a new ticket
    python main.py classify --text "My card was charged twice this month"

    # 3. Run the built-in demo (build if needed + classify sample tickets)
    python main.py demo --embedder tfidf

    # 4. Run stratified K-Fold cross-validation
    python main.py evaluate --data data/historical_tickets.csv --embedder tfidf --folds 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

from src.env import load_env
from src.evaluation import evaluate_classifier
from src.rag_classifier import RAGTicketClassifier

load_env()

DEFAULT_INDEX_DIR = "index_store"
DEFAULT_DATA_PATH = "data/historical_tickets.csv"


def _resolve_embedder(requested: str) -> str:
    """Use requested embedder; if 'sentence' is unavailable, suggest/fallback cleanly."""
    if requested != "sentence":
        return requested
    try:
        import sentence_transformers  # noqa: F401

        return "sentence"
    except ImportError:
        print(
            "[info] 'sentence-transformers' not installed; falling back to 'tfidf' embedder.",
            file=sys.stderr,
        )
        return "tfidf"


def build_index(data_path: str, embedder_backend: str, index_dir: str = DEFAULT_INDEX_DIR) -> None:
    backend = _resolve_embedder(embedder_backend)
    df = pd.read_csv(data_path)
    ticket_ids = df["ticket_id"].tolist() if "ticket_id" in df.columns else list(range(len(df)))

    classifier = RAGTicketClassifier(embedder_backend=backend, enable_nlp_models=False)
    classifier.build_index(
        texts=df["text"].tolist(),
        categories=df["category"].tolist(),
        ticket_ids=ticket_ids,
    )
    classifier.save(index_dir)

    print(f"Index built from {len(df)} tickets across {len(classifier.categories)} categories: {classifier.categories}")
    print(f"Backend: {backend} | Vector Store: {classifier.store.backend_name}")
    print(f"Saved to ./{index_dir}/")


def classify_ticket(
    text: str,
    embedder_backend: str,
    top_k: int,
    index_dir: str = DEFAULT_INDEX_DIR,
    as_json: bool = False,
) -> dict:
    backend = _resolve_embedder(embedder_backend)
    classifier = RAGTicketClassifier(embedder_backend=backend, top_k=top_k)
    classifier.load(index_dir, embedder_backend=backend)
    result = classifier.classify(text)

    if as_json:
        print(json.dumps(result, indent=2))
        return result

    print("\n--- Ticket ---")
    print(text)
    print("\n--- AI Analysis ---")
    print(f"Category   : {result['category']}")
    print(f"Priority   : {result.get('priority')}")
    print(f"Department : {result.get('department')}")
    print(f"ETA        : {result.get('resolution_time')}")
    print(f"Confidence : {result.get('confidence'):.1%}")
    print(f"Urgency    : {result.get('urgency')}")
    print(f"Sentiment  : {result.get('sentiment')} ({result.get('sentiment_confidence', 0):.1%})")
    print(f"Emotion    : {result.get('emotion')} ({result.get('emotion_confidence', 0):.1%})")
    print(f"Method     : {result.get('method')}")

    if result.get("summary"):
        print(f"Summary    : {result['summary']}")
    if result.get("reason"):
        print(f"Reason     : {result['reason']}")

    if result.get("solution"):
        print("\nSuggested Solution:")
        for step in result["solution"]:
            print(f"  - {step}")

    print("\n--- Retrieved Evidence (top matches) ---")
    for ev in result["evidence"]:
        print(f"  [{ev['category']}] (sim={ev['similarity']:.3f}) {ev['text']}")

    return result


def run_demo(
    embedder_backend: str = "sentence",
    data_path: str = DEFAULT_DATA_PATH,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    backend = _resolve_embedder(embedder_backend)
    metadata_path = os.path.join(index_dir, "metadata.pkl")

    if not os.path.exists(metadata_path):
        build_index(data_path, backend, index_dir)

    sample_tickets = [
        "I got billed twice this month and need a refund",
        "The app crashes every time I open the settings page",
        "I can't log into my account, password reset isn't working",
        "Please add support for exporting reports to CSV",
        "What are your office hours for customer support",
    ]

    classifier = RAGTicketClassifier(embedder_backend=backend, top_k=5)
    try:
        classifier.load(index_dir, embedder_backend=backend)
    except Exception:
        # Rebuild cleanly if persisted index backend/dim differs from active backend
        build_index(data_path, backend, index_dir)
        classifier.load(index_dir, embedder_backend=backend)

    print("=" * 70)
    print(f"TICKET CLASSIFICATION RAG SYSTEM - DEMO (embedder={backend})")
    print("=" * 70)

    for ticket in sample_tickets:
        result = classifier.classify(ticket)
        print("\n" + "-" * 60)
        print(f"Ticket     : {ticket}")
        print(f"Category   : {result['category']} (confidence={result['confidence']:.1%})")
        print(f"Department : {result.get('department')} | Priority: {result.get('priority')} | ETA: {result.get('resolution_time')}")
        print(f"Sentiment  : {result.get('sentiment')} | Emotion: {result.get('emotion')} | Urgency: {result.get('urgency')}")
        print(f"Method     : {result.get('method')}")
        if result.get("reason"):
            print(f"Reason     : {result['reason']}")


def run_evaluation(
    data_path: str,
    embedder_backend: str,
    top_k: int,
    folds: int,
    as_json: bool = False,
) -> dict:
    backend = _resolve_embedder(embedder_backend)
    df = pd.read_csv(data_path).dropna(subset=["text", "category"])

    metrics = evaluate_classifier(
        texts=df["text"].tolist(),
        categories=df["category"].tolist(),
        embedder_backend=backend,
        top_k=top_k,
        n_splits=folds,
    )

    if as_json:
        output = {k: v for k, v in metrics.items() if k != "report_text"}
        print(json.dumps(output, indent=2))
        return metrics

    print("=" * 70)
    print(f"RAG CROSS-VALIDATION EVALUATION ({folds}-Fold Stratified | embedder={backend}, top_k={top_k})")
    print("=" * 70)
    print(f"Samples              : {metrics['total_samples']}")
    print(f"Accuracy             : {metrics['accuracy']:.2%}")
    print(f"Macro F1-Score       : {metrics['macro_f1']:.2%}")
    print(f"Mean Top-1 Similarity: {metrics['mean_top1_similarity']:.3f}")
    print("\nClassification Report:")
    print(metrics["report_text"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Ticket Classification RAG System")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build the vector index from historical tickets")
    build_parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    build_parser.add_argument("--embedder", default="sentence", choices=["sentence", "tfidf", "openai"])
    build_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)

    classify_parser = subparsers.add_parser("classify", help="Classify a new ticket")
    classify_parser.add_argument("--text", required=True)
    classify_parser.add_argument("--embedder", default="sentence", choices=["sentence", "tfidf", "openai"])
    classify_parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=5)
    classify_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    classify_parser.add_argument("--json", action="store_true", help="Print result as JSON only")

    demo_parser = subparsers.add_parser("demo", help="Run a full build + classify demo")
    demo_parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    demo_parser.add_argument("--embedder", default="sentence", choices=["sentence", "tfidf", "openai"])
    demo_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)

    eval_parser = subparsers.add_parser("evaluate", help="Run stratified K-Fold cross-validation")
    eval_parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    eval_parser.add_argument("--embedder", default="tfidf", choices=["sentence", "tfidf", "openai"])
    eval_parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=5)
    eval_parser.add_argument("--folds", type=int, default=5)
    eval_parser.add_argument("--json", action="store_true", help="Print metrics as JSON only")

    args = parser.parse_args()

    if args.command == "build":
        build_index(args.data, args.embedder, args.index_dir)
    elif args.command == "classify":
        classify_ticket(args.text, args.embedder, args.top_k, args.index_dir, as_json=args.json)
    elif args.command == "demo":
        run_demo(args.embedder, args.data, args.index_dir)
    elif args.command == "evaluate":
        run_evaluation(args.data, args.embedder, args.top_k, args.folds, as_json=args.json)


if __name__ == "__main__":
    main()
