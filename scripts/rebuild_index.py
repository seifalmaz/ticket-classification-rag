"""Rebuild the vector index from a historical tickets CSV dataset."""

import argparse
import os
import sys

import pandas as pd

# Allow running directly as `python scripts/rebuild_index.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.rag_classifier import RAGTicketClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the ticket vector store.")
    parser.add_argument("--data", default=os.path.join(ROOT_DIR, "data", "historical_tickets.csv"))
    parser.add_argument("--embedder", default="sentence", choices=["sentence", "tfidf", "openai"])
    parser.add_argument("--output", default=os.path.join(ROOT_DIR, "index_store"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["text", "category"])
    ticket_ids = df["ticket_id"].tolist() if "ticket_id" in df.columns else list(range(len(df)))

    classifier = RAGTicketClassifier(
        embedder_backend=args.embedder,
        top_k=args.top_k,
        enable_nlp_models=False,
    )
    classifier.build_index(
        texts=df["text"].tolist(),
        categories=df["category"].tolist(),
        ticket_ids=ticket_ids,
    )
    classifier.save(args.output)
    print(f"Index rebuilt successfully: {len(df)} tickets saved to {args.output}")


if __name__ == "__main__":
    main()
