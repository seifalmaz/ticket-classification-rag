"""
evaluation.py
-------------
Leakage-free stratified K-Fold cross-validation evaluator for the
Ticket Classification RAG pipeline.

Re-fits the embedder and FAISS/NumPy index strictly on each training fold
and evaluates accuracy, macro precision/recall/F1, per-class metrics, and
mean top-1 retrieval similarity on held-out test folds.
"""

from __future__ import annotations

from typing import Any, Sequence

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from .rag_classifier import RAGTicketClassifier


def evaluate_classifier(
    texts: Sequence[str],
    categories: Sequence[str],
    embedder_backend: str = "tfidf",
    top_k: int = 5,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run stratified k-fold cross-validation and return detailed metrics."""
    texts_list = list(texts)
    labels_list = list(categories)
    unique_labels = sorted(set(labels_list))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    y_true: list[str] = []
    y_pred: list[str] = []
    top1_similarities: list[float] = []

    for train_idx, test_idx in skf.split(texts_list, labels_list):
        train_texts = [texts_list[i] for i in train_idx]
        train_labels = [labels_list[i] for i in train_idx]
        test_texts = [texts_list[i] for i in test_idx]
        test_labels = [labels_list[i] for i in test_idx]

        clf = RAGTicketClassifier(
            embedder_backend=embedder_backend,
            top_k=top_k,
            use_llm=False,
            enable_nlp_models=False,
        )
        clf.build_index(train_texts, train_labels)

        for text, true_label in zip(test_texts, test_labels):
            res = clf.classify(text, use_feedback=False, include_enrichment=False)
            y_true.append(true_label)
            y_pred.append(res["category"])
            if res["evidence"]:
                top1_similarities.append(float(res["evidence"][0]["similarity"]))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=unique_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=unique_labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels).tolist()

    return {
        "embedder_backend": embedder_backend,
        "top_k": top_k,
        "n_splits": n_splits,
        "total_samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "mean_top1_similarity": round(
            sum(top1_similarities) / len(top1_similarities), 4
        )
        if top1_similarities
        else 0.0,
        "labels": unique_labels,
        "confusion_matrix": cm,
        "per_class": {
            label: {
                "precision": round(float(report_dict[label]["precision"]), 4),
                "recall": round(float(report_dict[label]["recall"]), 4),
                "f1_score": round(float(report_dict[label]["f1-score"]), 4),
                "support": int(report_dict[label]["support"]),
            }
            for label in unique_labels
        },
        "report_text": report_text,
    }
