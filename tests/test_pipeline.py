"""
Unit and integration tests for the Ticket Classification RAG pipeline,
vector store, explainability module, evaluation suite, and SQLite layer.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src import database
from src.embedder import TFIDFEmbedder, get_embedder
from src.evaluation import evaluate_classifier
from src.explainable_ai import ExplainableAI
from src.rag_classifier import RAGTicketClassifier
from src.ticket_analyzer import TicketAnalyzer
from src.vector_store import TicketVectorStore


class TestEmbedderAndVectorStore(unittest.TestCase):
    def test_tfidf_embedder_roundtrip(self):
        texts = [
            "My card was charged twice this month",
            "The mobile app crashes on startup",
            "I forgot my password and cannot log in",
        ]
        embedder = TFIDFEmbedder(max_features=100)
        with self.assertRaises(RuntimeError):
            embedder.transform(texts)

        vectors = embedder.fit_transform(texts)
        self.assertEqual(vectors.shape[0], 3)
        self.assertEqual(vectors.dtype, np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "embedder.pkl")
            embedder.save(path)
            loaded = TFIDFEmbedder().load(path)
            np.testing.assert_allclose(vectors, loaded.transform(texts))

    def test_vector_store_cosine_search_and_persistence(self):
        store = TicketVectorStore(dim=3)
        vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]], dtype="float32")
        meta = [
            {"id": 1, "text": "Billing charge", "category": "Billing"},
            {"id": 2, "text": "App crash", "category": "Technical Support"},
            {"id": 3, "text": "Refund invoice", "category": "Billing"},
        ]
        store.add(vectors, meta)
        self.assertEqual(len(store), 3)

        results = store.search(np.array([[1.0, 0.0, 0.0]], dtype="float32"), top_k=2)
        self.assertEqual(results[0][0]["id"], 1)
        self.assertAlmostEqual(results[0][1], 1.0, places=5)
        self.assertEqual(results[1][0]["id"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = os.path.join(tmp, "index.faiss")
            meta_path = os.path.join(tmp, "metadata.pkl")
            store.save(idx_path, meta_path)
            reloaded = TicketVectorStore.load(idx_path, meta_path)
            self.assertEqual(len(reloaded), 3)
            reloaded_results = reloaded.search(np.array([[0.0, 1.0, 0.0]], dtype="float32"), top_k=1)
            self.assertEqual(reloaded_results[0][0]["id"], 2)

    def test_invalid_embedder_raises(self):
        with self.assertRaises(ValueError):
            get_embedder("nonexistent_backend")


class TestAnalyzerAndExplainability(unittest.TestCase):
    def test_ticket_analyzer(self):
        analyzer = TicketAnalyzer()
        self.assertEqual(analyzer.detect_urgency("Production system down immediately!"), "Critical")
        self.assertEqual(analyzer.detect_urgency("This is urgent, I am blocked today"), "High")
        self.assertEqual(analyzer.detect_urgency("Please check this soon"), "Medium")
        self.assertEqual(analyzer.detect_urgency("What are your business hours?"), "Low")

        summary = analyzer.summarize("First sentence here. Second sentence ignored.")
        self.assertEqual(summary, "First sentence here.")

    def test_explainable_ai_handles_normal_and_empty_evidence(self):
        explainer = ExplainableAI(enable_keybert=False)
        exp = explainer.explain(
            "My credit card was charged twice for my monthly subscription",
            [
                {"text": "Charged twice", "category": "Billing", "similarity": 0.85},
                {"text": "Duplicate invoice", "category": "Billing", "similarity": 0.72},
                {"text": "App slow", "category": "Technical Support", "similarity": 0.15},
            ],
        )
        self.assertEqual(exp["dominant_category"], "Billing")
        self.assertEqual(exp["agreement"], 2)
        self.assertEqual(exp["total_neighbors"], 3)
        self.assertTrue(len(exp["keywords"]) > 0)

        empty_exp = explainer.explain("Hello", [])
        self.assertEqual(empty_exp["dominant_category"], "Unknown")
        self.assertEqual(empty_exp["total_neighbors"], 0)


class TestDatabaseLayer(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = database.DB_NAME
        database.DB_NAME = os.path.join(self._tmp.name, "test_users.db")
        database.create_tables()

    def tearDown(self):
        database.DB_NAME = self._orig_db
        self._tmp.cleanup()

    def test_password_hashing_and_auth(self):
        hashed = database.hash_password("s3cr3t!")
        self.assertTrue(hashed.startswith("pbkdf2_sha256$"))
        self.assertNotIn("s3cr3t!", hashed)
        self.assertTrue(database.verify_password("s3cr3t!", hashed))
        self.assertFalse(database.verify_password("wrong", hashed))

        # Admin default login works & admin registration is blocked
        self.assertIsNotNone(database.login_user("admin", "admin123"))
        self.assertFalse(database.register_user("admin", "hack"))
        self.assertFalse(database.delete_user("admin"))

        # Normal user registration, login, and password change
        self.assertTrue(database.register_user("alice", "pass123"))
        self.assertFalse(database.register_user("alice", "pass123"))
        user = database.login_user("alice", "pass123")
        self.assertEqual(user["role"], "user")
        database.change_password("alice", "newpass456")
        self.assertIsNone(database.login_user("alice", "pass123"))
        self.assertIsNotNone(database.login_user("alice", "newpass456"))

    def test_employee_workload_and_ticket_lifecycle(self):
        self.assertTrue(database.add_employee("Tariq Nabil", "Finance", username="tariq", password="pw"))
        self.assertIsNotNone(database.login_user("tariq", "pw"))
        self.assertIsNotNone(database.login_employee("tariq", "pw"))

        assigned = database.assign_employee("Finance")
        self.assertIn(assigned, {"ahmed", "mohamed", "tariq"})

        ticket_id = database.save_ticket(
            "alice",
            {
                "category": "Billing",
                "priority": "High",
                "department": "Finance",
                "assigned_to": assigned,
                "confidence": 0.91,
                "sentiment": "Negative",
                "urgency": "High",
            },
            "Charged twice on my invoice",
        )
        all_tickets = database.get_all_tickets()
        self.assertEqual(len(all_tickets), 1)
        self.assertEqual(all_tickets[0]["status"], "Open")

        database.finish_ticket(ticket_id)
        updated = database.get_all_tickets()[0]
        self.assertEqual(updated["status"], "Resolved")

        emp_row = next(e for e in database.get_all_employees() if e["username"] == assigned)
        self.assertEqual(emp_row["workload"], 0)

    def test_notifications_and_feedback(self):
        database.add_notification("alice", "Ticket created")
        self.assertEqual(database.get_unread_notification_count("alice"), 1)
        database.mark_notifications_read("alice")
        self.assertEqual(database.get_unread_notification_count("alice"), 0)

        database.save_feedback("Export button missing", "Technical Support", "Feature Request")
        fb = database.get_feedback_tickets()
        self.assertEqual(len(fb), 1)
        self.assertEqual(fb[0]["corrected"], "Feature Request")


class TestRAGClassifierAndEvaluation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = database.DB_NAME
        database.DB_NAME = os.path.join(self._tmp.name, "test_rag.db")
        database.create_tables()

        df = pd.read_csv("data/historical_tickets.csv")
        self.texts = df["text"].tolist()
        self.categories = df["category"].tolist()
        self.clf = RAGTicketClassifier(
            embedder_backend="tfidf",
            top_k=5,
            use_llm=False,
            enable_nlp_models=False,
        )
        self.clf.build_index(self.texts, self.categories)

    def tearDown(self):
        database.DB_NAME = self._orig_db
        self._tmp.cleanup()

    def test_classification_and_no_db_side_effects(self):
        initial_workloads = {e["username"]: e["workload"] for e in database.get_all_employees()}

        res = self.clf.classify("I was charged twice for my subscription and need a refund")
        self.assertEqual(res["category"], "Billing")
        self.assertEqual(res["department"], "Finance")
        self.assertGreater(res["confidence"], 0.4)
        self.assertIn("explanation", res)
        self.assertIn("emotion", res)

        # Pure inference should not mutate employee workloads
        after_workloads = {e["username"]: e["workload"] for e in database.get_all_employees()}
        self.assertEqual(initial_workloads, after_workloads)

    def test_human_feedback_override_and_cache_invalidation(self):
        ticket = "Please add dark mode and CSV export options to the dashboard"
        database.save_feedback(ticket, "General Inquiry", "Feature Request")

        res = self.clf.classify(ticket)
        self.assertTrue(res["used_feedback"])
        self.assertEqual(res["category"], "Feature Request")
        self.assertEqual(res["department"], "Product Team")

    def test_stratified_kfold_evaluation(self):
        metrics = evaluate_classifier(
            self.texts,
            self.categories,
            embedder_backend="tfidf",
            top_k=5,
            n_splits=5,
        )
        self.assertEqual(metrics["total_samples"], len(self.texts))
        self.assertGreaterEqual(metrics["accuracy"], 0.60)
        self.assertEqual(len(metrics["labels"]), 5)

    def test_multi_class_ticket_batch_persistence(self):
        sample_tickets = [
            "I was charged twice for my subscription this month, please refund",
            "The app keeps crashing with a 500 server error when uploading files",
            "I forgot my password and two factor authentication code is not arriving",
            "Please add support for exporting reports to CSV and dark mode",
            "What are your customer support office hours and pricing plans?",
        ]
        results = self.clf.classify_batch(sample_tickets, include_enrichment=True)
        predicted_categories = {r["category"] for r in results}
        self.assertGreaterEqual(len(predicted_categories), 4)

        for text, res in zip(sample_tickets, results):
            res["assigned_to"] = database.assign_employee(res["department"])
            database.save_ticket("multi_user", res, text)

        history = database.load_history("multi_user")
        self.assertEqual(len(history), 5)
        self.assertGreaterEqual(len({h["category"] for h in history}), 4)


if __name__ == "__main__":
    unittest.main()
