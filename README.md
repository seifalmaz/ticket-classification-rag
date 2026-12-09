# 🎫 AI Ticket Classification & Triage System (RAG)

An end-to-end **Retrieval-Augmented Generation (RAG)** customer support triage platform built as part of the **Digital Egypt Pioneers Initiative (DEPI)** program and further engineered for production reliability, explainability, and maintainability.

Instead of relying solely on a static black-box classifier, the system embeds historical labeled tickets into a cosine-similarity vector index (**FAISS**), retrieves the closest precedents for every incoming ticket, applies **Human-in-the-Loop (HITL)** administrator feedback corrections, and enriches predictions with **Explainable AI**, **sentiment & emotion detection**, **automated workload-balanced routing**, and optional **LLM root-cause investigation** (OpenAI GPT-4o-mini & Google Gemini).

![Project Infographic](Infographic/DEPI_Ticket_Classifier_Infographic.jpeg)

---

## ✨ Key Capabilities

- **Multi-Backend RAG Retrieval** — Pluggable embedding backends (`Sentence-Transformers all-MiniLM-L6-v2`, hybrid word + character n-gram `TF-IDF`, or `OpenAI text-embedding-3-small`) backed by **FAISS (`IndexFlatIP`)** cosine similarity search with a transparent NumPy fallback.
- **Hybrid Offline & LLM Reasoning** — Runs 100% offline via similarity-weighted neighbor voting, or seamlessly upgrades to **OpenAI `gpt-4o-mini`** (structured JSON classification) and **Google Gemini `2.5 Flash`** (root-cause investigation & interactive Q&A chat) when API keys are supplied.
- **Human-in-the-Loop (HITL) Continuous Learning** — Administrators can correct misclassified tickets in the dashboard; future tickets matching corrected cases (cosine similarity ≥ 0.85) automatically adopt the verified category using cached feedback embeddings.
- **Explainable AI (XAI)** — Surfaces extracted keyphrases (**KeyBERT**, sharing the loaded `SentenceTransformer` model in memory), top-K retrieved precedent tickets, neighbor agreement ratio, and average retrieval similarity.
- **Sentiment, Emotion & Urgency Enrichment** — Lazy-loaded HuggingFace transformer pipelines (`DistilBERT` sentiment + `DistilRoBERTa` emotion) with fast lexicon fallbacks and rule-based urgency detection (`Critical` / `High` / `Medium` / `Low`).
- **Multi-Role Support Desk Web App (Streamlit + SQLite)**
  - **Customer Portal**: Submit tickets, review similar historical tickets before creating duplicates, inspect XAI evidence, track personal analytics & CSV history, and chat with the AI Assistant.
  - **Employee Dashboard**: View assigned tickets and update resolution status (automatically decrementing live workload and notifying customers on resolution).
  - **Admin Console**: Manage users and staff, monitor live KPIs and distribution charts, and submit HITL feedback corrections.
- **Built-in Evaluation & Automated Tests** — Leakage-free Stratified K-Fold Cross-Validation CLI (`python main.py evaluate`) plus an offline `unittest` suite covering retrieval, persistence, authentication, HITL caching, and evaluation.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Incoming Support Ticket] --> B[Embedder<br/>Sentence-Transformers / Hybrid TF-IDF / OpenAI]
    B --> C[Vector Store<br/>FAISS IndexFlatIP + L2 Normalization]
    B --> D[Cached HITL Feedback Check<br/>Cosine Similarity >= 0.85]
    C --> E[Top-K Historical Precedents]
    D -->|Match Found| F[Admin-Verified Category Override]
    D -->|No Match| G{LLM Configured?}
    E --> G
    G -->|Yes: OPENAI_API_KEY| H[GPT-4o-mini Structured JSON Reasoning]
    G -->|No: Offline Mode| I[Similarity-Weighted Neighbor Voting]
    F --> J[Enrichment Pipeline]
    H --> J
    I --> J
    J --> K[Explainable AI · Sentiment · Emotion · Urgency · SLA Playbook]
    K --> L[Duplicate Review & Workload-Balanced Routing]
    L --> M[(SQLite DB<br/>Tickets · Users · Employees · Feedback · Notifications)]
    K -. Optional GEMINI_API_KEY .-> N[Gemini Root-Cause Investigation & Chat Assistant]
```

---

## ⚙️ Engineering & Optimization Highlights

- **Security Hardening**: Replaced plaintext credential storage with salted **PBKDF2-HMAC-SHA256** password hashing (`100,000` iterations, constant-time `hmac.compare_digest` verification) and context-managed SQLite transactions.
- **Memory & Startup Optimization**:
  - Shared the loaded `SentenceTransformer` model instance between retrieval and `KeyBERT` (eliminating duplicate ~90 MB model loading).
  - Converted HuggingFace transformer pipelines and the Gemini client to lazy initialization (`@lru_cache`), eliminating import-time downloads and crashes when optional keys or libraries are absent.
  - Added vector caching to `search_feedback()` so administrator feedback entries are only re-embedded when new feedback is added.
- **Retrieval Quality Boost**: Upgraded offline `TFIDFEmbedder` from stopword-stripped unigrams/bigrams to a `FeatureUnion` combining word `(1, 2)` and character-boundary `char_wb (3, 5)` n-grams with sublinear TF scaling — raising 5-fold CV accuracy on the 50-ticket benchmark from **54.0% → 68.0%** (+14.0 pts) and Macro F1 from **51.6% → 67.3%** (+15.7 pts).
- **Pure Inference & Bug Fixes**: Decoupled `classify()` from database write side-effects (fixing duplicate employee workload increments), fixed duplicate-ticket submission state in Streamlit, fixed Admin dashboard column mapping and empty-state guards, and normalized `index_store/` casing for Linux/macOS portability.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`), `scikit-learn` Hybrid TF-IDF, OpenAI `text-embedding-3-small` |
| **Vector Search** | `FAISS` (`IndexFlatIP` cosine similarity) with NumPy fallback |
| **LLM Providers (Optional)** | OpenAI `gpt-4o-mini`, Google Gemini `gemini-2.5-flash` |
| **NLP & Explainability** | `KeyBERT`, HuggingFace `DistilBERT` (Sentiment) & `DistilRoBERTa` (Emotion) |
| **Application & Persistence** | `Streamlit`, `SQLite`, `Pandas`, `Matplotlib` |
| **Testing & Evaluation** | `unittest`, `scikit-learn` Stratified K-Fold Cross-Validation |

---

## 📁 Project Structure

```text
ticket-classification-rag/
├── app.py                     # Multi-role Streamlit web application
├── main.py                    # CLI: build, classify, demo, evaluate
├── style.css                  # Custom UI styling for Streamlit
├── requirements.txt           # Project dependencies
├── .env.example               # Optional API key & runtime configuration template
├── src/
│   ├── rag_classifier.py      # Core RAG pipeline, HITL feedback cache, LLM & voting logic
│   ├── embedder.py            # Sentence-Transformer, Hybrid TF-IDF, and OpenAI embedders
│   ├── vector_store.py        # FAISS cosine similarity store with NumPy fallback
│   ├── explainable_ai.py      # KeyBERT keyphrase extraction & neighbor agreement metrics
│   ├── sentiment.py           # Lazy DistilBERT sentiment analysis + lexicon fallback
│   ├── emotion.py             # Lazy DistilRoBERTa emotion detection + lexicon fallback
│   ├── ticket_analyzer.py     # Extractive ticket summarizer & urgency classifier
│   ├── gemini_ai.py           # Lazy Google Gemini investigation & chat integration
│   ├── database.py            # PBKDF2-secured SQLite layer (users, tickets, routing, HITL)
│   ├── evaluation.py          # Leakage-free Stratified K-Fold CV evaluator
│   └── env.py                 # Lightweight .env loader
├── scripts/
│   ├── rebuild_index.py       # Rebuild persisted vector store from CSV
│   ├── prepare_dataset.py     # Clean and normalize ticket datasets
│   └── convert_dataset.py     # Convert raw Kaggle customer support dataset
├── tests/
│   └── test_pipeline.py       # Automated unit & integration test suite
├── data/
│   ├── historical_tickets.csv # Labeled benchmark dataset (50 tickets, 5 categories)
│   ├── historical_tickets_clean.csv
│   ├── customer_support_tickets.csv
│   └── solutions.json
├── index_store/               # Pre-built FAISS vector index (Sentence-Transformers)
├── DOCUMENTATION/             # Project documentation PDF
└── Infographic/               # DEPI project infographic (.jpeg & .pptx)
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/seifalmaz/ticket-classification-rag.git
cd ticket-classification-rag

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

The system runs **100% offline** out of the box. To enable OpenAI LLM classification or Gemini root-cause investigations, copy `.env.example` to `.env` and add your keys:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
EMBEDDER_BACKEND=sentence
```

### 3. Launch the Streamlit Web App

```bash
streamlit run app.py
```

#### Demo Accounts (auto-seeded on first run)

| Role | Username | Password | Capabilities |
|---|---|---|---|
| **Admin** | `admin` | `admin123` | Users, tickets, analytics charts, employees, HITL feedback |
| **Employee** | `ahmed` / `omar` / `nour` / `support` | `1234` | View & resolve assigned department tickets |
| **Customer** | *(Register via UI)* | *(Custom)* | Submit tickets, view XAI, personal analytics & AI chat |

---

## 💻 CLI Usage

```bash
# 1. Build the vector index
python main.py build --data data/historical_tickets.csv --embedder sentence

# 2. Classify a ticket (human-readable output)
python main.py classify --text "My card was charged twice this month"

# 3. Classify a ticket (machine-readable JSON for APIs/webhooks)
python main.py classify --text "The app keeps crashing on startup" --json

# 4. Run the built-in end-to-end demo
python main.py demo --embedder tfidf

# 5. Run 5-fold stratified cross-validation
python main.py evaluate --data data/historical_tickets.csv --embedder tfidf --folds 5
```

---

## 📊 Evaluation & Testing

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

### Offline Benchmark (5-Fold Stratified CV on `data/historical_tickets.csv`, `top_k=5`)

| Embedder Backend | Vector Store | Accuracy | Macro F1 | Mean Top-1 Sim |
|---|---|---|---|---|
| Baseline Word TF-IDF (stopword-filtered) | FAISS / NumPy | 54.00% | 51.55% | 0.255 |
| Optimized Hybrid Word + Char-WB TF-IDF | FAISS / NumPy | 68.00% | 67.27% | 0.285 |
| **Sentence-Transformers (`all-MiniLM-L6-v2`)** | **FAISS (`IndexFlatIP`)** | **76.00%** | **74.55%** | **0.427** |

> All benchmarks run 100% offline with leakage-free per-fold index building (`python main.py evaluate --embedder sentence --folds 5`). Optional OpenAI `text-embedding-3-small` + `gpt-4o-mini` reasoning is also supported via `.env`.

---

## 📄 Additional Project Artifacts

- [Project Documentation (PDF)](DOCUMENTATION/Ticket_Classification_RAG_Project_Documentation.pdf)
- [DEPI Presentation Infographic (PPTX)](Infographic/DEPI_Ticket_RAG_Infographic.pptx)
