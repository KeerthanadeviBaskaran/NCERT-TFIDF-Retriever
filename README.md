# NCERT Biology Passage Retriever

A Python-based information retrieval system for searching NCERT Biology textbook passages. It implements two retrieval approaches:

- **TF-IDF:** lexical retrieval using term frequency and inverse document frequency.
- **Dense retrieval:** semantic retrieval using Sentence Transformers.

This implementation supports the RAGUnderPressure benchmark, including Task 04 passage extraction, Task 05 TF-IDF retrieval, and Task 06 semantic search.

## Features

- Loads passages and questions from JSONL files.
- Supports TF-IDF and sentence-embedding retrieval.
- Uses cosine similarity for ranking.
- Supports configurable Top-K retrieval.
- Excludes zero-similarity passages in the TF-IDF baseline.
- Uses passage ID for deterministic tie-breaking.
- Returns an empty passage list for blank queries.
- Saves ranked passage IDs in JSONL format.
- Includes unit tests for both retrieval methods.

## Technologies

- Python 3.12
- NumPy 2.4.3
- scikit-learn 1.9.0
- sentence-transformers 6.3.0
- Model: `sentence-transformers/all-MiniLM-L6-v2`

## Project Structure

```text
NCERT-TFIDF-Retriever/
|-- data/
|-- generated/
|-- tests/
|   |-- test_retrieve.py
|   |-- test_dense_retrieve.py
|-- retrieve.py
|-- dense_retrieve.py
|-- README.md
|-- requirements.txt
|-- .gitignore
```

## Installation

Create a virtual environment:

```cmd
py -3.12 -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```cmd
pip install -r requirements.txt
```

The dense retriever uses the locally cached Sentence Transformer model. On a fresh machine, the model must be downloaded once before running in offline mode.

## Input Format

### Passages

Each JSONL record contains:

- `passage_id`
- `document_id`
- `text`
- `source_page_ids`

### Questions

Each JSONL record contains:

- `question_id`
- `question`

The passage collection and benchmark questions are generated or supplied by the RAGUnderPressure repository. They are not duplicated in this repository.

## Task 05: TF-IDF Retrieval

The TF-IDF retriever uses `Tfidf