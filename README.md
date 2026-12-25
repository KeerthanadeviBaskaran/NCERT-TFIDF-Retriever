# NCERT Biology TF-IDF Retriever

A Python-based information retrieval system for searching NCERT Biology textbook passages using **TF-IDF (Term Frequency–Inverse Document Frequency)** and **cosine similarity**.

This implementation supports the RAGUnderPressure retrieval benchmark, including Task 04 passage extraction and Task 05 evaluation.

## Features

- Loads passages and questions from JSONL files.
- Builds a TF-IDF vector space using passage text only.
- Transforms each question using the fitted vectorizer.
- Ranks passages using cosine similarity.
- Supports configurable Top-K retrieval.
- Excludes zero-similarity passages.
- Uses passage ID as a deterministic tie-breaker.
- Returns an empty passage list when no matches are found.
- Displays similarity scores, document IDs, source page IDs and text previews.
- Saves ranked passage IDs in JSONL format.

## Technologies

- Python 3.12
- scikit-learn 1.10.0

## Project Structure

```text
NCERT-TFIDF-Retriever/
├── data/
├── generated/
├── retrieve.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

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

The passage collection and benchmark question files are generated or supplied by the RAGUnderPressure repository. They are not duplicated in this repository.

## Retrieval Method

1. Load the passage collection and question records.
2. Fit `TfidfVectorizer` using passage text only.
3. Transform each question using the same fitted vectorizer.
4. Calculate cosine similarity between the question and passage vectors.
5. Retain passages with positive similarity scores.
6. Sort by descending similarity, using passage ID to break ties.
7. Return up to K passage IDs for each question.

The retriever does not use qrels, benchmark metadata, hardcoded answers, embeddings or external language models during ranking.

## Run Retrieval

Example using the Task 05 NCERT benchmark:

```cmd
python retrieve.py --passages C:\Users\Keerthi\RAGUnderPressure\generated\task04-passages.jsonl --questions C:\Users\Keerthi\RAGUnderPressure\benchmarks\text\v1\questions.jsonl --output C:\Users\Keerthi\RAGUnderPressure\generated\task05-results.jsonl --k 10
```

The command processes all benchmark questions and saves ranked passage IDs in JSONL format.

Replace the input paths with your own dataset paths when running elsewhere.

## Validation

From the RAGUnderPressure repository, validate the retrieval results:

```cmd
python scripts/validate_retrieval.py --passages generated/task04-passages.jsonl --results generated/task05-results.jsonl
```

## Evaluation

Evaluate retrieval quality against the benchmark relevance judgments:

```cmd
python scripts/evaluate_retrieval.py --questions benchmarks/text/v1/questions.jsonl --qrels benchmarks/text/v1/qrels.jsonl --passages generated/task04-passages.jsonl --results generated/task05-results.jsonl --benchmark-version text-v1 --json-output generated/task05-report.json
```

The evaluation reports Page Recall@1, Page Recall@3, Page Recall@5 and Page Recall@10.

Qrels are used only for evaluation, never during retrieval ranking.

## Task 05 Results

Evaluation on the NCERT Biology text-v1 benchmark:

| Metric | Page Recall |
|---|---:|
| Recall@1 | 0.5883 |
| Recall@3 | 0.7700 |
| Recall@5 | 0.8617 |
| Recall@10 | 0.9383 |

- Answerable questions evaluated: 50
- Unanswerable questions excluded: 10
- Missing retrieval results: 0
- Total questions processed: 60

## Dataset

The NCERT Biology passage collection is generated locally using the official RAGUnderPressure extraction script.

Original textbook PDFs, extracted passage datasets, benchmark files and generated evaluation reports are not included in this repository.