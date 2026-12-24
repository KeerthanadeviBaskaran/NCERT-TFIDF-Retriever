\# NCERT Biology TF-IDF Retriever



A Python-based information retrieval system that searches NCERT Biology passages using \*\*TF-IDF (Term Frequency–Inverse Document Frequency)\*\* and \*\*cosine similarity\*\*.



\## Features



\- Loads passages and questions from JSONL files.

\- Builds a TF-IDF vector space using passage text.

\- Converts each question into the same vector space.

\- Ranks passages using cosine similarity.

\- Returns the Top K relevant passages.

\- Uses passage ID as a deterministic tie-breaker.

\- Excludes zero-similarity passages.

\- Displays passage ID, similarity score, document ID, source page IDs and a text preview.



\## Technologies



\- Python 3.12

\- scikit-learn

\- NumPy

\- SciPy



\## Project Structure



```text

NCERT-TFIDF-Retriever/

├── data/

├── generated/

├── retrieve.py

├── README.md

├── requirements.txt

└── .gitignore

```



\## Installation



```bash

python -m venv .venv

```



Activate the environment on Windows:



```cmd

.venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Input Format



Passages use JSONL records containing:



\- `passage\_id`

\- `document\_id`

\- `text`

\- `source\_page\_ids`



Questions use JSONL records containing:



\- `question\_id`

\- `question`



Place the passage file at `data/task04-passages.jsonl` and your question file at `data/ncert-queries.jsonl`.



\## Run the Retriever



```bash

python retrieve.py --passages data/task04-passages.jsonl --questions data/ncert-queries.jsonl --output generated/ncert-results.jsonl --k 5

```



The program prints ranked results with similarity scores and saves the ranked passage IDs in JSONL format.



\## Validation



The NCERT passage collection and result file can be checked using the official RAGUnderPressure Task 04 validator.



\## Retrieval Method



TF-IDF gives importance to terms based on their frequency in a passage collection. Cosine similarity measures the similarity between a question vector and passage vectors.



Passages with positive similarity scores are ranked in descending order. Equal scores are resolved using passage IDs.



\## Dataset



The NCERT Biology passage collection is generated locally using the official RAGUnderPressure Task 04 extraction script. Original PDFs, extracted datasets and generated result files are not included in this repository.



