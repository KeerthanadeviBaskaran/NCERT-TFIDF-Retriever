
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_jsonl(file_path):
    """Load JSON records from a JSONL file."""
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

    return records


def retrieve(passages, questions, top_k=3):
    """Rank passages using TF-IDF and cosine similarity."""

    if top_k < 1:
        raise ValueError("K must be at least 1.")

    if not passages:
        raise ValueError("The passage collection is empty.")

    passage_ids = [p["passage_id"] for p in passages]

    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("Duplicate passage IDs found.")

    texts = [p["text"] for p in passages]

    # Learn vocabulary and IDF weights from passages only.
    vectorizer = TfidfVectorizer()
    passage_matrix = vectorizer.fit_transform(texts)

    results = []

    for question in questions:
        question_text = question["question"]
        question_vector = vectorizer.transform([question_text])

        scores = cosine_similarity(
            question_vector, passage_matrix
        ).flatten()

        ranked = []

        for index, score in enumerate(scores):
            if score > 0:
                ranked.append((index, float(score)))

        # Highest similarity first; passage ID breaks ties.
        ranked.sort(
            key=lambda item: (
                -item[1],
                passages[item[0]]["passage_id"]
            )
        )

        top_hits = ranked[:top_k]

        results.append({
            "question_id": question["question_id"],
            "passage_ids": [
                passages[index]["passage_id"]
                for index, score in top_hits
            ]
        })

        print(f"\nQuestion: {question_text}")
        print(f"Question ID: {question['question_id']}")

        if not top_hits:
            print("No matching passages found.")
            continue

        for rank, (index, score) in enumerate(top_hits, start=1):
            passage = passages[index]
            preview = passage["text"][:180]

            print(f"\nRank: {rank}")
            print(f"Passage ID: {passage['passage_id']}")
            print(f"Similarity: {score:.4f}")
            print(f"Document ID: {passage['document_id']}")
            print(f"Source Page IDs: {passage['source_page_ids']}")
            print(f"Preview: {preview}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Search NCERT passages using TF-IDF."
    )

    parser.add_argument(
        "--passages",
        required=True,
        help="Path to the passage JSONL file."
    )
    parser.add_argument(
        "--questions",
        required=True,
        help="Path to the question JSONL file."
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to save ranked results."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Maximum number of results per question."
    )

    args = parser.parse_args()

    passages = load_jsonl(args.passages)
    questions = load_jsonl(args.questions)

    results = retrieve(passages, questions, args.k)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
