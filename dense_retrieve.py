
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 10


def load_jsonl(file_path):
    """Load records from a JSONL file."""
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
                ) from error

    return records


def retrieve(passages, questions, model, top_k=DEFAULT_TOP_K):
    """Retrieve passages using sentence embeddings and cosine similarity."""

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not passages:
        raise ValueError("The passage collection is empty.")

    passage_ids = [p["passage_id"] for p in passages]

    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("Duplicate passage IDs found.")

    passage_texts = [p["text"] for p in passages]

    # Encode the passage collection once.
    passage_embeddings = model.encode(
        passage_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    results = []

    for question in questions:
        question_id = question["question_id"]
        question_text = question.get("question") or ""

        if not question_text.strip():
            results.append({
                "question_id": question_id,
                "passage_ids": []
            })
            continue

        # Encode the question using the same embedding model.
        question_embedding = model.encode(
            [question_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        # Normalized vectors make dot product equivalent to cosine similarity.
        scores = np.dot(passage_embeddings, question_embedding)

        # Sort by descending similarity, then ascending passage ID.
        ranked_indices = sorted(
            range(len(passages)),
            key=lambda index: (
                -float(scores[index]),
                passages[index]["passage_id"]
            )
        )

        # Return distinct passage IDs only.
        selected_ids = []
        seen_ids = set()

        for index in ranked_indices:
            passage_id = passages[index]["passage_id"]

            if passage_id not in seen_ids:
                selected_ids.append(passage_id)
                seen_ids.add(passage_id)

            if len(selected_ids) == top_k:
                break

        results.append({
            "question_id": question_id,
            "passage_ids": selected_ids
        })

        print(
            f"Processed {question_id}: "
            f"{len(selected_ids)} passages retrieved."
        )

    return results


def save_jsonl(results, output_path):
    """Save retrieval results as JSONL."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Dense semantic retrieval using sentence embeddings."
    )

    parser.add_argument("--passages", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K)

    args = parser.parse_args()

    passages = load_jsonl(args.passages)
    questions = load_jsonl(args.questions)

    print(f"Loaded {len(passages)} passages.")
    print(f"Loaded {len(questions)} questions.")

    # Load the already cached model without internet access.
    model = SentenceTransformer(
        MODEL_NAME,
        local_files_only=True
    )

    results = retrieve(
        passages,
        questions,
        model,
        top_k=args.k
    )

    save_jsonl(results, args.output)


if __name__ == "__main__":
    main()
