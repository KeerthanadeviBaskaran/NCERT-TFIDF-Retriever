import unittest

import numpy as np

from dense_retrieve import retrieve


class MockEmbeddingModel:
    """Mock sentence transformer for testing retrieval logic."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        embeddings = {
            "apple banana fruit": [1.0, 0.0],
            "apple orange fruit": [0.8, 0.2],
            "computer programming python": [0.0, 1.0],
            "banana": [1.0, 0.0],
            "programming": [0.0, 1.0],
            "unknown topic": [0.5, 0.5],
        }

        return np.array([embeddings[text] for text in texts])


class TestDenseRetriever(unittest.TestCase):

    def setUp(self):
        self.passages = [
            {
                "passage_id": "p-b",
                "text": "apple banana fruit",
            },
            {
                "passage_id": "p-a",
                "text": "apple orange fruit",
            },
            {
                "passage_id": "p-c",
                "text": "computer programming python",
            },
        ]
        self.model = MockEmbeddingModel()

    def test_relevant_passage_is_retrieved(self):
        questions = [
            {"question_id": "q1", "question": "banana"}
        ]

        results = retrieve(
            self.passages, questions, self.model, top_k=3
        )

        self.assertEqual(results[0]["passage_ids"][0], "p-b")

    def test_blank_question_returns_empty_list(self):
        questions = [
            {"question_id": "q2", "question": "   "}
        ]

        results = retrieve(
            self.passages, questions, self.model, top_k=3
        )

        self.assertEqual(results[0]["passage_ids"], [])

    def test_none_question_returns_empty_list(self):
        questions = [
            {"question_id": "q5", "question": None}
        ]

        results = retrieve(
            self.passages, questions, self.model, top_k=3
        )

        self.assertEqual(results[0]["passage_ids"], [])

    def test_top_k_limit(self):
        questions = [
            {"question_id": "q3", "question": "banana"}
        ]

        results = retrieve(
            self.passages, questions, self.model, top_k=1
        )

        self.assertEqual(len(results[0]["passage_ids"]), 1)

    def test_deterministic_tie_breaking(self):
        questions = [
            {"question_id": "q4", "question": "unknown topic"}
        ]

        results = retrieve(
            self.passages, questions, self.model, top_k=3
        )

        self.assertEqual(
            results[0]["passage_ids"],
            ["p-a", "p-b", "p-c"],
        )

    def test_invalid_k_raises_error(self):
        with self.assertRaises(ValueError):
            retrieve(self.passages, [], self.model, top_k=0)

    def test_empty_passages_raise_error(self):
        with self.assertRaises(ValueError):
            retrieve([], [], self.model, top_k=3)

    def test_duplicate_passage_ids_raise_error(self):
        duplicate_passages = self.passages + [self.passages[0]]

        with self.assertRaises(ValueError):
            retrieve(
                duplicate_passages, [], self.model, top_k=3
            )


if __name__ == "__main__":
    unittest.main()