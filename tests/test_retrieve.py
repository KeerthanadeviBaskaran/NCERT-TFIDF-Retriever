
import unittest

from retrieve import retrieve


class TestRetriever(unittest.TestCase):

    def setUp(self):
        self.passages = [
            {
                "passage_id": "p-b",
                "document_id": "doc1",
                "text": "apple banana fruit",
                "source_page_ids": ["page1"]
            },
            {
                "passage_id": "p-a",
                "document_id": "doc2",
                "text": "apple orange fruit",
                "source_page_ids": ["page2"]
            },
            {
                "passage_id": "p-c",
                "document_id": "doc3",
                "text": "computer programming python",
                "source_page_ids": ["page3"]
            }
        ]

    def test_relevant_passage_is_retrieved(self):
        questions = [
            {
                "question_id": "q1",
                "question": "banana"
            }
        ]

        results = retrieve(self.passages, questions, top_k=3)

        self.assertEqual(results[0]["passage_ids"][0], "p-b")

    def test_zero_similarity_passages_are_excluded(self):
        questions = [
            {
                "question_id": "q2",
                "question": "quantum physics"
            }
        ]

        results = retrieve(self.passages, questions, top_k=3)

        self.assertEqual(results[0]["passage_ids"], [])

    def test_top_k_limit(self):
        questions = [
            {
                "question_id": "q3",
                "question": "apple"
            }
        ]

        results = retrieve(self.passages, questions, top_k=1)

        self.assertEqual(len(results[0]["passage_ids"]), 1)

    def test_invalid_k_raises_error(self):
        with self.assertRaises(ValueError):
            retrieve(self.passages, [], top_k=0)

    def test_empty_passages_raise_error(self):
        with self.assertRaises(ValueError):
            retrieve([], [], top_k=3)

    def test_duplicate_passage_ids_raise_error(self):
        duplicate_passages = self.passages + [self.passages[0]]

        with self.assertRaises(ValueError):
            retrieve(duplicate_passages, [], top_k=3)


if __name__ == "__main__":
    unittest.main()
