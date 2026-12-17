
import unittest
from transformers import AutoTokenizer

from src.chunking.create_chunks import (
    split_into_chunks,
    MODEL_NAME,
    MAX_TOKENS,
    OVERLAP_TOKENS,
)


class TestChunking(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load the tokenizer only once for all tests
        cls.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            use_fast=True
        )

    def test_empty_text_returns_no_chunks(self):
        chunks = split_into_chunks("   \n ", self.tokenizer)

        self.assertEqual(chunks, [])

    def test_short_text_returns_one_chunk(self):
        text = "A short paragraph about diabetes prediction."

        chunks = split_into_chunks(text, self.tokenizer)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], text)

        token_count = len(
            self.tokenizer.encode(
                chunks[0]["text"],
                add_special_tokens=True
            )
        )

        self.assertLessEqual(token_count, MAX_TOKENS)

    def test_long_text_is_split_within_limit(self):
        text = "Random Forest was evaluated in the study. " * 60

        chunks = split_into_chunks(
            text,
            self.tokenizer,
            max_tokens=MAX_TOKENS,
            overlap_tokens=OVERLAP_TOKENS
        )

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            token_count = len(
                self.tokenizer.encode(
                    chunk["text"],
                    add_special_tokens=True
                )
            )

            self.assertLessEqual(token_count, MAX_TOKENS)

    def test_overlapping_chunks_have_overlapping_offsets(self):
        text = "Diabetes prediction uses machine learning. " * 60

        chunks = split_into_chunks(
            text,
            self.tokenizer,
            max_tokens=MAX_TOKENS,
            overlap_tokens=OVERLAP_TOKENS
        )

        self.assertGreater(len(chunks), 1)

        for previous, current in zip(chunks, chunks[1:]):
            self.assertLess(
                current["start_char"],
                previous["end_char"]
            )

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            split_into_chunks(
                "Some text",
                self.tokenizer,
                max_tokens=100,
                overlap_tokens=100
            )


if __name__ == "__main__":
    unittest.main()
