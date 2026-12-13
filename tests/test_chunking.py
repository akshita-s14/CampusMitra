"""Unit tests for chunking logic in rag.py."""

import unittest

from rag import chunk_text


class TestChunking(unittest.TestCase):
    """Tests for word-based chunk_text with overlap."""

    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\t  "), [])

    def test_chunk_size_and_overlap(self) -> None:
        words = [f"w{i}" for i in range(10)]
        text = " ".join(words)
        chunks = chunk_text(text, size=4, overlap=2)
        self.assertEqual(
            chunks,
            [
                "w0 w1 w2 w3",
                "w2 w3 w4 w5",
                "w4 w5 w6 w7",
                "w6 w7 w8 w9",
            ],
        )

    def test_short_text_single_chunk(self) -> None:
        chunks = chunk_text("hello world", size=10, overlap=2)
        self.assertEqual(chunks, ["hello world"])


if __name__ == "__main__":
    unittest.main()
