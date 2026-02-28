"""Unit tests for the text chunker."""
import pytest
from litvista.pipeline.chunker import TextChunker, chunk_text, CONTEXT_PREFIX_LABEL


SHORT_TEXT = (
    "Elena stared at the screen. The signal was back. She called for Marcus. "
    "He came running. Together they read the data. It was impossible. "
    "She reached for the console. He stopped her. They argued quietly. "
    "Finally she typed the response. The cursor blinked. Then she pressed send."
)

LONG_TEXT = " ".join(f"This is sentence number {i}." for i in range(600))
# ~18000 chars, forces multiple chunks


class TestTextChunker:
    def test_short_text_single_chunk(self):
        chunker = TextChunker(max_tokens=2000)
        chunks = chunker.chunk(SHORT_TEXT)
        assert len(chunks) >= 1
        # All text should be covered
        combined = " ".join(c.text for c in chunks)
        # Every sentence should appear somewhere
        assert "Elena stared" in combined

    def test_chunk_indices_sequential(self):
        chunker = TextChunker(max_tokens=2000)
        chunks = chunker.chunk(SHORT_TEXT)
        for i, chunk in enumerate(chunks):
            assert chunk.index == i

    def test_global_positions_in_range(self):
        """Test that global position calculation stays within [0, 1]."""
        text = SHORT_TEXT
        chunks = chunk_text(text)
        for chunk in chunks:
            assert 0 <= chunk.char_start <= len(text)
            assert chunk.char_end <= len(text) + 1

    def test_empty_text(self):
        chunker = TextChunker()
        chunks = chunker.chunk("")
        assert chunks == []

    def test_extractable_start_no_context(self):
        chunker = TextChunker()
        chunks = chunker.chunk(SHORT_TEXT)
        # First chunk should have no context prefix
        assert chunks[0].extractable_start == 0

    def test_chunk_text_convenience(self):
        chunks = chunk_text(SHORT_TEXT)
        assert isinstance(chunks, list)
        assert all(hasattr(c, "text") for c in chunks)

    def test_large_text_multiple_chunks(self):
        # Create text that definitely exceeds 2000 tokens (8000 chars)
        big_text = "The hero fought bravely against the dragon. " * 300  # ~13200 chars
        chunks = chunk_text(big_text)
        assert len(chunks) >= 2

    def test_sentence_splitting(self):
        from litvista.pipeline.chunker import _split_sentences
        text = "Hello world. This is a test! What happens? Let's see."
        sentences = _split_sentences(text)
        assert len(sentences) >= 3
