"""Sentence-level text chunker with overlap tails."""
import re
from dataclasses import dataclass

# Rough token estimate: 1 token ≈ 4 chars
CHARS_PER_TOKEN = 4
MAX_TOKENS_PER_CHUNK = 2000
OVERLAP_SENTENCES = 3
CONTEXT_PREFIX_LABEL = "[CONTEXT - DO NOT EXTRACT]\n"


@dataclass
class TextChunk:
    index: int
    text: str               # includes context prefix if any
    extractable_start: int  # char offset in `text` where extractable content begins
    char_start: int         # global char start of extractable content in original text
    char_end: int           # global char end of extractable content in original text


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences, handling:
    - Ellipses (…, ...)
    - Quoted endings
    - Common abbreviations
    - Chinese/Japanese punctuation

    Uses a marker-substitution approach to avoid variable-length lookbehind
    restrictions in Python's re module.
    """
    # Protect common abbreviations from splitting
    text = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|cf|e\.g|i\.e)\.\s', r'\1<ABBR> ', text)

    # Insert a unique separator after sentence-ending punctuation.
    # Use lambda so we don't put control chars in the replacement string.
    SEP = "\x00"
    marked = re.sub(
        r'([.!?…。！？]["\'\u201d\u2019]?)\s+',
        lambda m: m.group(1) + SEP,
        text,
    )

    # Restore abbreviations and split on separator
    parts = [p.replace('<ABBR>', '.') for p in marked.split(SEP) if p.strip()]
    return parts


def _find_sentence_positions(text: str, sentences: list[str]) -> list[int]:
    """Map each sentence to its character start position in the original text."""
    positions = []
    search_from = 0
    for sent in sentences:
        idx = text.find(sent, search_from)
        if idx == -1:
            idx = search_from
        positions.append(idx)
        search_from = idx + len(sent)
    return positions


class TextChunker:
    def __init__(
        self,
        max_tokens: int = MAX_TOKENS_PER_CHUNK,
        overlap_sentences: int = OVERLAP_SENTENCES,
    ):
        self.max_chars = max_tokens * CHARS_PER_TOKEN
        self.overlap_sentences = overlap_sentences

    def chunk(self, text: str) -> list[TextChunk]:
        sentences = _split_sentences(text)
        if not sentences:
            return []

        positions = _find_sentence_positions(text, sentences)
        chunks: list[TextChunk] = []
        prev_tail: list[str] = []  # last N sentences of the previous chunk

        i = 0
        while i < len(sentences):
            chunk_sentences: list[str] = []
            chunk_start_idx = i

            # Greedily pack sentences into this chunk
            while i < len(sentences):
                candidate = " ".join(chunk_sentences + [sentences[i]])
                if len(candidate) > self.max_chars and chunk_sentences:
                    break
                chunk_sentences.append(sentences[i])
                i += 1

            if not chunk_sentences:
                # Safety: if a single sentence exceeds max, take it anyway
                chunk_sentences = [sentences[i]]
                i += 1

            # Build chunk text with optional context prefix
            if prev_tail:
                prefix = CONTEXT_PREFIX_LABEL + " ".join(prev_tail) + "\n\n"
                extractable_start = len(prefix)
                body = " ".join(chunk_sentences)
                chunk_text = prefix + body
            else:
                chunk_text = " ".join(chunk_sentences)
                extractable_start = 0

            # Global char range of extractable content
            char_start = positions[chunk_start_idx]
            last_sent_idx = chunk_start_idx + len(chunk_sentences) - 1
            char_end = positions[last_sent_idx] + len(sentences[last_sent_idx])

            chunks.append(TextChunk(
                index=len(chunks),
                text=chunk_text,
                extractable_start=extractable_start,
                char_start=char_start,
                char_end=char_end,
            ))

            # Save tail for next chunk's context
            prev_tail = chunk_sentences[-self.overlap_sentences:]

        return chunks


def chunk_text(text: str, max_tokens: int = MAX_TOKENS_PER_CHUNK) -> list[TextChunk]:
    """Convenience function to chunk text."""
    return TextChunker(max_tokens=max_tokens).chunk(text)
