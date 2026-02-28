"""Extract narrative anchors from text chunks using LLM (parallel)."""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..llm.client import AnthropicClient
from ..llm.schema import EXTRACT_ANCHORS_TOOL
from ..llm.prompts import ANCHOR_SYSTEM_PROMPT, build_anchor_user_message
from ..models.anchor import Anchor
from .chunker import TextChunk

logger = logging.getLogger(__name__)

MAX_WORKERS = 3  # parallel LLM calls


class AnchorExtractor:
    def __init__(self, client: AnthropicClient):
        self.client = client

    def extract_from_chunks(
        self,
        chunks: list[TextChunk],
        total_chars: int,
    ) -> list[Anchor]:
        """Extract anchors from all chunks in parallel. Returns globally ordered anchor list."""
        all_anchors: list[Anchor] = []
        anchor_global_idx = 0

        results: dict[int, list[Anchor]] = {}

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_chunk = {
                executor.submit(self._extract_chunk, chunk, total_chars): chunk
                for chunk in chunks
            }
            for future in as_completed(future_to_chunk):
                chunk = future_to_chunk[future]
                try:
                    anchors = future.result()
                    results[chunk.index] = anchors
                    logger.info("Chunk %d: extracted %d anchors", chunk.index, len(anchors))
                except Exception as e:
                    logger.error("Chunk %d extraction failed: %s", chunk.index, e)
                    results[chunk.index] = []

        # Merge in order, assign global IDs
        for chunk_idx in sorted(results.keys()):
            for anchor in results[chunk_idx]:
                anchor.id = f"anchor_{anchor_global_idx:04d}"
                all_anchors.append(anchor)
                anchor_global_idx += 1

        return all_anchors

    def _extract_chunk(self, chunk: TextChunk, total_chars: int) -> list[Anchor]:
        raw = self.client.call_with_tool(
            tool_name="extract_anchors",
            tool_definition=EXTRACT_ANCHORS_TOOL,
            system_prompt=ANCHOR_SYSTEM_PROMPT,
            user_message=build_anchor_user_message(chunk.text, chunk.index),
        )

        anchors = []
        for item in raw.get("anchors", []):
            # Compute global position
            char_offset = item.get("char_offset", 0)
            # char_offset is relative to extractable portion of chunk
            global_char = chunk.char_start + char_offset
            global_position = min(1.0, max(0.0, global_char / total_chars))

            anchor = Anchor(
                id="",  # will be assigned after merge
                text_span=item["text_span"],
                chunk_index=chunk.index,
                global_position=global_position,
                anchor_type=item["anchor_type"],
                role=None,
                tension_score=float(item["tension_score"]),
                characters_involved=item.get("characters_involved", []),
            )
            anchors.append(anchor)

        # Sort by char_offset within chunk
        anchors.sort(key=lambda a: a.global_position)
        return anchors
