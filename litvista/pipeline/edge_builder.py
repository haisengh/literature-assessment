"""Build narrative edges using sliding window over anchors (parallel)."""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..llm.client import AnthropicClient
from ..llm.schema import BUILD_EDGES_TOOL
from ..llm.prompts import EDGE_SYSTEM_PROMPT, build_edge_user_message
from ..models.anchor import Anchor
from ..models.edge import Edge, EdgeType

logger = logging.getLogger(__name__)

WINDOW_SIZE = 10
STEP_SIZE = 5
MAX_WORKERS = 3


class EdgeBuilder:
    def __init__(self, client: AnthropicClient, window: int = WINDOW_SIZE, step: int = STEP_SIZE):
        self.client = client
        self.window = window
        self.step = step

    def build(self, anchors: list[Anchor]) -> list[Edge]:
        """Build edges across all windows in parallel, deduplicate results."""
        if len(anchors) < 2:
            return []

        windows = self._create_windows(anchors)
        all_edges: list[Edge] = []

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(self._build_window, window): i
                for i, window in enumerate(windows)
            }
            for future in as_completed(futures):
                window_idx = futures[future]
                try:
                    edges = future.result()
                    all_edges.extend(edges)
                    logger.debug("Window %d: built %d edges", window_idx, len(edges))
                except Exception as e:
                    logger.error("Window %d edge building failed: %s", window_idx, e)

        return self._deduplicate(all_edges)

    def _create_windows(self, anchors: list[Anchor]) -> list[list[Anchor]]:
        windows = []
        for start in range(0, len(anchors), self.step):
            window = anchors[start : start + self.window]
            if len(window) >= 2:
                windows.append(window)
        return windows

    def _build_window(self, window: list[Anchor]) -> list[Edge]:
        anchor_dicts = [
            {
                "id": a.id,
                "global_position": a.global_position,
                "text_span": a.text_span,
                "role": a.role.value if a.role else None,
                "tension_score": a.tension_score,
            }
            for a in window
        ]

        raw = self.client.call_with_tool(
            tool_name="build_edges",
            tool_definition=BUILD_EDGES_TOOL,
            system_prompt=EDGE_SYSTEM_PROMPT,
            user_message=build_edge_user_message(anchor_dicts),
        )

        valid_ids = {a.id for a in window}
        edges = []
        for item in raw.get("edges", []):
            src, tgt = item["source_id"], item["target_id"]
            if src not in valid_ids or tgt not in valid_ids:
                logger.debug("Skipping edge with invalid anchor ids: %s→%s", src, tgt)
                continue
            if src == tgt:
                continue
            try:
                edge = Edge(
                    source_id=src,
                    target_id=tgt,
                    edge_type=EdgeType(item["edge_type"]),
                    weight=float(item["weight"]),
                    is_lrd=False,
                )
                edges.append(edge)
            except Exception as e:
                logger.debug("Invalid edge data: %s", e)
        return edges

    def _deduplicate(self, edges: list[Edge]) -> list[Edge]:
        """Keep the highest-weight edge for each (source, target) pair."""
        best: dict[tuple[str, str], Edge] = {}
        for edge in edges:
            key = (edge.source_id, edge.target_id)
            if key not in best or edge.weight > best[key].weight:
                best[key] = edge
        return list(best.values())
