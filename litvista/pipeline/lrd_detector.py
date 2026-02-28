"""Detect long-range dependencies via a single global LLM call."""
import logging

from ..llm.client import AnthropicClient
from ..llm.schema import DETECT_LRDS_TOOL
from ..llm.prompts import LRD_SYSTEM_PROMPT, build_lrd_user_message
from ..models.anchor import Anchor
from ..models.edge import Edge, EdgeType

logger = logging.getLogger(__name__)

MIN_DISTANCE = 5  # minimum anchor index gap to qualify as LRD


class LRDDetector:
    def __init__(self, client: AnthropicClient, min_distance: int = MIN_DISTANCE):
        self.client = client
        self.min_distance = min_distance

    def detect(self, anchors: list[Anchor], title: str) -> list[Edge]:
        """Detect LRDs across the entire anchor list in one global call."""
        if len(anchors) < self.min_distance + 1:
            return []

        anchors_summary = [
            {
                "id": a.id,
                "global_position": a.global_position,
                "text_span": a.text_span,
                "role": a.role.value if a.role else None,
                "anchor_type": a.anchor_type,
            }
            for a in anchors
        ]

        raw = self.client.call_with_tool(
            tool_name="detect_lrds",
            tool_definition=DETECT_LRDS_TOOL,
            system_prompt=LRD_SYSTEM_PROMPT,
            user_message=build_lrd_user_message(anchors_summary, title),
        )

        # Build index map for distance checking
        index_map = {a.id: i for i, a in enumerate(anchors)}
        valid_ids = set(index_map.keys())

        lrd_edges = []
        for item in raw.get("lrd_edges", []):
            src, tgt = item["source_id"], item["target_id"]
            if src not in valid_ids or tgt not in valid_ids:
                logger.debug("LRD: invalid anchor ids %s→%s", src, tgt)
                continue

            distance = abs(index_map[tgt] - index_map[src])
            if distance < self.min_distance:
                logger.debug("LRD: distance %d < min %d, skipping %s→%s", distance, self.min_distance, src, tgt)
                continue

            try:
                edge = Edge(
                    source_id=src,
                    target_id=tgt,
                    edge_type=EdgeType.LRD,
                    weight=float(item["weight"]),
                    is_lrd=True,
                )
                lrd_edges.append(edge)
            except Exception as e:
                logger.debug("Invalid LRD edge: %s", e)

        logger.info("Detected %d long-range dependencies", len(lrd_edges))
        return lrd_edges
