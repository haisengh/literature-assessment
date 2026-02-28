"""Classify all anchors into VISTA roles in a single global LLM call."""
import logging

from ..llm.client import AnthropicClient
from ..llm.schema import CLASSIFY_ANCHORS_TOOL
from ..llm.prompts import ROLE_SYSTEM_PROMPT, build_role_user_message
from ..models.anchor import Anchor, AnchorRole

logger = logging.getLogger(__name__)

MAX_ANCHORS_PER_CALL = 60  # max anchors per single classify call


class RoleClassifier:
    def __init__(self, client: AnthropicClient):
        self.client = client

    def classify(self, anchors: list[Anchor], title: str) -> list[Anchor]:
        """Assign VISTA roles to all anchors. Handles batching if needed."""
        if not anchors:
            return anchors

        if len(anchors) <= MAX_ANCHORS_PER_CALL:
            return self._classify_batch(anchors, title)

        # Split into batches with overlap context
        classified = []
        for i in range(0, len(anchors), MAX_ANCHORS_PER_CALL):
            batch = anchors[i : i + MAX_ANCHORS_PER_CALL]
            classified.extend(self._classify_batch(batch, title))
        return classified

    def _classify_batch(self, anchors: list[Anchor], title: str) -> list[Anchor]:
        anchors_summary = [
            {
                "id": a.id,
                "global_position": a.global_position,
                "text_span": a.text_span,
                "anchor_type": a.anchor_type,
                "tension_score": a.tension_score,
            }
            for a in anchors
        ]

        raw = self.client.call_with_tool(
            tool_name="classify_anchors",
            tool_definition=CLASSIFY_ANCHORS_TOOL,
            system_prompt=ROLE_SYSTEM_PROMPT,
            user_message=build_role_user_message(anchors_summary, title),
        )

        # Build lookup from anchor_id -> classification
        lookup: dict[str, dict] = {}
        for cls in raw.get("classifications", []):
            lookup[cls["anchor_id"]] = cls

        # Apply classifications
        anchor_map = {a.id: a for a in anchors}
        for anchor_id, cls in lookup.items():
            if anchor_id in anchor_map:
                anchor = anchor_map[anchor_id]
                try:
                    anchor.role = AnchorRole(cls["role"])
                except ValueError:
                    logger.warning("Invalid role '%s' for anchor %s", cls["role"], anchor_id)
                anchor.tension_score = float(cls.get("tension_score", anchor.tension_score))

        unclassified = [a.id for a in anchors if a.role is None]
        if unclassified:
            logger.warning("Anchors without role after classification: %s", unclassified)

        return anchors
