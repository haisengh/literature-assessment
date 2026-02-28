"""Unit tests for pipeline stages with mocked LLM client."""
import pytest
from unittest.mock import MagicMock, patch

from litvista.models import Anchor, AnchorRole, Edge, EdgeType
from litvista.pipeline.anchor_extractor import AnchorExtractor
from litvista.pipeline.role_classifier import RoleClassifier
from litvista.pipeline.edge_builder import EdgeBuilder
from litvista.pipeline.lrd_detector import LRDDetector
from litvista.pipeline.chunker import TextChunk


def make_anchor(idx: int, pos: float, role: AnchorRole | None = None) -> Anchor:
    return Anchor(
        id=f"anchor_{idx:04d}",
        text_span=f"Event at position {pos:.2f}",
        chunk_index=0,
        global_position=pos,
        anchor_type="event",
        role=role,
        tension_score=0.5 + pos * 0.3,
        characters_involved=["Alice"],
    )


def make_chunk(index: int, text: str, char_start: int = 0) -> TextChunk:
    return TextChunk(
        index=index,
        text=text,
        extractable_start=0,
        char_start=char_start,
        char_end=char_start + len(text),
    )


class TestAnchorExtractor:
    def test_extract_assigns_global_ids(self):
        mock_client = MagicMock()
        mock_client.call_with_tool.return_value = {
            "anchors": [
                {
                    "text_span": "Elena saw the signal",
                    "anchor_type": "event",
                    "tension_score": 0.7,
                    "characters_involved": ["Elena"],
                    "char_offset": 10,
                },
                {
                    "text_span": "She called Marcus",
                    "anchor_type": "action_reference",
                    "tension_score": 0.5,
                    "characters_involved": ["Elena", "Marcus"],
                    "char_offset": 50,
                },
            ]
        }

        extractor = AnchorExtractor(mock_client)
        chunk = make_chunk(0, "Test text for chunk zero.", char_start=0)
        total_chars = 1000

        anchors = extractor.extract_from_chunks([chunk], total_chars)

        assert len(anchors) == 2
        assert anchors[0].id == "anchor_0000"
        assert anchors[1].id == "anchor_0001"
        assert 0.0 <= anchors[0].global_position <= 1.0
        assert 0.0 <= anchors[1].global_position <= 1.0

    def test_extract_handles_empty_response(self):
        mock_client = MagicMock()
        mock_client.call_with_tool.return_value = {"anchors": []}

        extractor = AnchorExtractor(mock_client)
        chunk = make_chunk(0, "Short text.")
        anchors = extractor.extract_from_chunks([chunk], 100)
        assert anchors == []

    def test_extract_parallel_multiple_chunks(self):
        mock_client = MagicMock()
        mock_client.call_with_tool.return_value = {
            "anchors": [
                {"text_span": "event", "anchor_type": "event", "tension_score": 0.5,
                 "characters_involved": [], "char_offset": 0}
            ]
        }

        extractor = AnchorExtractor(mock_client)
        chunks = [make_chunk(i, f"Chunk {i} text.", char_start=i * 100) for i in range(3)]
        anchors = extractor.extract_from_chunks(chunks, 1000)

        assert len(anchors) == 3
        # All IDs should be sequential
        assert [a.id for a in anchors] == ["anchor_0000", "anchor_0001", "anchor_0002"]


class TestRoleClassifier:
    def test_classify_assigns_roles(self):
        mock_client = MagicMock()
        anchors = [make_anchor(i, i * 0.1) for i in range(5)]

        mock_client.call_with_tool.return_value = {
            "classifications": [
                {"anchor_id": f"anchor_{i:04d}", "role": role, "tension_score": 0.5}
                for i, role in enumerate(["PULSE", "PAUSE", "TENSION", "RESOLUTION", "TRANSITION"])
            ]
        }

        classifier = RoleClassifier(mock_client)
        result = classifier.classify(anchors, "Test Story")

        assert result[0].role == AnchorRole.PULSE
        assert result[1].role == AnchorRole.PAUSE
        assert result[2].role == AnchorRole.TENSION
        assert result[3].role == AnchorRole.RESOLUTION
        assert result[4].role == AnchorRole.TRANSITION

    def test_classify_handles_unknown_role(self):
        mock_client = MagicMock()
        anchors = [make_anchor(0, 0.5)]

        mock_client.call_with_tool.return_value = {
            "classifications": [
                {"anchor_id": "anchor_0000", "role": "INVALID_ROLE", "tension_score": 0.5}
            ]
        }

        classifier = RoleClassifier(mock_client)
        result = classifier.classify(anchors, "Test")
        # Should not crash, role stays None
        assert result[0].role is None


class TestEdgeBuilder:
    def test_build_edges_deduplicates(self):
        mock_client = MagicMock()
        # Return same edge twice (simulating overlap windows)
        mock_client.call_with_tool.return_value = {
            "edges": [
                {"source_id": "anchor_0000", "target_id": "anchor_0001",
                 "edge_type": "causal", "weight": 0.8},
                {"source_id": "anchor_0000", "target_id": "anchor_0001",
                 "edge_type": "sequential", "weight": 0.4},  # duplicate pair
            ]
        }

        anchors = [make_anchor(i, i * 0.1, AnchorRole.PULSE) for i in range(5)]
        builder = EdgeBuilder(mock_client, window=5, step=5)
        edges = builder.build(anchors)

        # Deduplication keeps highest weight
        pairs = [(e.source_id, e.target_id) for e in edges]
        assert len(pairs) == len(set(pairs))  # no duplicates

        matching = [e for e in edges if e.source_id == "anchor_0000" and e.target_id == "anchor_0001"]
        assert len(matching) == 1
        assert matching[0].weight == 0.8  # highest weight wins

    def test_build_filters_invalid_ids(self):
        mock_client = MagicMock()
        mock_client.call_with_tool.return_value = {
            "edges": [
                {"source_id": "anchor_9999", "target_id": "anchor_0001",  # invalid source
                 "edge_type": "causal", "weight": 0.8},
                {"source_id": "anchor_0000", "target_id": "anchor_0001",
                 "edge_type": "sequential", "weight": 0.5},
            ]
        }

        anchors = [make_anchor(i, i * 0.1) for i in range(5)]
        builder = EdgeBuilder(mock_client, window=5, step=5)
        edges = builder.build(anchors)

        # Invalid ID edge should be filtered
        assert all(e.source_id != "anchor_9999" for e in edges)


class TestLRDDetector:
    def test_detect_lrds_marks_is_lrd(self):
        mock_client = MagicMock()
        anchors = [make_anchor(i, i * 0.05) for i in range(15)]

        mock_client.call_with_tool.return_value = {
            "lrd_edges": [
                {"source_id": "anchor_0000", "target_id": "anchor_0010",
                 "lrd_type": "foreshadowing", "weight": 0.9,
                 "description": "Early hint recalled later"},
            ]
        }

        detector = LRDDetector(mock_client, min_distance=5)
        lrd_edges = detector.detect(anchors, "Test Story")

        assert len(lrd_edges) == 1
        assert lrd_edges[0].is_lrd is True
        assert lrd_edges[0].edge_type == EdgeType.LRD

    def test_detect_rejects_close_pairs(self):
        mock_client = MagicMock()
        anchors = [make_anchor(i, i * 0.05) for i in range(15)]

        mock_client.call_with_tool.return_value = {
            "lrd_edges": [
                {"source_id": "anchor_0000", "target_id": "anchor_0002",  # only 2 apart
                 "lrd_type": "callback", "weight": 0.7, "description": "Too close"},
            ]
        }

        detector = LRDDetector(mock_client, min_distance=5)
        lrd_edges = detector.detect(anchors, "Test Story")
        assert len(lrd_edges) == 0  # rejected: distance < min_distance

    def test_detect_returns_empty_for_small_graphs(self):
        mock_client = MagicMock()
        anchors = [make_anchor(i, i * 0.2) for i in range(3)]  # only 3 anchors

        detector = LRDDetector(mock_client, min_distance=5)
        lrd_edges = detector.detect(anchors, "Short")
        assert lrd_edges == []
        mock_client.call_with_tool.assert_not_called()
