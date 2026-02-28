"""Unit tests for data models."""
import pytest
from pydantic import ValidationError

from litvista.models import (
    Anchor, AnchorRole, Edge, EdgeType, NarrativeGraph,
    TensionCurve, TensionPoint, ProblemZone,
    AnalysisResult, GraphMetrics, Recommendation,
)


class TestAnchor:
    def test_valid_anchor(self):
        anchor = Anchor(
            id="anchor_0001",
            text_span="Elena stared at the transmission log",
            chunk_index=0,
            global_position=0.05,
            anchor_type="event",
            role=AnchorRole.TENSION,
            tension_score=0.7,
            characters_involved=["Elena"],
        )
        assert anchor.id == "anchor_0001"
        assert anchor.role == AnchorRole.TENSION

    def test_global_position_bounds(self):
        with pytest.raises(ValidationError):
            Anchor(
                id="a", text_span="x", chunk_index=0,
                global_position=1.5,  # out of range
                anchor_type="event", tension_score=0.5,
            )

    def test_tension_score_bounds(self):
        with pytest.raises(ValidationError):
            Anchor(
                id="a", text_span="x", chunk_index=0,
                global_position=0.5,
                anchor_type="event", tension_score=-0.1,  # negative
            )

    def test_no_role_default(self):
        anchor = Anchor(
            id="a", text_span="x", chunk_index=0,
            global_position=0.1, anchor_type="event", tension_score=0.3,
        )
        assert anchor.role is None
        assert anchor.characters_involved == []


class TestEdge:
    def test_valid_edge(self):
        edge = Edge(
            source_id="anchor_0001",
            target_id="anchor_0002",
            edge_type=EdgeType.CAUSAL,
            weight=0.8,
        )
        assert edge.is_lrd is False
        assert edge.edge_type == EdgeType.CAUSAL

    def test_lrd_edge(self):
        edge = Edge(
            source_id="anchor_0001",
            target_id="anchor_0010",
            edge_type=EdgeType.LRD,
            weight=0.6,
            is_lrd=True,
        )
        assert edge.is_lrd is True

    def test_weight_bounds(self):
        with pytest.raises(ValidationError):
            Edge(
                source_id="a", target_id="b",
                edge_type=EdgeType.SEQUENTIAL,
                weight=1.5,  # out of range
            )


class TestNarrativeGraph:
    def test_empty_graph(self):
        graph = NarrativeGraph(anchors=[], edges=[])
        assert len(graph.anchors) == 0
        assert len(graph.edges) == 0

    def test_graph_with_data(self):
        anchor = Anchor(
            id="anchor_0000", text_span="test", chunk_index=0,
            global_position=0.5, anchor_type="event", tension_score=0.5,
        )
        edge = Edge(
            source_id="anchor_0000", target_id="anchor_0001",
            edge_type=EdgeType.SEQUENTIAL, weight=0.5,
        )
        graph = NarrativeGraph(anchors=[anchor], edges=[edge])
        assert len(graph.anchors) == 1
        assert len(graph.edges) == 1


class TestTensionCurve:
    def _make_points(self, n=10):
        return [TensionPoint(position=i / (n - 1), tension=0.5) for i in range(n)]

    def test_valid_tension_curve(self):
        points = self._make_points()
        curve = TensionCurve(
            points=points,
            smoothed_points=points,
            peak_positions=[0.3, 0.7],
            trough_positions=[0.5],
            mean_tension=0.5,
            tension_variance=0.1,
            oscillation_frequency=2.0,
        )
        assert len(curve.peak_positions) == 2
        assert curve.problem_zones == []


class TestGraphMetrics:
    def test_valid_metrics(self):
        m = GraphMetrics(
            density=0.3,
            avg_clustering=0.5,
            lrd_ratio=0.1,
            diameter=5,
            betweenness_top5=[("anchor_0000", 0.8)],
            role_entropy=0.75,
            topological_depth_score=0.65,
            homogeneity_score=0.35,
            node_count=20,
            edge_count=15,
        )
        assert m.topological_depth_score == 0.65

    def test_none_diameter(self):
        m = GraphMetrics(
            density=0.0, avg_clustering=0.0, lrd_ratio=0.0,
            diameter=None, betweenness_top5=[], role_entropy=0.0,
            topological_depth_score=0.0, homogeneity_score=1.0,
            node_count=0, edge_count=0,
        )
        assert m.diameter is None
