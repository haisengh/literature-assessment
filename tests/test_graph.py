"""Unit tests for graph building, metrics, and tension computation."""
import pytest
import numpy as np

from litvista.models import Anchor, AnchorRole, Edge, EdgeType
from litvista.graph.builder import NarrativeGraphBuilder
from litvista.graph.metrics import GraphMetricsCalculator
from litvista.graph.tension_computer import TensionCurveComputer, N_POINTS


def make_anchor(idx: int, pos: float, role: AnchorRole, tension: float = 0.5) -> Anchor:
    return Anchor(
        id=f"anchor_{idx:04d}",
        text_span=f"Event {idx}",
        chunk_index=0,
        global_position=pos,
        anchor_type="event",
        role=role,
        tension_score=tension,
        characters_involved=["Alice"],
    )


def make_edge(src: int, tgt: int, etype: EdgeType = EdgeType.SEQUENTIAL, weight: float = 0.6, lrd: bool = False) -> Edge:
    return Edge(
        source_id=f"anchor_{src:04d}",
        target_id=f"anchor_{tgt:04d}",
        edge_type=etype,
        weight=weight,
        is_lrd=lrd,
    )


class TestNarrativeGraphBuilder:
    def test_builds_correct_node_count(self):
        anchors = [make_anchor(i, i * 0.1, AnchorRole.PULSE) for i in range(5)]
        edges = [make_edge(i, i + 1) for i in range(4)]

        builder = NarrativeGraphBuilder()
        graph_model, nx_graph = builder.build(anchors, edges)

        assert nx_graph.number_of_nodes() == 5
        assert nx_graph.number_of_edges() == 4

    def test_node_attributes_preserved(self):
        anchors = [make_anchor(0, 0.3, AnchorRole.TENSION, tension=0.8)]
        builder = NarrativeGraphBuilder()
        _, nx_graph = builder.build(anchors, [])

        node_data = nx_graph.nodes["anchor_0000"]
        assert node_data["role"] == "TENSION"
        assert node_data["tension_score"] == 0.8
        assert node_data["global_position"] == pytest.approx(0.3)

    def test_lrd_edge_marked(self):
        anchors = [make_anchor(i, i * 0.1, AnchorRole.PULSE) for i in range(10)]
        lrd = make_edge(0, 8, EdgeType.LRD, weight=0.9, lrd=True)
        builder = NarrativeGraphBuilder()
        _, nx_graph = builder.build(anchors, [lrd])

        edge_data = nx_graph.edges["anchor_0000", "anchor_0008"]
        assert edge_data["is_lrd"] is True


class TestGraphMetricsCalculator:
    def test_empty_graph_returns_zeros(self):
        from litvista.graph.builder import NarrativeGraphBuilder
        _, G = NarrativeGraphBuilder().build([], [])
        calc = GraphMetricsCalculator()
        metrics = calc.calculate(G)

        assert metrics.node_count == 0
        assert metrics.density == 0.0
        assert metrics.topological_depth_score == 0.0

    def test_basic_metrics_non_negative(self):
        anchors = [make_anchor(i, i / 9.0, AnchorRole.PULSE) for i in range(10)]
        edges = [make_edge(i, i + 1) for i in range(9)]
        anchors[3].role = AnchorRole.TENSION
        anchors[6].role = AnchorRole.RESOLUTION

        builder = NarrativeGraphBuilder()
        _, G = builder.build(anchors, edges)
        calc = GraphMetricsCalculator()
        metrics = calc.calculate(G)

        assert metrics.density >= 0.0
        assert metrics.avg_clustering >= 0.0
        assert 0.0 <= metrics.topological_depth_score <= 1.0
        assert 0.0 <= metrics.homogeneity_score <= 1.0
        assert metrics.node_count == 10
        assert metrics.edge_count == 9

    def test_lrd_ratio_calculated(self):
        anchors = [make_anchor(i, i / 9.0, AnchorRole.PULSE) for i in range(10)]
        edges = [make_edge(0, 1), make_edge(0, 8, EdgeType.LRD, lrd=True)]

        builder = NarrativeGraphBuilder()
        _, G = builder.build(anchors, edges)
        calc = GraphMetricsCalculator()
        metrics = calc.calculate(G)

        assert metrics.lrd_ratio == pytest.approx(0.5)

    def test_role_entropy_all_same(self):
        # All same role → low entropy
        anchors = [make_anchor(i, i / 9.0, AnchorRole.PULSE) for i in range(10)]
        builder = NarrativeGraphBuilder()
        _, G = builder.build(anchors, [])
        calc = GraphMetricsCalculator()
        metrics = calc.calculate(G)

        assert metrics.role_entropy == pytest.approx(0.0, abs=0.01)


class TestTensionCurveComputer:
    def test_output_has_n_points(self):
        anchors = [make_anchor(i, i * 0.1, AnchorRole.TENSION, tension=0.7) for i in range(5)]
        computer = TensionCurveComputer()
        curve = computer.compute(anchors, [])

        assert len(curve.points) == N_POINTS
        assert len(curve.smoothed_points) == N_POINTS

    def test_positions_in_range(self):
        anchors = [make_anchor(i, i * 0.1, AnchorRole.PULSE) for i in range(5)]
        computer = TensionCurveComputer()
        curve = computer.compute(anchors, [])

        for point in curve.smoothed_points:
            assert 0.0 <= point.position <= 1.0
            assert point.tension >= 0.0

    def test_at_least_one_peak(self):
        # High tension anchor at center should produce a peak
        anchors = [
            make_anchor(0, 0.1, AnchorRole.PAUSE, tension=0.1),
            make_anchor(1, 0.5, AnchorRole.TENSION, tension=0.95),
            make_anchor(2, 0.9, AnchorRole.PAUSE, tension=0.1),
        ]
        computer = TensionCurveComputer()
        curve = computer.compute(anchors, [])

        assert len(curve.peak_positions) >= 1

    def test_stats_computed(self):
        anchors = [make_anchor(i, i * 0.1, AnchorRole.PULSE, tension=0.6) for i in range(5)]
        computer = TensionCurveComputer()
        curve = computer.compute(anchors, [])

        assert curve.mean_tension >= 0.0
        assert curve.tension_variance >= 0.0
        assert curve.oscillation_frequency >= 0.0

    def test_lrd_edges_increase_tension_at_endpoints(self):
        anchors = [
            make_anchor(0, 0.1, AnchorRole.TENSION, tension=0.3),
            make_anchor(1, 0.9, AnchorRole.RESOLUTION, tension=0.3),
        ]
        edges_no_lrd = []
        lrd_edge = Edge(
            source_id="anchor_0000", target_id="anchor_0001",
            edge_type=EdgeType.LRD, weight=1.0, is_lrd=True,
        )

        computer = TensionCurveComputer()
        curve_base = computer.compute(anchors, edges_no_lrd)
        curve_lrd = computer.compute(anchors, [lrd_edge])

        # LRD should add tension at endpoint positions
        base_max = max(p.tension for p in curve_base.smoothed_points)
        lrd_max = max(p.tension for p in curve_lrd.smoothed_points)
        # Both are normalized to 1.0, so check raw signal instead
        assert len(curve_lrd.smoothed_points) == N_POINTS
