"""Build networkx DiGraph from NarrativeGraph model."""
import networkx as nx

from ..models.anchor import Anchor
from ..models.edge import Edge
from ..models.graph import NarrativeGraph


class NarrativeGraphBuilder:
    def build(self, anchors: list[Anchor], edges: list[Edge]) -> tuple[NarrativeGraph, nx.DiGraph]:
        """Create both the Pydantic model and networkx graph."""
        graph_model = NarrativeGraph(anchors=anchors, edges=edges)
        nx_graph = self._build_nx(anchors, edges)
        return graph_model, nx_graph

    def _build_nx(self, anchors: list[Anchor], edges: list[Edge]) -> nx.DiGraph:
        G = nx.DiGraph()

        for anchor in anchors:
            G.add_node(
                anchor.id,
                text_span=anchor.text_span,
                role=anchor.role.value if anchor.role else None,
                tension_score=anchor.tension_score,
                global_position=anchor.global_position,
                anchor_type=anchor.anchor_type,
                characters=anchor.characters_involved,
            )

        for edge in edges:
            G.add_edge(
                edge.source_id,
                edge.target_id,
                edge_type=edge.edge_type.value,
                weight=edge.weight,
                is_lrd=edge.is_lrd,
            )

        return G
