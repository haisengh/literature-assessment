"""Graph metrics calculator for narrative topology."""
import math
import logging

import networkx as nx
import numpy as np
from scipy.stats import entropy

from ..models.result import GraphMetrics
from ..models.edge import EdgeType

logger = logging.getLogger(__name__)


class GraphMetricsCalculator:
    def calculate(self, G: nx.DiGraph) -> GraphMetrics:
        if G.number_of_nodes() == 0:
            return self._empty_metrics()

        # Basic metrics
        density = nx.density(G)

        # Clustering on undirected version
        G_undirected = G.to_undirected()
        avg_clustering = nx.average_clustering(G_undirected) if G.number_of_nodes() > 1 else 0.0

        # LRD ratio
        lrd_count = sum(1 for _, _, d in G.edges(data=True) if d.get("is_lrd", False))
        lrd_ratio = lrd_count / G.number_of_edges() if G.number_of_edges() > 0 else 0.0

        # Diameter (on largest weakly connected component)
        try:
            if nx.is_weakly_connected(G):
                diameter = nx.diameter(G_undirected)
            else:
                largest_cc = max(nx.weakly_connected_components(G), key=len)
                subgraph = G_undirected.subgraph(largest_cc)
                diameter = nx.diameter(subgraph)
        except Exception:
            diameter = None

        # Betweenness centrality top-5
        try:
            bc = nx.betweenness_centrality(G, normalized=True)
            top5 = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:5]
        except Exception:
            top5 = []

        # Role entropy
        roles = [d.get("role") for _, d in G.nodes(data=True) if d.get("role")]
        role_entropy = self._compute_entropy(roles)

        # TDS and HS
        norm_diameter = min(1.0, diameter / max(G.number_of_nodes(), 1)) if diameter else 1.0
        tds = (
            0.35 * avg_clustering
            + 0.30 * lrd_ratio
            + 0.20 * role_entropy
            + 0.15 * (1.0 - norm_diameter)
        )

        # Homogeneity score with penalties
        hs = 1.0 - tds
        pause_count = sum(1 for _, d in G.nodes(data=True) if d.get("role") == "PAUSE")
        pause_ratio = pause_count / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
        if pause_ratio > 0.5:
            hs = min(1.0, hs + 0.15)  # penalize: too many PAUSE

        # Check for consecutive same-role runs > 4
        sorted_nodes = sorted(G.nodes(data=True), key=lambda x: G.nodes[x[0]].get("global_position", 0))
        if self._max_consecutive_same_role(sorted_nodes) > 4:
            hs = min(1.0, hs + 0.10)

        return GraphMetrics(
            density=density,
            avg_clustering=avg_clustering,
            lrd_ratio=lrd_ratio,
            diameter=diameter,
            betweenness_top5=top5,
            role_entropy=role_entropy,
            topological_depth_score=max(0.0, min(1.0, tds)),
            homogeneity_score=max(0.0, min(1.0, hs)),
            node_count=G.number_of_nodes(),
            edge_count=G.number_of_edges(),
        )

    def _compute_entropy(self, roles: list[str]) -> float:
        if not roles:
            return 0.0
        counts = {}
        for r in roles:
            counts[r] = counts.get(r, 0) + 1
        probs = np.array(list(counts.values()), dtype=float)
        probs /= probs.sum()
        # Normalize by log(5) since VISTA has 5 roles
        raw_entropy = float(entropy(probs))
        return min(1.0, raw_entropy / math.log(5))

    def _max_consecutive_same_role(self, sorted_nodes: list) -> int:
        max_run = 1
        current_run = 1
        prev_role = None
        for _, data in sorted_nodes:
            role = data.get("role")
            if role and role == prev_role:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1
            prev_role = role
        return max_run

    def _empty_metrics(self) -> GraphMetrics:
        return GraphMetrics(
            density=0.0,
            avg_clustering=0.0,
            lrd_ratio=0.0,
            diameter=None,
            betweenness_top5=[],
            role_entropy=0.0,
            topological_depth_score=0.0,
            homogeneity_score=1.0,
            node_count=0,
            edge_count=0,
        )
