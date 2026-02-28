from pydantic import BaseModel, Field
from .anchor import Anchor, AnchorRole
from .edge import Edge
from .graph import NarrativeGraph
from .tension import TensionCurve


class GraphMetrics(BaseModel):
    density: float
    avg_clustering: float
    lrd_ratio: float
    diameter: int | None  # None if disconnected
    betweenness_top5: list[tuple[str, float]]  # (anchor_id, score)
    role_entropy: float
    topological_depth_score: float  # TDS 0–1
    homogeneity_score: float  # HS 0–1
    node_count: int
    edge_count: int


class Recommendation(BaseModel):
    category: str  # e.g. "tension_management", "pacing", "structure"
    priority: str  # "high" / "medium" / "low"
    position_hint: float | None  # narrative position 0–1 where issue occurs
    description: str
    suggestion: str


class AnalysisResult(BaseModel):
    title: str
    total_chars: int
    chunk_count: int
    anchor_count: int
    edge_count: int
    graph: NarrativeGraph
    metrics: GraphMetrics
    tension_curve: TensionCurve
    recommendations: list[Recommendation] = Field(default_factory=list)
    role_distribution: dict[str, int] = Field(default_factory=dict)
