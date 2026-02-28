from enum import Enum
from pydantic import BaseModel, Field


class EdgeType(str, Enum):
    CAUSAL = "causal"
    SEQUENTIAL = "sequential"
    THEMATIC = "thematic"
    CHARACTER = "character"
    CONTRASTIVE = "contrastive"
    LRD = "lrd"  # long-range dependency


class Edge(BaseModel):
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = Field(ge=0.0, le=1.0)
    is_lrd: bool = False
