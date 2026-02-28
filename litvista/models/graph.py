from pydantic import BaseModel
from .anchor import Anchor
from .edge import Edge


class NarrativeGraph(BaseModel):
    anchors: list[Anchor]
    edges: list[Edge]
