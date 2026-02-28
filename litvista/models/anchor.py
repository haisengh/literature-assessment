from enum import Enum
from pydantic import BaseModel, Field


class AnchorRole(str, Enum):
    PULSE = "PULSE"
    PAUSE = "PAUSE"
    TENSION = "TENSION"
    RESOLUTION = "RESOLUTION"
    TRANSITION = "TRANSITION"


class Anchor(BaseModel):
    id: str  # e.g. "anchor_0042"
    text_span: str
    chunk_index: int
    global_position: float = Field(ge=0.0, le=1.0)  # normalized 0.0–1.0
    anchor_type: str  # event / action_reference / state_change
    role: AnchorRole | None = None
    tension_score: float = Field(ge=0.0, le=1.0)
    characters_involved: list[str] = Field(default_factory=list)
