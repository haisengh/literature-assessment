from pydantic import BaseModel, Field


class TensionPoint(BaseModel):
    position: float = Field(ge=0.0, le=1.0)
    tension: float = Field(ge=0.0)


class ProblemZone(BaseModel):
    zone_type: str  # "plateau" or "spike"
    start: float
    end: float
    severity: str  # "high" / "medium" / "low"
    description: str


class TensionCurve(BaseModel):
    points: list[TensionPoint]
    smoothed_points: list[TensionPoint]
    peak_positions: list[float]
    trough_positions: list[float]
    mean_tension: float
    tension_variance: float
    oscillation_frequency: float  # peaks per unit length
    problem_zones: list[ProblemZone] = Field(default_factory=list)
