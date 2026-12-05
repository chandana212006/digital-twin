"""Pydantic schemas for REST and WebSocket endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


StatusLiteral = Literal[
    "WARMING_UP",
    "UNAVAILABLE",
    "NORMAL",
    "THERMAL",
    "LUBRICATION",
    "VIBRATION",
]


class HealthResponse(BaseModel):
    status: str
    model_variant: str
    model_loaded: bool
    mock_mode: bool
    data_notice: str
    model_notice: str
    probabilities_calibrated: bool
    limits_configured: bool


class RunSummary(BaseModel):
    run_id: str
    engine_id: int
    split: str
    scenario: str
    mission_class: int
    mission_label: str
    onset_s: int
    duration_s: int
    severity: float
    ambient_initial_c: float
    noise_factor: float
    featured: bool
    featured_role: Optional[str] = None


class RunsListResponse(BaseModel):
    data_notice: str
    featured_test: dict[str, int]
    featured_robustness: dict[str, int]
    training_ranges: dict[str, dict[str, float]]
    runs: list[RunSummary]


class MissionSegment(BaseModel):
    name: str = Field(default="Segment", max_length=64)
    duration_s: int = Field(ge=5, le=1800)
    rpm: float = Field(ge=500, le=7000)
    map_inhg: float = Field(ge=5.0, le=45.0)
    ambient_c: float = Field(ge=-40.0, le=65.0)


class MissionRequest(BaseModel):
    segments: list[MissionSegment] = Field(min_length=1, max_length=20)
    initial_temp_c: Optional[float] = None


class MissionWarning(BaseModel):
    segment_index: int
    segment_name: str
    field: str
    value: float
    train_min: float
    train_max: float
    message: str


class MissionResponse(BaseModel):
    badge: str = "EXPERIMENTAL"
    notice: str = "Healthy engine only; long free-run forecasts are not validated."
    data_notice: str = "All data is SYNTHETIC and output is ADVISORY ONLY."
    duration_s: int
    warnings: list[MissionWarning]
    limits: dict[str, Optional[float]]
    limits_configured: bool
    series: dict[str, list[Optional[float]]]
    margins: dict[str, Any]


class TelemetrySample(BaseModel):
    run_id: str
    t: int
    duration_s: int
    status: StatusLiteral
    warm_up: bool
    data_quality: str
    observed: dict[str, Optional[float]]
    expected_1s: dict[str, Optional[float]]
    expected_15s: dict[str, Optional[float]]
    residual: dict[str, Optional[float]]
    residual_15s: dict[str, Optional[float]]
    residual_z: dict[str, Optional[float]]
    residual_z_15s: dict[str, Optional[float]]
    global_scores: Optional[dict[str, Optional[float]]]
    specialist_scores: Optional[dict[str, Optional[float]]]
    fused_scores: Optional[dict[str, Optional[float]]]
    m4_class: Optional[int]
    m5_class: Optional[int]
    m4_alarm_starts: int
    m5_alarm_starts: int
    cusum: Optional[dict[str, Any]]
    health: Optional[dict[str, Optional[float]]]
    time_to_limit: Optional[dict[str, Any]]
    advisory: dict[str, Any]
    latency_ms: float
    probabilities_calibrated: bool = False
    mock_mode: bool = False
    truth: Optional[dict[str, Any]] = None
