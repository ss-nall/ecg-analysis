"""Request and response schemas of the CardioLens API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    analysis_id: str
    file_type: Literal["png", "jpeg", "pdf"]
    size_bytes: int
    width_px: int
    height_px: int
    quality_warnings: list[str] = Field(description="Quick checks only; the full check runs during analysis")


class AnalyzeRequest(BaseModel):
    analysis_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    symptoms: list[str] = Field(default_factory=list, max_length=20)
    age: int | None = Field(default=None, ge=0, le=120)
    sex: Literal["male", "female"] | None = None
    page: Literal["limb", "chest"] | None = Field(default=None, description="Only for single-column 6-lead pages")
    explain: bool = True


class TriageRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list, max_length=20)


class StageInfo(BaseModel):
    stage: str
    status: str
    seconds: float | None = None
    error: str | None = None


class AnalysisStatus(BaseModel):
    analysis_id: str
    status: Literal["uploaded", "queued", "running", "complete", "not_assessed", "error"]
    current_stage: str | None = None
    stages: list[StageInfo] = []
    reason: str | None = None
    result: dict[str, Any] | None = None
    files: list[str] = []


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_bundle: str
    detail: str | None = None


class ModelInfo(BaseModel):
    model_bundle: str
    model: str
    members: list[str]
    calibration: str
    categories: list[str]
    thresholds: dict[str, float]
    symptoms: dict[str, str]
    interpretation_version: str
    urgency_rules_version: str
    review_status: str
    intended_use: str
