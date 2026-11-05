"""Typed request and response contracts exposed through OpenAPI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_LYRICS_CHARACTERS = 50_000
INTERPRETATION_WARNINGS = (
    "Os escores sao estimativas produzidas pelo modelo.",
    "Generos musicais podem se sobrepor.",
    "Uma letra isolada nao determina de forma definitiva o genero musical.",
)
METRICS_NOTICE = (
    "Metricas obtidas na avaliacao experimental documentada; "
    "nao garantem o desempenho para uma nova letra."
)


class ClassifyRequest(BaseModel):
    """The lyrics text is the classifier's only accepted feature."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    lyrics: str = Field(
        strict=True,
        min_length=1,
        max_length=MAX_LYRICS_CHARACTERS,
        description="Texto da letra em portugues brasileiro.",
    )
    model_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        pattern=r"^[a-z0-9_]+$",
        description="Modelo do catalogo. Quando omitido, usa o modelo recomendado.",
    )

    @field_validator("lyrics")
    @classmethod
    def reject_blank_lyrics(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("lyrics must contain a non-whitespace character")
        return value


class ModelIdentity(BaseModel):
    id: str
    name: str
    version: str
    score_type: Literal["probability", "decision_score"]


class ClassifyResponse(BaseModel):
    predicted_genre: str
    scores: dict[str, float]
    score_type: Literal["probability", "decision_score"]
    model: ModelIdentity
    warnings: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_ready: bool
    model_version: str | None = None
    error_code: str | None = None


class ModelResponse(BaseModel):
    id: str
    name: str
    version: str
    experiment_id: str
    artifact_type: str
    family: str
    output_kind: Literal["probability", "decision_score"]
    ensemble_method: str
    recommended: bool
    available: bool
    description: str
    members: int
    classes: list[str]
    metrics: dict[str, float]
    metrics_notice: str
    max_lyrics_characters: int
    warnings: list[str]


class ModelsResponse(BaseModel):
    default_model_id: str
    models: list[ModelResponse]


class ValidationIssue(BaseModel):
    field: str
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[ValidationIssue] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorDetail
