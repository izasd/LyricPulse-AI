"""Load and validate approved aggregate experimental results."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


DEFAULT_EVALUATION_ARTIFACT = Path(__file__).with_name("experimental_evaluation_v1.json")
EXPECTED_MODEL_IDS = {
    "logreg_tfidf",
    "svm_linear_tfidf",
    "cnn",
    "bilstm_random",
    "bilstm_glove",
    "bertimbau_full",
}


class EvaluationArtifactError(RuntimeError):
    def __init__(self, code: str, public_message: str) -> None:
        super().__init__(public_message)
        self.code = code
        self.public_message = public_message


class EvaluationSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_id: str
    output_manifest_sha256: str
    split: Literal["frozen_test"]
    rows: int = Field(gt=0)
    groups: int = Field(gt=0)
    used_for_selection: Literal[False]
    audit_all_checks_passed: Literal[True]


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: float = Field(ge=0.0, le=1.0)
    precision_macro: float = Field(ge=0.0, le=1.0)
    recall_macro: float = Field(ge=0.0, le=1.0)
    f1_macro: float = Field(ge=0.0, le=1.0)
    f1_weighted: float = Field(ge=0.0, le=1.0)


class PerClassMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_macro_component: float = Field(ge=0.0, le=1.0)
    support: int = Field(gt=0)


class ConfusionDirection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actual: str
    predicted: str
    count: int = Field(gt=0)
    rate: float = Field(gt=0.0, le=1.0)


class ModelEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_configuration: str
    metrics: EvaluationMetrics
    per_class: dict[str, PerClassMetrics]
    confusion_matrix: list[list[int]]
    normalized_confusion_matrix: list[list[float]]
    top_confusions: list[ConfusionDirection]
    source_sha256: dict[str, str]


class EvaluationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    artifact_id: str
    source: EvaluationSource
    labels: list[str]
    models: dict[str, ModelEvaluation]
    notice: str

    @model_validator(mode="after")
    def validate_results(self) -> "EvaluationResponse":
        size = len(self.labels)
        if size != 9 or len(set(self.labels)) != size:
            raise ValueError("evaluation artifact must contain nine unique labels")
        if set(self.models) != EXPECTED_MODEL_IDS:
            raise ValueError("evaluation artifact model catalog is incomplete")
        for model in self.models.values():
            if set(model.per_class) != set(self.labels):
                raise ValueError("per-class metrics do not match evaluation labels")
            matrices = (model.confusion_matrix, model.normalized_confusion_matrix)
            if any(
                len(matrix) != size or any(len(row) != size for row in matrix)
                for matrix in matrices
            ):
                raise ValueError("confusion matrix has an invalid shape")
            if sum(sum(row) for row in model.confusion_matrix) != self.source.rows:
                raise ValueError("confusion matrix does not match the frozen-test size")
            for row in model.normalized_confusion_matrix:
                if abs(sum(row) - 1.0) > 1e-5:
                    raise ValueError("normalized confusion-matrix rows must sum to one")
        return self


def load_evaluation_artifact(
    path: Path = DEFAULT_EVALUATION_ARTIFACT,
) -> EvaluationResponse:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError as error:
        raise EvaluationArtifactError(
            "evaluation_unavailable",
            "Os resultados experimentais agregados nao estao disponiveis.",
        ) from error
    try:
        return EvaluationResponse.model_validate_json(payload)
    except ValidationError as error:
        raise EvaluationArtifactError(
            "evaluation_invalid",
            "O artefato de resultados experimentais e invalido.",
        ) from error
