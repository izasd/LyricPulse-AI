"""Load and validate the precomputed lexical-similarity artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


DEFAULT_SIMILARITY_ARTIFACT = Path(__file__).with_name("lexical_similarity_v1.json")


class SimilarityArtifactError(RuntimeError):
    def __init__(self, code: str, public_message: str) -> None:
        super().__init__(public_message)
        self.code = code
        self.public_message = public_message


class SimilaritySource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_sha256: str
    manifest_sha256: str
    split: Literal["development"]
    documents: int = Field(gt=0)
    genres: int = Field(gt=1)
    ignored_test_rows: int = Field(ge=0)
    development_ids_sha256: str


class VectorizerConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analyzer: Literal["word"]
    ngram_range: tuple[int, int]
    min_df: int
    max_df: float
    max_features: int
    sublinear_tf: bool
    norm: Literal["l2"]


class SimilarityMethod(BaseModel):
    model_config = ConfigDict(extra="forbid")

    representation: str
    aggregation: str
    metric: str
    vectorizer: VectorizerConfiguration
    vocabulary_size: int = Field(gt=0)


class SimilarityPair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    genre_a: str
    genre_b: str
    similarity: float = Field(ge=0.0, le=1.0)


class SimilarityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    artifact_id: str
    source: SimilaritySource
    method: SimilarityMethod
    genres: list[str]
    documents_by_genre: dict[str, int]
    matrix: list[list[float]]
    ranking: list[SimilarityPair]
    notice: str

    @model_validator(mode="after")
    def validate_matrix(self) -> "SimilarityResponse":
        size = len(self.genres)
        if size != self.source.genres or size != 9:
            raise ValueError("similarity artifact must contain the nine benchmark genres")
        if len(set(self.genres)) != size:
            raise ValueError("similarity artifact contains duplicate genres")
        if set(self.documents_by_genre) != set(self.genres):
            raise ValueError("document counts do not match the matrix genres")
        if sum(self.documents_by_genre.values()) != self.source.documents:
            raise ValueError("document counts do not match the source total")
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            raise ValueError("similarity matrix has an invalid shape")
        for row_index, row in enumerate(self.matrix):
            for column_index, value in enumerate(row):
                if not 0.0 <= value <= 1.0:
                    raise ValueError("similarity values must be between zero and one")
                if abs(value - self.matrix[column_index][row_index]) > 1e-6:
                    raise ValueError("similarity matrix must be symmetric")
            if abs(row[row_index] - 1.0) > 1e-6:
                raise ValueError("similarity matrix diagonal must equal one")
        return self


def load_similarity_artifact(
    path: Path = DEFAULT_SIMILARITY_ARTIFACT,
) -> SimilarityResponse:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError as error:
        raise SimilarityArtifactError(
            "similarity_unavailable",
            "A analise de similaridade lexical nao esta disponivel.",
        ) from error
    try:
        return SimilarityResponse.model_validate_json(payload)
    except ValidationError as error:
        raise SimilarityArtifactError(
            "similarity_invalid",
            "O artefato de similaridade lexical e invalido.",
        ) from error
