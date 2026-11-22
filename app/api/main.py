"""FastAPI application and the versioned classification contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.analytics import (
    EvaluationArtifactError,
    EvaluationResponse,
    SimilarityArtifactError,
    SimilarityResponse,
    load_evaluation_artifact,
    load_similarity_artifact,
)
from app.config import Settings
from app.inference import (
    ModelRegistry,
    ModelSetupError,
    PredictionError,
    load_registry,
    predict,
)
from app.inference.manifest import EnsembleManifest
from app.ui import mount_ui

from .schemas import (
    INTERPRETATION_WARNINGS,
    MAX_LYRICS_CHARACTERS,
    METRICS_NOTICE,
    ClassifyRequest,
    ClassifyResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelIdentity,
    ModelResponse,
    ModelsResponse,
    ValidationIssue,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application whose model is loaded once during startup."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.registry = None
        application.state.model_error = None
        application.state.similarity = None
        application.state.similarity_error = None
        application.state.evaluation = None
        application.state.evaluation_error = None
        try:
            application.state.registry = load_registry(settings)
        except ModelSetupError as error:
            application.state.model_error = error
        try:
            application.state.similarity = load_similarity_artifact()
        except SimilarityArtifactError as error:
            application.state.similarity_error = error
        try:
            application.state.evaluation = load_evaluation_artifact()
        except EvaluationArtifactError as error:
            application.state.evaluation_error = error
        yield

    application = FastAPI(
        title="LyricPulse AI API",
        version="1.0.0",
        description=(
            "Classificação experimental de gêneros musicais brasileiros "
            "usando somente o texto da letra."
        ),
        lifespan=lifespan,
        # /docs is served by mount_ui with local Swagger UI files (no CDN).
        docs_url=None,
        redoc_url=None,
    )
    application.add_exception_handler(
        RequestValidationError,
        _request_validation_handler,
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        tags=["service"],
        summary="Informa se a API e o modelo estão prontos",
    )
    def health(request: Request) -> HealthResponse | JSONResponse:
        registry = _registry_from(request)
        if registry is None:
            error = _model_error_from(request)
            response = HealthResponse(
                status="unavailable",
                model_ready=False,
                error_code=error.code,
            )
            return JSONResponse(status_code=503, content=response.model_dump())
        return HealthResponse(
            status="ok",
            model_ready=True,
            model_version=registry.manifests[registry.default_model_id].name,
        )

    @application.get(
        "/v1/model",
        response_model=ModelResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["model"],
        summary="Descreve o ensemble recomendado e suas métricas documentadas",
    )
    def model_information(request: Request) -> ModelResponse | JSONResponse:
        registry = _registry_from(request)
        if registry is None:
            return _model_unavailable_response(request)
        return _model_response(
            registry.manifests[registry.default_model_id],
            available=registry.is_available(registry.default_model_id),
        )

    @application.get(
        "/v1/models",
        response_model=ModelsResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["model"],
        summary="Lista os modelos disponíveis para classificação",
    )
    def models_information(request: Request) -> ModelsResponse | JSONResponse:
        registry = _registry_from(request)
        if registry is None:
            return _model_unavailable_response(request)
        return ModelsResponse(
            default_model_id=registry.default_model_id,
            models=[
                _model_response(
                    manifest,
                    available=registry.is_available(model_id),
                )
                for model_id, manifest in registry.manifests.items()
            ],
        )

    @application.get(
        "/v1/analytics/similarity",
        response_model=SimilarityResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["analytics"],
        summary="Retorna a proximidade lexical entre os nove gêneros",
    )
    def lexical_similarity(request: Request) -> SimilarityResponse | JSONResponse:
        artifact = request.app.state.similarity
        if isinstance(artifact, SimilarityResponse):
            return artifact
        error = request.app.state.similarity_error
        if not isinstance(error, SimilarityArtifactError):
            error = SimilarityArtifactError(
                "similarity_unavailable",
                "A analise de similaridade lexical nao esta disponivel.",
            )
        return _error_response(
            status_code=503,
            code=error.code,
            message=error.public_message,
        )

    @application.get(
        "/v1/analytics/evaluation",
        response_model=EvaluationResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["analytics"],
        summary="Retorna métricas e matrizes da avaliação final aprovada",
    )
    def experimental_evaluation(
        request: Request,
    ) -> EvaluationResponse | JSONResponse:
        artifact = request.app.state.evaluation
        if isinstance(artifact, EvaluationResponse):
            return artifact
        error = request.app.state.evaluation_error
        if not isinstance(error, EvaluationArtifactError):
            error = EvaluationArtifactError(
                "evaluation_unavailable",
                "Os resultados experimentais agregados nao estao disponiveis.",
            )
        return _error_response(
            status_code=503,
            code=error.code,
            message=error.public_message,
        )

    @application.post(
        "/v1/classify",
        response_model=ClassifyResponse,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["classification"],
        summary="Classifica uma letra com o ensemble selecionado",
    )
    def classify(
        payload: ClassifyRequest,
        request: Request,
    ) -> ClassifyResponse | JSONResponse:
        registry = _registry_from(request)
        if registry is None:
            return _model_unavailable_response(request)
        try:
            ensemble = registry.get(payload.model_id)
            prediction = predict(ensemble, payload.lyrics)
        except ModelSetupError as error:
            status_code = 422 if error.code == "model_not_found" else 503
            return _error_response(
                status_code=status_code,
                code=error.code,
                message=error.public_message,
            )
        except PredictionError:
            return _error_response(
                status_code=503,
                code="inference_failed",
                message="A classificacao nao pode ser concluida neste momento.",
            )
        return ClassifyResponse(
            predicted_genre=prediction.predicted_genre,
            scores=prediction.scores,
            score_type=prediction.score_type,
            model=ModelIdentity(
                id=ensemble.manifest.model_id,
                name=ensemble.manifest.display_name,
                version=ensemble.manifest.name,
                score_type=ensemble.manifest.output_kind,
            ),
            warnings=_warnings_for(ensemble.manifest),
        )

    mount_ui(application)
    return application


def _registry_from(request: Request) -> ModelRegistry | None:
    return request.app.state.registry


def _model_response(
    manifest: EnsembleManifest,
    *,
    available: bool,
) -> ModelResponse:
    return ModelResponse(
        id=manifest.model_id,
        name=manifest.display_name,
        version=manifest.name,
        experiment_id=manifest.name,
        artifact_type=manifest.artifact_type,
        family=manifest.family,
        output_kind=manifest.output_kind,
        ensemble_method=manifest.ensemble_method,
        recommended=manifest.recommended,
        available=available,
        description=manifest.description,
        members=len(manifest.folds),
        classes=list(manifest.labels),
        metrics=manifest.metrics,
        metrics_notice=METRICS_NOTICE,
        max_lyrics_characters=MAX_LYRICS_CHARACTERS,
        warnings=_warnings_for(manifest),
    )


def _warnings_for(manifest: EnsembleManifest) -> list[str]:
    warnings = list(INTERPRETATION_WARNINGS)
    if manifest.output_kind == "decision_score":
        warnings.insert(
            1,
            "Os escores do SVM são margens de decisão e não probabilidades.",
        )
    return warnings


def _model_error_from(request: Request) -> ModelSetupError:
    error = request.app.state.model_error
    if isinstance(error, ModelSetupError):
        return error
    return ModelSetupError(
        "model_unavailable",
        "O modelo nao esta disponivel.",
    )


def _model_unavailable_response(request: Request) -> JSONResponse:
    error = _model_error_from(request)
    return _error_response(
        status_code=503,
        code=error.code,
        message=error.public_message,
    )


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: list[ValidationIssue] | None = None,
) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=details or [],
        )
    )
    return JSONResponse(status_code=status_code, content=response.model_dump())


async def _request_validation_handler(
    _request: Request,
    exception: RequestValidationError,
) -> JSONResponse:
    issues: list[ValidationIssue] = []
    for error in exception.errors():
        error_type = str(error.get("type", ""))
        issues.append(
            ValidationIssue(
                field=(
                    "body"
                    if error_type == "json_invalid"
                    else _validation_field(error.get("loc", ()))
                ),
                message=_validation_message(error_type),
            )
        )
    return _error_response(
        status_code=422,
        code="invalid_request",
        message="A requisicao de classificacao e invalida.",
        details=issues,
    )


def _validation_field(location: object) -> str:
    if not isinstance(location, (list, tuple)):
        return "body"
    fields = [str(part) for part in location if part not in {"body"}]
    return ".".join(fields) or "body"


def _validation_message(error_type: str) -> str:
    messages = {
        "missing": "Campo obrigatorio.",
        "string_type": "A letra deve ser um texto.",
        "string_too_short": "A letra nao pode estar vazia.",
        "string_too_long": (
            f"A letra excede o limite de {MAX_LYRICS_CHARACTERS} caracteres."
        ),
        "value_error": "A letra deve conter ao menos um caractere nao vazio.",
        "extra_forbidden": "Campo nao permitido.",
        "json_invalid": "O corpo deve conter JSON valido.",
    }
    return messages.get(error_type, "Valor invalido.")


app = create_app()
