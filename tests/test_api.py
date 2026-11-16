from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.api.main as api_main
import app.inference.registry as registry_module
from app.analytics import EvaluationArtifactError
from app.api.main import create_app
from app.api.schemas import MAX_LYRICS_CHARACTERS
from app.config import Settings
from app.inference import load_registry

from .test_model_loader import LABELS, write_model_root


@pytest.fixture
def configured_settings(tmp_path: Path) -> Settings:
    write_model_root(tmp_path)
    return Settings(model_root=tmp_path)


def test_health_model_and_classification_contract(
    configured_settings: Settings,
) -> None:
    application = create_app(configured_settings)
    synthetic_text = "texto sintetico exclusivo para verificar o contrato"

    with TestClient(application) as client:
        health = client.get("/health")
        model = client.get("/v1/model")
        similarity = client.get("/v1/analytics/similarity")
        evaluation = client.get("/v1/analytics/evaluation")
        classification = client.post(
            "/v1/classify",
            json={"lyrics": synthetic_text},
        )

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_ready": True,
        "model_version": "test_ensemble_v1",
        "error_code": None,
    }
    assert model.status_code == 200
    assert model.json()["members"] == 5
    assert model.json()["classes"] == LABELS
    assert model.json()["max_lyrics_characters"] == MAX_LYRICS_CHARACTERS
    assert similarity.status_code == 200
    assert similarity.json()["source"]["split"] == "development"
    assert similarity.json()["source"]["documents"] == 4273
    assert len(similarity.json()["matrix"]) == 9
    assert evaluation.status_code == 200
    assert evaluation.json()["source"]["split"] == "frozen_test"
    assert evaluation.json()["source"]["rows"] == 1099
    assert len(evaluation.json()["models"]) == 6
    assert len(evaluation.json()["models"]["bertimbau_full"]["confusion_matrix"]) == 9
    assert classification.status_code == 200
    body = classification.json()
    assert body["predicted_genre"] == "forro"
    assert set(body["scores"]) == set(model.json()["classes"])
    assert sum(body["scores"].values()) == pytest.approx(1.0)
    assert body["model"]["version"] == "test_ensemble_v1"
    assert len(body["warnings"]) == 3
    assert synthetic_text not in classification.text


@pytest.mark.parametrize(
    ("payload", "expected_message", "private_value"),
    [
        ({}, "Campo obrigatorio.", ""),
        ({"lyrics": ""}, "A letra nao pode estar vazia.", ""),
        (
            {"lyrics": "   "},
            "A letra deve conter ao menos um caractere nao vazio.",
            "   ",
        ),
        (
            {"lyrics": "x" * (MAX_LYRICS_CHARACTERS + 1)},
            f"A letra excede o limite de {MAX_LYRICS_CHARACTERS} caracteres.",
            "x" * 100,
        ),
        ({"lyrics": 123}, "A letra deve ser um texto.", "123"),
        (
            {"lyrics": "texto", "artist": "artista-privado"},
            "Campo nao permitido.",
            "artista-privado",
        ),
    ],
)
def test_invalid_input_is_sanitized(
    configured_settings: Settings,
    payload: dict[str, object],
    expected_message: str,
    private_value: str,
) -> None:
    application = create_app(configured_settings)

    with TestClient(application) as client:
        response = client.post("/v1/classify", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert expected_message in {
        issue["message"] for issue in response.json()["error"]["details"]
    }
    if private_value:
        assert private_value not in response.text


def test_malformed_json_is_sanitized(configured_settings: Settings) -> None:
    application = create_app(configured_settings)

    with TestClient(application) as client:
        response = client.post(
            "/v1/classify",
            content='{"lyrics": "texto-privado"',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    assert response.json()["error"]["details"] == [
        {"field": "body", "message": "O corpo deve conter JSON valido."}
    ]
    assert "texto-privado" not in response.text


def test_missing_model_returns_safe_service_errors(tmp_path: Path) -> None:
    application = create_app(Settings(model_root=tmp_path))

    with TestClient(application) as client:
        health = client.get("/health")
        model = client.get("/v1/model")
        classification = client.post("/v1/classify", json={"lyrics": "texto"})

    assert health.status_code == 503
    assert health.json()["error_code"] == "catalog_missing"
    assert model.status_code == 503
    assert classification.status_code == 503
    assert str(tmp_path) not in model.text
    assert "texto" not in classification.text


def test_unknown_model_does_not_disable_the_default_model(
    configured_settings: Settings,
) -> None:
    with TestClient(create_app(configured_settings)) as client:
        response = client.post(
            "/v1/classify",
            json={"lyrics": "marcador-sintetico-privado", "model_id": "unknown"},
        )
        retry = client.post("/v1/classify", json={"lyrics": "texto sintetico"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_not_found"
    assert "marcador-sintetico-privado" not in response.text
    assert retry.status_code == 200


def test_input_at_character_limit_is_accepted(configured_settings: Settings) -> None:
    with TestClient(create_app(configured_settings)) as client:
        response = client.post(
            "/v1/classify", json={"lyrics": "a" * MAX_LYRICS_CHARACTERS}
        )

    assert response.status_code == 200
    assert len(response.json()["scores"]) == 9


def test_analytics_remain_available_without_models(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(model_root=tmp_path))) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/v1/analytics/evaluation").status_code == 200
        assert client.get("/v1/analytics/similarity").status_code == 200


def test_missing_evaluation_does_not_disable_classification(
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable_evaluation():
        raise EvaluationArtifactError("evaluation_unavailable", "Resultados indisponiveis.")

    monkeypatch.setattr(api_main, "load_evaluation_artifact", unavailable_evaluation)
    with TestClient(create_app(configured_settings)) as client:
        response = client.get("/v1/analytics/evaluation")
        prediction = client.post("/v1/classify", json={"lyrics": "texto sintetico"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "evaluation_unavailable"
    assert prediction.status_code == 200


def test_model_is_loaded_only_once(
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def counting_loader(settings: Settings | None = None):
        nonlocal calls
        calls += 1
        return load_registry(settings)

    monkeypatch.setattr(api_main, "load_registry", counting_loader)
    application = create_app(configured_settings)

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/model").status_code == 200
        assert client.post("/v1/classify", json={"lyrics": "texto"}).status_code == 200

    assert calls == 1


def test_ensemble_is_reused_across_requests(
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_loader = registry_module.load_ensemble
    calls = 0

    def counting_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(registry_module, "load_ensemble", counting_loader)
    with TestClient(create_app(configured_settings)) as client:
        for _ in range(2):
            assert client.post("/v1/classify", json={"lyrics": "texto"}).status_code == 200
        assert client.get("/v1/models").status_code == 200

    assert calls == 1


def test_submitted_lyrics_are_not_logged(
    configured_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    application = create_app(configured_settings)
    synthetic_text = "marcador-sintetico-privado-para-log"
    caplog.set_level(logging.DEBUG)

    with TestClient(application) as client:
        response = client.post("/v1/classify", json={"lyrics": synthetic_text})

    assert response.status_code == 200
    assert synthetic_text not in caplog.text


def test_openapi_documents_public_contract(configured_settings: Settings) -> None:
    application = create_app(configured_settings)

    with TestClient(application) as client:
        schema = client.get("/openapi.json").json()

    assert set(schema["paths"]) == {
        "/health",
        "/v1/model",
        "/v1/models",
        "/v1/analytics/similarity",
        "/v1/analytics/evaluation",
        "/v1/classify",
    }
    classify_operation = schema["paths"]["/v1/classify"]["post"]
    assert set(classify_operation["responses"]) >= {"200", "422", "503"}
    request_schema = schema["components"]["schemas"]["ClassifyRequest"]
    assert request_schema["additionalProperties"] is False
    assert request_schema["properties"]["lyrics"]["maxLength"] == MAX_LYRICS_CHARACTERS


@pytest.mark.integration
def test_real_api_matches_validated_cli_probabilities() -> None:
    if not os.environ.get("LYRICPULSE_MODEL_DIR"):
        pytest.skip("LYRICPULSE_MODEL_DIR nao configurada")
    expected_scores = {
        "forró": 0.08850485969640547,
        "gospel/religioso": 0.1359515460038046,
        "mpb": 0.09990259802109808,
        "pop": 0.09710966348864666,
        "rap": 0.12170447649296741,
        "rock": 0.10859619506762838,
        "romântico": 0.07915403231216803,
        "samba": 0.08101087211786888,
        "sertanejo": 0.18806575679941245,
    }
    application = create_app()

    with TestClient(application) as client:
        response = client.post(
            "/v1/classify",
            json={"lyrics": "texto sintetico para validar a integracao da API"},
        )

    assert response.status_code == 200
    assert response.json()["predicted_genre"] == "sertanejo"
    assert response.json()["scores"] == pytest.approx(expected_scores, abs=1e-12)


@pytest.mark.integration
def test_real_api_lists_and_runs_cnn_on_demand() -> None:
    if not os.environ.get("LYRICPULSE_MODEL_DIR"):
        pytest.skip("LYRICPULSE_MODEL_DIR nao configurada")
    application = create_app()

    with TestClient(application) as client:
        models = client.get("/v1/models")
        response = client.post(
            "/v1/classify",
            json={
                "lyrics": "texto sintetico para validar a integracao da cnn",
                "model_id": "cnn",
            },
        )

    cnn = next(model for model in models.json()["models"] if model["id"] == "cnn")
    assert cnn["available"] is True
    assert cnn["artifact_type"] == "torch_text_probability_ensemble"
    assert response.status_code == 200
    assert response.json()["model"]["id"] == "cnn"
    assert response.json()["predicted_genre"] == "rock"
    assert response.json()["score_type"] == "probability"
