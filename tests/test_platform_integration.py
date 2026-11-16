from __future__ import annotations

import math
import os

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app


MODEL_IDS = (
    "logreg_tfidf",
    "svm_linear_tfidf",
    "cnn",
    "bilstm_random",
    "bilstm_glove",
    "bertimbau_full",
)
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def platform_client():
    if not os.environ.get("LYRICPULSE_MODEL_DIR"):
        pytest.skip("LYRICPULSE_MODEL_DIR nao configurada")
    with TestClient(create_app()) as client:
        yield client


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_real_catalog_model_and_experimental_results_match(
    platform_client: TestClient,
    model_id: str,
) -> None:
    catalog = platform_client.get("/v1/models").json()
    assert {model["id"] for model in catalog["models"]} == set(MODEL_IDS)
    model = next(model for model in catalog["models"] if model["id"] == model_id)
    assert model["available"] is True
    synthetic_text = "texto sintetico para verificar o fluxo completo da plataforma"

    response = platform_client.post(
        "/v1/classify", json={"lyrics": synthetic_text, "model_id": model_id}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model"]["id"] == model_id
    assert body["score_type"] == model["output_kind"]
    assert set(body["scores"]) == set(model["classes"])
    assert all(math.isfinite(score) for score in body["scores"].values())
    assert body["scores"][body["predicted_genre"]] == max(body["scores"].values())
    if body["score_type"] == "probability":
        assert sum(body["scores"].values()) == pytest.approx(1.0, abs=1e-4)
    else:
        assert any("margens de decisao" in warning for warning in body["warnings"])
    assert synthetic_text not in response.text

    artifact = platform_client.get("/v1/analytics/evaluation").json()
    metrics = artifact["models"][model_id]["metrics"]
    assert set(artifact["labels"]) == set(model["classes"])
    assert metrics["f1_macro"] == pytest.approx(
        model["metrics"]["frozen_test_f1_macro"], abs=5e-5
    )
    assert metrics["accuracy"] == pytest.approx(
        model["metrics"]["frozen_test_accuracy"], abs=5e-5
    )
