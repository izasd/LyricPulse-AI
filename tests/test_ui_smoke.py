from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings

from .test_model_loader import write_model_root


def test_custom_web_interface_is_served_with_its_assets(tmp_path: Path) -> None:
    write_model_root(tmp_path)
    application = create_app(Settings(model_root=tmp_path))

    with TestClient(application) as client:
        page = client.get("/")
        styles = client.get("/assets/styles.css")
        script = client.get("/assets/app.js")

    assert page.status_code == 200
    assert "LyricPulse" in page.text
    assert 'id="classification-form"' in page.text
    assert 'data-page="similarity"' in page.text
    assert 'id="similarity-matrix"' in page.text
    assert 'id="evaluation-matrix"' in page.text
    assert 'id="evaluation-confusions"' in page.text
    assert styles.status_code == 200
    assert "--brand: #1d9e75" in styles.text
    assert script.status_code == 200
    assert 'fetch("/v1/classify"' in script.text
    assert 'fetch("/v1/analytics/similarity"' in script.text
    assert 'fetch("/v1/analytics/evaluation"' in script.text
    assert "localStorage" not in script.text
    assert "sessionStorage" not in script.text
