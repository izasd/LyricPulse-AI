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
    assert 'id="page-dashboard"' in page.text
    assert 'id="file-input"' in page.text
    assert 'id="proximity-map"' in page.text
    assert "fonts/syne-variable-latin.woff2" in styles.text
    assert "googleapis" not in page.text + styles.text


def test_api_docs_are_served_without_external_assets(tmp_path: Path) -> None:
    write_model_root(tmp_path)
    application = create_app(Settings(model_root=tmp_path))

    with TestClient(application) as client:
        docs = client.get("/docs")
        bundle = client.get("/assets/vendor/swagger-ui/swagger-ui-bundle.js")
        swagger_styles = client.get("/assets/vendor/swagger-ui/swagger-ui.css")
        favicon = client.get("/assets/favicon.svg")
        redoc = client.get("/redoc")
        fonts = [
            client.get(f"/assets/fonts/{name}")
            for name in (
                "syne-variable-latin.woff2",
                "dm-mono-400-latin.woff2",
                "dm-mono-500-latin.woff2",
            )
        ]

    assert docs.status_code == 200
    assert "/assets/vendor/swagger-ui/swagger-ui-bundle.js" in docs.text
    assert "/assets/vendor/swagger-ui/swagger-ui.css" in docs.text
    assert "/openapi.json" in docs.text
    assert "cdn.jsdelivr.net" not in docs.text
    assert "fastapi.tiangolo.com" not in docs.text
    assert bundle.status_code == 200
    assert swagger_styles.status_code == 200
    assert favicon.status_code == 200
    assert redoc.status_code == 404
    assert all(font.status_code == 200 for font in fonts)
