"""Routes that serve the custom HTML, CSS and JavaScript interface."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles


STATIC_DIR = Path(__file__).with_name("static")
SWAGGER_ASSETS = "/assets/vendor/swagger-ui"
FAVICON_URL = "/assets/favicon.svg"


def mount_ui(application: FastAPI) -> None:
    """Serve the same-origin interface, its static assets and offline API docs."""
    application.mount(
        "/assets",
        StaticFiles(directory=STATIC_DIR),
        name="ui-assets",
    )

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/docs", include_in_schema=False)
    def serve_api_docs() -> HTMLResponse:
        # Swagger UI is served from local files so the docs work without internet.
        return get_swagger_ui_html(
            openapi_url=application.openapi_url or "/openapi.json",
            title=f"{application.title} - Documentação",
            swagger_js_url=f"{SWAGGER_ASSETS}/swagger-ui-bundle.js",
            swagger_css_url=f"{SWAGGER_ASSETS}/swagger-ui.css",
            swagger_favicon_url=FAVICON_URL,
        )
