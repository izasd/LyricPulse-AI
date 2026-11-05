"""Routes that serve the custom HTML, CSS and JavaScript interface."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


STATIC_DIR = Path(__file__).with_name("static")


def mount_ui(application: FastAPI) -> None:
    """Serve the same-origin interface and its static assets."""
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
