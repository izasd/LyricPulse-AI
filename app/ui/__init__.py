"""Static web interface served by the FastAPI application."""

from .main import mount_ui

__all__ = ["mount_ui"]
