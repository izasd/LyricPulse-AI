"""Safe errors for model configuration and loading failures."""

from __future__ import annotations


class ModelSetupError(RuntimeError):
    """Failure that can be presented without exposing local paths or model internals."""

    def __init__(self, code: str, public_message: str) -> None:
        self.code = code
        self.public_message = public_message
        super().__init__(public_message)
