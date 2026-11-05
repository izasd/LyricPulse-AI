"""Application settings read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


MODEL_DIR_ENV = "LYRICPULSE_MODEL_DIR"
MODEL_MANIFEST_ENV = "LYRICPULSE_MODEL_MANIFEST"
MODEL_CATALOG_ENV = "LYRICPULSE_MODEL_CATALOG"
TRANSFORMER_DEVICE_ENV = "LYRICPULSE_TRANSFORMER_DEVICE"
DEFAULT_MODEL_MANIFEST = Path("docs/manifests/ufmg_logreg_ensemble_v1.json")
DEFAULT_MODEL_CATALOG = Path("docs/manifests/ufmg_web_model_catalog_v1.json")


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings required to locate the local model bundle."""

    model_root: Path | None
    manifest_relative_path: Path = DEFAULT_MODEL_MANIFEST
    catalog_relative_path: Path = DEFAULT_MODEL_CATALOG
    transformer_device: str = "auto"

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "Settings":
        values = os.environ if environment is None else environment
        raw_model_root = values.get(MODEL_DIR_ENV, "").strip()
        raw_manifest = values.get(MODEL_MANIFEST_ENV, "").strip()
        raw_catalog = values.get(MODEL_CATALOG_ENV, "").strip()
        transformer_device = values.get(TRANSFORMER_DEVICE_ENV, "auto").strip().lower()
        return cls(
            model_root=Path(raw_model_root).expanduser() if raw_model_root else None,
            manifest_relative_path=(
                Path(raw_manifest) if raw_manifest else DEFAULT_MODEL_MANIFEST
            ),
            catalog_relative_path=(
                Path(raw_catalog) if raw_catalog else DEFAULT_MODEL_CATALOG
            ),
            transformer_device=transformer_device or "auto",
        )
