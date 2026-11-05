"""Model catalog used by the API and the web selector."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ModelSetupError


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    model_id: str
    manifest_relative_path: Path


@dataclass(frozen=True, slots=True)
class ModelCatalog:
    name: str
    default_model_id: str
    entries: tuple[CatalogEntry, ...]

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "ModelCatalog":
        if value.get("schema_version") != 1:
            raise _invalid_catalog("schema_version deve ser 1")
        name = value.get("name")
        default_model_id = value.get("default_model_id")
        raw_models = value.get("models")
        if not isinstance(name, str) or not name.strip():
            raise _invalid_catalog("name deve ser preenchido")
        if not isinstance(default_model_id, str) or not default_model_id.strip():
            raise _invalid_catalog("default_model_id deve ser preenchido")
        if not isinstance(raw_models, list) or not raw_models:
            raise _invalid_catalog("models deve conter ao menos um item")

        entries: list[CatalogEntry] = []
        for item in raw_models:
            if not isinstance(item, dict):
                raise _invalid_catalog("cada modelo deve ser um objeto")
            model_id = item.get("model_id")
            raw_manifest = item.get("manifest")
            if not isinstance(model_id, str) or not model_id.strip():
                raise _invalid_catalog("model_id deve ser preenchido")
            if not isinstance(raw_manifest, str) or not raw_manifest.strip():
                raise _invalid_catalog("manifest deve ser preenchido")
            manifest_path = Path(raw_manifest)
            if manifest_path.is_absolute() or ".." in manifest_path.parts:
                raise _invalid_catalog("manifest deve permanecer na raiz configurada")
            entries.append(
                CatalogEntry(
                    model_id=model_id.strip(),
                    manifest_relative_path=manifest_path,
                )
            )

        model_ids = [entry.model_id for entry in entries]
        if len(set(model_ids)) != len(model_ids):
            raise _invalid_catalog("model_id deve ser unico")
        if default_model_id not in model_ids:
            raise _invalid_catalog("default_model_id deve existir em models")
        return cls(
            name=name.strip(),
            default_model_id=default_model_id.strip(),
            entries=tuple(entries),
        )


def read_catalog(path: Path) -> ModelCatalog:
    try:
        raw_value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelSetupError(
            "catalog_unreadable",
            "O catalogo de modelos nao pode ser lido.",
        ) from error
    if not isinstance(raw_value, dict):
        raise _invalid_catalog("a raiz do documento deve ser um objeto")
    return ModelCatalog.from_mapping(raw_value)


def _invalid_catalog(detail: str) -> ModelSetupError:
    return ModelSetupError(
        "catalog_invalid",
        f"O catalogo de modelos e invalido: {detail}.",
    )
