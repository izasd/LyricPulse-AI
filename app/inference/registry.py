"""Lazy loading registry for the models exposed by the web application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from app.config import Settings

from .catalog import CatalogEntry, ModelCatalog, read_catalog
from .errors import ModelSetupError
from .loader import LoadedEnsemble, load_ensemble
from .manifest import EnsembleManifest, read_manifest


@dataclass(slots=True)
class ModelRegistry:
    settings: Settings
    catalog: ModelCatalog
    manifests: dict[str, EnsembleManifest]
    _loaded: dict[str, LoadedEnsemble] = field(default_factory=dict)
    _errors: dict[str, ModelSetupError] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    @property
    def default_model_id(self) -> str:
        return self.catalog.default_model_id

    def get(self, model_id: str | None = None) -> LoadedEnsemble:
        selected_id = model_id or self.default_model_id
        if selected_id not in self.manifests:
            raise ModelSetupError(
                "model_not_found",
                "O modelo selecionado nao existe no catalogo.",
            )
        if selected_id in self._loaded:
            return self._loaded[selected_id]
        if selected_id in self._errors:
            raise self._errors[selected_id]

        with self._lock:
            if selected_id in self._loaded:
                return self._loaded[selected_id]
            entry = self._entry(selected_id)
            try:
                ensemble = load_ensemble(
                    self.settings,
                    manifest_relative_path=entry.manifest_relative_path,
                )
            except ModelSetupError as error:
                self._errors[selected_id] = error
                raise
            self._loaded[selected_id] = ensemble
            return ensemble

    def is_available(self, model_id: str) -> bool:
        if model_id not in self.manifests or model_id in self._errors:
            return False
        model_root = self.settings.model_root
        if model_root is None:
            return False
        root = model_root.resolve()
        return all(
            (root / relative_path).is_file()
            for relative_path in self.manifests[model_id].artifact_relative_paths()
        )

    def _entry(self, model_id: str) -> CatalogEntry:
        return next(
            entry for entry in self.catalog.entries if entry.model_id == model_id
        )


def load_registry(settings: Settings | None = None) -> ModelRegistry:
    active_settings = settings or Settings.from_environment()
    root = _model_root(active_settings)
    catalog_path = _inside_root(root, active_settings.catalog_relative_path)

    if catalog_path.is_file():
        catalog = read_catalog(catalog_path)
    else:
        manifest_path = _inside_root(root, active_settings.manifest_relative_path)
        if not manifest_path.is_file():
            raise ModelSetupError(
                "catalog_missing",
                "O catalogo de modelos nao foi encontrado.",
            )
        manifest = read_manifest(manifest_path)
        catalog = ModelCatalog(
            name="single_model_fallback",
            default_model_id=manifest.model_id,
            entries=(
                CatalogEntry(
                    model_id=manifest.model_id,
                    manifest_relative_path=active_settings.manifest_relative_path,
                ),
            ),
        )

    manifests: dict[str, EnsembleManifest] = {}
    for entry in catalog.entries:
        manifest_path = _inside_root(root, entry.manifest_relative_path)
        if not manifest_path.is_file():
            raise ModelSetupError(
                "manifest_missing",
                "Um manifesto listado no catalogo nao foi encontrado.",
            )
        manifest = read_manifest(manifest_path)
        if manifest.model_id != entry.model_id:
            raise ModelSetupError(
                "catalog_manifest_mismatch",
                "Um manifesto nao corresponde ao identificador do catalogo.",
            )
        manifests[entry.model_id] = manifest

    registry = ModelRegistry(
        settings=active_settings,
        catalog=catalog,
        manifests=manifests,
    )
    registry.get()
    return registry


def _model_root(settings: Settings) -> Path:
    if settings.model_root is None:
        raise ModelSetupError(
            "model_dir_not_configured",
            "O diretorio dos modelos nao foi configurado.",
        )
    root = settings.model_root.resolve()
    if not root.is_dir():
        raise ModelSetupError(
            "model_dir_unavailable",
            "O diretorio configurado para os modelos nao esta disponivel.",
        )
    return root


def _inside_root(root: Path, relative_path: Path) -> Path:
    if relative_path.is_absolute():
        raise ModelSetupError(
            "model_path_invalid",
            "A configuracao dos modelos deve usar caminhos relativos.",
        )
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ModelSetupError(
            "model_path_invalid",
            "A configuracao dos modelos aponta para fora do diretorio permitido.",
        )
    return candidate
