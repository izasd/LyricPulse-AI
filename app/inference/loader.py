"""Load and validate the approved ensemble without importing the training project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.config import Settings

from .errors import ModelSetupError
from .manifest import EnsembleManifest, read_manifest


@dataclass(frozen=True, slots=True)
class LoadedEnsemble:
    """The five in-memory pipelines and their normalized class order."""

    manifest: EnsembleManifest
    members: tuple[Any, ...]
    class_indices: tuple[tuple[int, ...], ...]
    artifact_size_bytes: int


def load_ensemble(
    settings: Settings | None = None,
    manifest_relative_path: Path | None = None,
) -> LoadedEnsemble:
    """Load all ensemble members once and validate their prediction interface."""

    active_settings = settings or Settings.from_environment()
    model_root = active_settings.model_root
    if model_root is None:
        raise ModelSetupError(
            "model_dir_not_configured",
            "O diretorio do modelo nao foi configurado.",
        )

    root = model_root.resolve()
    if not root.is_dir():
        raise ModelSetupError(
            "model_dir_unavailable",
            "O diretorio configurado para o modelo nao esta disponivel.",
        )

    manifest_path = _path_inside_root(
        root,
        manifest_relative_path or active_settings.manifest_relative_path,
    )
    if not manifest_path.is_file():
        raise ModelSetupError(
            "manifest_missing",
            "O manifesto do ensemble nao foi encontrado.",
        )

    manifest = read_manifest(manifest_path)
    fold_artifact_paths = tuple(
        {
            artifact_name: _path_inside_root(root, relative_path)
            for artifact_name, relative_path in manifest.fold_artifact_relative_paths(
                fold
            ).items()
        }
        for fold in manifest.folds
    )
    shared_artifact_paths = {
        artifact_name: _path_inside_root(root, relative_path)
        for artifact_name, relative_path in (
            manifest.shared_artifact_relative_paths().items()
        )
    }
    artifact_paths = tuple(
        path for fold_paths in fold_artifact_paths for path in fold_paths.values()
    ) + tuple(shared_artifact_paths.values())
    if any(not artifact_path.is_file() for artifact_path in artifact_paths):
        raise ModelSetupError(
            "ensemble_incomplete",
            "O ensemble esta incompleto; os artefatos dos cinco folds sao obrigatorios.",
        )

    members = _load_members(
        fold_artifact_paths,
        shared_artifact_paths,
        manifest,
        transformer_device=active_settings.transformer_device,
    )
    class_indices = _validate_members(members, manifest)
    return LoadedEnsemble(
        manifest=manifest,
        members=members,
        class_indices=class_indices,
        artifact_size_bytes=sum(
            path.stat().st_size for path in dict.fromkeys(artifact_paths)
        ),
    )


def _path_inside_root(root: Path, relative_path: Path) -> Path:
    if relative_path.is_absolute():
        raise ModelSetupError(
            "model_path_invalid",
            "A configuracao do modelo deve usar caminhos relativos.",
        )
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ModelSetupError(
            "model_path_invalid",
            "A configuracao do modelo aponta para fora do diretorio permitido.",
        )
    return candidate


def _load_members(
    fold_artifact_paths: tuple[dict[str, Path], ...],
    shared_artifact_paths: dict[str, Path],
    manifest: EnsembleManifest,
    *,
    transformer_device: str,
) -> tuple[Any, ...]:
    if manifest.artifact_type == "torch_text_probability_ensemble":
        from .torch_text import load_torch_text_member

        return tuple(
            load_torch_text_member(
                artifact_paths,
                fold=fold,
                expected_labels=manifest.labels,
                expected_configuration=manifest.model_id,
                batch_size=manifest.batch_size,
            )
            for fold, artifact_paths in zip(
                manifest.folds,
                fold_artifact_paths,
                strict=True,
            )
        )

    if manifest.artifact_type == "transformer_probability_ensemble":
        try:
            from .transformer import load_transformer_members

            return load_transformer_members(
                fold_artifact_paths,
                shared_artifact_paths,
                folds=manifest.folds,
                expected_labels=manifest.labels,
                expected_configuration=manifest.configuration_name or "",
                expected_model_name=manifest.model_name or "",
                expected_revision=manifest.model_revision or "",
                expected_benchmark_sha256=manifest.benchmark_sha256 or "",
                expected_manifest_sha256=(
                    manifest.benchmark_manifest_sha256 or ""
                ),
                max_len=manifest.max_len,
                batch_size=manifest.batch_size,
                device_preference=transformer_device,
            )
        except ModelSetupError:
            raise
        except ModuleNotFoundError as error:
            raise ModelSetupError(
                "model_dependency_missing",
                "As dependencias do modelo selecionado nao estao instaladas.",
            ) from error
        except Exception as error:
            raise ModelSetupError(
                "artifact_unreadable",
                "Os artefatos Transformer nao puderam ser preparados.",
            ) from error

    try:
        return tuple(
            joblib.load(artifact_paths["model"])
            for artifact_paths in fold_artifact_paths
        )
    except Exception as error:
        raise ModelSetupError(
            "artifact_unreadable",
            "Um dos artefatos do ensemble nao pode ser carregado.",
        ) from error


def _validate_members(
    members: tuple[Any, ...],
    manifest: EnsembleManifest,
) -> tuple[tuple[int, ...], ...]:
    labels = manifest.labels
    expected_labels = set(labels)
    class_indices: list[tuple[int, ...]] = []
    for member in members:
        inference_method = (
            "predict_proba"
            if manifest.output_kind == "probability"
            else "decision_function"
        )
        predict_scores = getattr(member, inference_method, None)
        classes = getattr(member, "classes_", None)
        if not callable(predict_scores) or classes is None:
            raise ModelSetupError(
                "artifact_interface_invalid",
                "Um membro do ensemble nao possui a interface esperada.",
            )
        member_labels = tuple(str(label) for label in classes)
        if len(member_labels) != len(labels) or set(member_labels) != expected_labels:
            raise ModelSetupError(
                "artifact_classes_invalid",
                "As classes de um artefato nao correspondem ao manifesto.",
            )
        class_indices.append(tuple(member_labels.index(label) for label in labels))
    return tuple(class_indices)
