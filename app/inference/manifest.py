"""Validation for selectable ensemble manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ModelSetupError


EXPECTED_MEMBER_COUNT = 5
EXPECTED_LABEL_COUNT = 9
SUPPORTED_ENSEMBLES = {
    "sklearn_probability_ensemble": ("probability", "soft_voting"),
    "sklearn_decision_score_ensemble": (
        "decision_score",
        "mean_decision_score",
    ),
    "torch_text_probability_ensemble": ("probability", "soft_voting"),
    "transformer_probability_ensemble": ("probability", "soft_voting"),
}

TRANSFORMER_SHARED_ARTIFACTS = {
    "labels",
    "tokenizer",
    "tokenizer_config",
    "base_config",
}


@dataclass(frozen=True, slots=True)
class EnsembleManifest:
    """Fields needed by the web application to load the approved ensemble."""

    schema_version: int
    model_id: str
    name: str
    display_name: str
    family: str
    artifact_type: str
    output_kind: str
    ensemble_method: str
    recommended: bool
    description: str
    folds: tuple[int, ...]
    labels: tuple[str, ...]
    fold_artifact_pattern: str
    metrics: dict[str, float]
    fold_vocabulary_pattern: str | None = None
    fold_labels_pattern: str | None = None
    batch_size: int = 128
    shared_artifacts: dict[str, str] = field(default_factory=dict)
    configuration_name: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    benchmark_sha256: str | None = None
    benchmark_manifest_sha256: str | None = None
    max_len: int = 128

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "EnsembleManifest":
        schema_version = value.get("schema_version")
        model_id = value.get("model_id", value.get("name"))
        name = value.get("name")
        display_name = value.get("display_name")
        family = value.get("family", "sklearn")
        artifact_type = value.get("artifact_type")
        output_kind = value.get("output_kind")
        ensemble_method = value.get("ensemble_method")
        recommended = value.get("recommended", False)
        description = value.get("description", display_name)
        folds = value.get("folds")
        labels = value.get("labels")
        pattern = value.get("fold_artifact_pattern")
        vocabulary_pattern = value.get("fold_vocabulary_pattern")
        labels_pattern = value.get("fold_labels_pattern")
        batch_size = value.get("batch_size", 128)
        shared_artifacts = value.get("shared_artifacts", {})
        configuration_name = value.get("configuration_name")
        model_name = value.get("model_name")
        model_revision = value.get("model_revision")
        benchmark_sha256 = value.get("benchmark_sha256")
        benchmark_manifest_sha256 = value.get("benchmark_manifest_sha256")
        max_len = value.get("max_len", 128)
        metrics = value.get("metrics", {})

        if schema_version != 1:
            raise _invalid_manifest("schema_version deve ser 1")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _invalid_manifest("model_id deve ser preenchido")
        if not isinstance(name, str) or not name.strip():
            raise _invalid_manifest("name deve ser preenchido")
        if not isinstance(display_name, str) or not display_name.strip():
            raise _invalid_manifest("display_name deve ser preenchido")
        if not isinstance(family, str) or not family.strip():
            raise _invalid_manifest("family deve ser preenchido")
        if artifact_type not in SUPPORTED_ENSEMBLES:
            raise _invalid_manifest("artifact_type nao e suportado")
        expected_output, expected_method = SUPPORTED_ENSEMBLES[artifact_type]
        if output_kind is None:
            output_kind = expected_output
        if output_kind != expected_output:
            raise _invalid_manifest("output_kind nao corresponde ao tipo de artefato")
        if ensemble_method != expected_method:
            raise _invalid_manifest("ensemble_method nao corresponde ao tipo de artefato")
        if not isinstance(recommended, bool):
            raise _invalid_manifest("recommended deve ser booleano")
        if not isinstance(description, str) or not description.strip():
            raise _invalid_manifest("description deve ser preenchida")
        if value.get("test_used_for_selection") is not False:
            raise _invalid_manifest("test_used_for_selection deve ser false")
        if (
            not isinstance(folds, list)
            or len(folds) != EXPECTED_MEMBER_COUNT
            or any(not isinstance(fold, int) for fold in folds)
            or len(set(folds)) != EXPECTED_MEMBER_COUNT
        ):
            raise _invalid_manifest("folds deve conter cinco inteiros unicos")
        if (
            not isinstance(labels, list)
            or len(labels) != EXPECTED_LABEL_COUNT
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != EXPECTED_LABEL_COUNT
        ):
            raise _invalid_manifest("labels deve conter nove rotulos unicos")
        if not isinstance(pattern, str) or pattern.count("{fold}") != 1:
            raise _invalid_manifest(
                "fold_artifact_pattern deve conter um marcador {fold}"
            )
        if artifact_type == "torch_text_probability_ensemble":
            for field_name, companion_pattern in (
                ("fold_vocabulary_pattern", vocabulary_pattern),
                ("fold_labels_pattern", labels_pattern),
            ):
                if (
                    not isinstance(companion_pattern, str)
                    or companion_pattern.count("{fold}") != 1
                ):
                    raise _invalid_manifest(
                        f"{field_name} deve conter um marcador {{fold}}"
                    )
        elif vocabulary_pattern is not None or labels_pattern is not None:
            raise _invalid_manifest(
                "artefatos auxiliares sao permitidos somente para modelos PyTorch"
            )
        if artifact_type == "transformer_probability_ensemble":
            if (
                not isinstance(shared_artifacts, dict)
                or set(shared_artifacts) != TRANSFORMER_SHARED_ARTIFACTS
                or any(
                    not isinstance(path, str) or not path.strip()
                    for path in shared_artifacts.values()
                )
            ):
                raise _invalid_manifest(
                    "shared_artifacts deve declarar labels, tokenizer, "
                    "tokenizer_config e base_config"
                )
            for field_name, field_value in (
                ("configuration_name", configuration_name),
                ("model_name", model_name),
                ("model_revision", model_revision),
            ):
                if not isinstance(field_value, str) or not field_value.strip():
                    raise _invalid_manifest(f"{field_name} deve ser preenchido")
            for field_name, field_value in (
                ("benchmark_sha256", benchmark_sha256),
                ("benchmark_manifest_sha256", benchmark_manifest_sha256),
            ):
                if (
                    not isinstance(field_value, str)
                    or len(field_value) != 64
                    or any(character not in "0123456789abcdef" for character in field_value)
                ):
                    raise _invalid_manifest(f"{field_name} deve ser um SHA-256")
        elif shared_artifacts:
            raise _invalid_manifest(
                "shared_artifacts e permitido somente para modelos Transformer"
            )
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise _invalid_manifest("batch_size deve ser um inteiro positivo")
        if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
            raise _invalid_manifest("max_len deve ser um inteiro positivo")
        if not isinstance(metrics, dict) or any(
            not isinstance(key, str) or not isinstance(metric, (int, float))
            for key, metric in metrics.items()
        ):
            raise _invalid_manifest("metrics deve conter somente valores numericos")

        manifest = cls(
            schema_version=schema_version,
            model_id=model_id.strip(),
            name=name.strip(),
            display_name=display_name.strip(),
            family=family.strip(),
            artifact_type=artifact_type,
            output_kind=output_kind,
            ensemble_method=ensemble_method,
            recommended=recommended,
            description=description.strip(),
            folds=tuple(folds),
            labels=tuple(label.strip() for label in labels),
            fold_artifact_pattern=pattern,
            metrics={key: float(metric) for key, metric in metrics.items()},
            fold_vocabulary_pattern=vocabulary_pattern,
            fold_labels_pattern=labels_pattern,
            batch_size=batch_size,
            shared_artifacts={
                key: path.strip() for key, path in shared_artifacts.items()
            },
            configuration_name=(
                configuration_name.strip()
                if isinstance(configuration_name, str)
                else None
            ),
            model_name=model_name.strip() if isinstance(model_name, str) else None,
            model_revision=(
                model_revision.strip() if isinstance(model_revision, str) else None
            ),
            benchmark_sha256=benchmark_sha256,
            benchmark_manifest_sha256=benchmark_manifest_sha256,
            max_len=max_len,
        )
        manifest.artifact_relative_paths()
        return manifest

    def artifact_relative_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for fold in self.folds:
            paths.extend(self.fold_artifact_relative_paths(fold).values())
        paths.extend(self.shared_artifact_relative_paths().values())
        if len(set(paths)) != len(paths):
            raise _invalid_manifest("cada artefato do ensemble deve ter um caminho diferente")
        return tuple(paths)

    def shared_artifact_relative_paths(self) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for artifact_name, raw_path in self.shared_artifacts.items():
            relative_path = Path(raw_path)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise _invalid_manifest(
                    "os artefatos devem permanecer dentro do diretorio configurado"
                )
            paths[artifact_name] = relative_path
        return paths

    def fold_artifact_relative_paths(self, fold: int) -> dict[str, Path]:
        patterns = {"model": self.fold_artifact_pattern}
        if self.fold_vocabulary_pattern is not None:
            patterns["vocabulary"] = self.fold_vocabulary_pattern
        if self.fold_labels_pattern is not None:
            patterns["labels"] = self.fold_labels_pattern

        paths: dict[str, Path] = {}
        for artifact_name, pattern in patterns.items():
            try:
                relative_path = Path(pattern.format(fold=fold))
            except (IndexError, KeyError, ValueError) as error:
                raise _invalid_manifest(
                    f"o caminho de {artifact_name} nao pode ser formatado"
                ) from error
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise _invalid_manifest(
                    "os artefatos devem permanecer dentro do diretorio configurado"
                )
            paths[artifact_name] = relative_path
        return paths


def read_manifest(path: Path) -> EnsembleManifest:
    try:
        raw_value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelSetupError(
            "manifest_unreadable",
            "O manifesto do ensemble nao pode ser lido.",
        ) from error
    if not isinstance(raw_value, dict):
        raise _invalid_manifest("a raiz do documento deve ser um objeto")
    return EnsembleManifest.from_mapping(raw_value)


def _invalid_manifest(detail: str) -> ModelSetupError:
    return ModelSetupError(
        "manifest_invalid",
        f"O manifesto do ensemble e invalido: {detail}.",
    )
