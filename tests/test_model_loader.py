from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pytest

from app.config import DEFAULT_MODEL_MANIFEST, MODEL_DIR_ENV, Settings
from app.inference import ModelSetupError, load_ensemble


LABELS = [
    "forro",
    "gospel/religioso",
    "mpb",
    "pop",
    "rap",
    "rock",
    "romantico",
    "samba",
    "sertanejo",
]


class FakeProbabilityModel:
    def __init__(self, labels: list[str]) -> None:
        self.classes_ = labels

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        probability = 1 / len(self.classes_)
        return [[probability] * len(self.classes_) for _ in texts]


def write_model_root(root: Path, *, members: int = 5) -> None:
    manifest_path = root / DEFAULT_MODEL_MANIFEST
    manifest_path.parent.mkdir(parents=True)
    artifacts = root / "models/ensemble"
    artifacts.mkdir(parents=True)
    for fold in range(members):
        joblib.dump(FakeProbabilityModel(LABELS), artifacts / f"fold_{fold}.joblib")

    manifest = {
        "schema_version": 1,
        "name": "test_ensemble_v1",
        "display_name": "Test ensemble",
        "artifact_type": "sklearn_probability_ensemble",
        "ensemble_method": "soft_voting",
        "test_used_for_selection": False,
        "folds": [0, 1, 2, 3, 4],
        "labels": LABELS,
        "fold_artifact_pattern": "models/ensemble/fold_{fold}.joblib",
        "metrics": {"development_f1_macro_mean": 0.25},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_loads_five_members_and_normalizes_class_order(tmp_path: Path) -> None:
    write_model_root(tmp_path)

    ensemble = load_ensemble(Settings(model_root=tmp_path))

    assert len(ensemble.members) == 5
    assert ensemble.manifest.labels == tuple(LABELS)
    assert ensemble.class_indices == (tuple(range(9)),) * 5
    assert ensemble.artifact_size_bytes > 0


def test_reports_missing_member_without_exposing_local_path(tmp_path: Path) -> None:
    write_model_root(tmp_path, members=4)

    with pytest.raises(ModelSetupError) as captured:
        load_ensemble(Settings(model_root=tmp_path))

    assert captured.value.code == "ensemble_incomplete"
    assert str(tmp_path) not in captured.value.public_message


def test_rejects_manifest_path_outside_model_root(tmp_path: Path) -> None:
    outside_path = Path("..") / "manifest.json"

    with pytest.raises(ModelSetupError) as captured:
        load_ensemble(
            Settings(model_root=tmp_path, manifest_relative_path=outside_path)
        )

    assert captured.value.code == "model_path_invalid"
    assert str(tmp_path) not in captured.value.public_message


def test_settings_reads_model_root_from_environment(tmp_path: Path) -> None:
    settings = Settings.from_environment({MODEL_DIR_ENV: str(tmp_path)})

    assert settings.model_root == tmp_path
    assert settings.manifest_relative_path == DEFAULT_MODEL_MANIFEST


@pytest.mark.integration
def test_loads_real_configured_ensemble() -> None:
    if not os.environ.get(MODEL_DIR_ENV):
        pytest.skip(f"{MODEL_DIR_ENV} nao configurada")

    ensemble = load_ensemble()

    assert len(ensemble.members) == 5
    assert len(ensemble.manifest.labels) == 9
    assert ensemble.manifest.name == "ufmg_logreg_artist_cv5_ensemble_v1"
    assert ensemble.artifact_size_bytes == 18_375_508
