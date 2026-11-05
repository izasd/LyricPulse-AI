from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from app.config import Settings
from app.inference import ModelSetupError, load_ensemble, load_registry, predict
from app.inference.torch_text import build_torch_text_model

from .test_model_loader import LABELS


CNN_MANIFEST = Path("docs/manifests/test_cnn_ensemble.json")


def write_torch_model_root(root: Path, *, members: int = 5) -> None:
    vocabulary = {"<PAD>": 0, "<OOV>": 1, "texto": 2}
    model_root = root / "models/cnn"
    model_root.mkdir(parents=True)

    for fold in range(members):
        fold_root = model_root / f"fold_{fold}"
        fold_root.mkdir()
        model = build_torch_text_model(
            "cnn",
            vocab_size=len(vocabulary),
            num_classes=len(LABELS),
            embedding_dim=4,
            hidden_dim=2,
            dropout=0.0,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias.copy_(torch.arange(len(LABELS), dtype=torch.float32))
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_kind": "cnn",
                "vocab_size": len(vocabulary),
                "num_classes": len(LABELS),
                "embedding_dim": 4,
                "hidden_dim": 2,
                "dropout": 0.0,
                "max_len": 5,
                "configuration_name": "cnn",
                "fold": fold,
            },
            fold_root / "model.pt",
        )
        (fold_root / "vocabulary.json").write_text(
            json.dumps({"vocabulary": vocabulary}),
            encoding="utf-8",
        )
        (fold_root / "labels.json").write_text(
            json.dumps({"labels": LABELS}),
            encoding="utf-8",
        )

    manifest_path = root / CNN_MANIFEST
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": "cnn",
                "name": "test_cnn_ensemble_v1",
                "display_name": "Test CNN ensemble",
                "family": "torch_text",
                "artifact_type": "torch_text_probability_ensemble",
                "output_kind": "probability",
                "ensemble_method": "soft_voting",
                "recommended": False,
                "description": "CNN sintetica para teste.",
                "test_used_for_selection": False,
                "folds": [0, 1, 2, 3, 4],
                "labels": LABELS,
                "fold_artifact_pattern": "models/cnn/fold_{fold}/model.pt",
                "fold_vocabulary_pattern": (
                    "models/cnn/fold_{fold}/vocabulary.json"
                ),
                "fold_labels_pattern": "models/cnn/fold_{fold}/labels.json",
                "batch_size": 2,
                "metrics": {"development_f1_macro_mean": 0.18},
            }
        ),
        encoding="utf-8",
    )


def test_loads_torch_text_ensemble_and_predicts_probabilities(tmp_path: Path) -> None:
    write_torch_model_root(tmp_path)

    ensemble = load_ensemble(
        Settings(model_root=tmp_path),
        manifest_relative_path=CNN_MANIFEST,
    )
    prediction = predict(ensemble, "texto sintetico")

    assert len(ensemble.members) == 5
    assert ensemble.class_indices == (tuple(range(9)),) * 5
    assert ensemble.artifact_size_bytes > 0
    assert prediction.predicted_genre == LABELS[-1]
    assert prediction.score_type == "probability"
    assert sum(prediction.scores.values()) == pytest.approx(1.0)


def test_reports_missing_torch_companion_artifact(tmp_path: Path) -> None:
    write_torch_model_root(tmp_path)
    (tmp_path / "models/cnn/fold_4/vocabulary.json").unlink()

    with pytest.raises(ModelSetupError) as captured:
        load_ensemble(
            Settings(model_root=tmp_path),
            manifest_relative_path=CNN_MANIFEST,
        )

    assert captured.value.code == "ensemble_incomplete"
    assert str(tmp_path) not in captured.value.public_message


def test_rejects_torch_manifest_without_vocabulary_pattern(tmp_path: Path) -> None:
    write_torch_model_root(tmp_path)
    manifest_path = tmp_path / CNN_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["fold_vocabulary_pattern"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ModelSetupError) as captured:
        load_ensemble(
            Settings(model_root=tmp_path),
            manifest_relative_path=CNN_MANIFEST,
        )

    assert captured.value.code == "manifest_invalid"


@pytest.mark.integration
def test_real_cnn_matches_original_evaluation_executor() -> None:
    if not os.environ.get("LYRICPULSE_MODEL_DIR"):
        pytest.skip("LYRICPULSE_MODEL_DIR nao configurada")
    expected_scores = {
        "forr\u00f3": 0.055281695909798145,
        "gospel/religioso": 0.1262191817164421,
        "mpb": 0.12369651645421982,
        "pop": 0.09230694025754929,
        "rap": 0.1150649607181549,
        "rock": 0.15130156129598618,
        "rom\u00e2ntico": 0.08988855332136154,
        "samba": 0.12906766235828399,
        "sertanejo": 0.11717294603586197,
    }

    ensemble = load_registry().get("cnn")
    prediction = predict(
        ensemble,
        "texto sintetico para validar a integracao da cnn",
    )

    assert ensemble.artifact_size_bytes == 60_779_408
    assert prediction.predicted_genre == "rock"
    assert prediction.scores == pytest.approx(expected_scores, abs=1e-12)
