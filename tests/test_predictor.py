from __future__ import annotations

import numpy as np
import pytest

from app.inference.loader import LoadedEnsemble
from app.inference.manifest import EnsembleManifest
from app.inference.predictor import PredictionError, predict

from .test_model_loader import LABELS


class ProbabilityModel:
    def __init__(self, labels: list[str], probabilities: list[float]) -> None:
        self.classes_ = labels
        self.probabilities = probabilities
        self.received_texts: list[str] = []

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        self.received_texts.extend(texts)
        return [self.probabilities for _ in texts]


class FailingModel(ProbabilityModel):
    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("internal failure")


def _ensemble(members: tuple[ProbabilityModel, ...]) -> LoadedEnsemble:
    manifest = EnsembleManifest(
        schema_version=1,
        model_id="test_ensemble",
        name="test_ensemble_v1",
        display_name="Test ensemble",
        family="sklearn",
        artifact_type="sklearn_probability_ensemble",
        output_kind="probability",
        ensemble_method="soft_voting",
        recommended=False,
        description="Test ensemble",
        folds=(0, 1, 2, 3, 4),
        labels=tuple(LABELS),
        fold_artifact_pattern="models/fold_{fold}.joblib",
        metrics={},
    )
    indices = tuple(
        tuple(member.classes_.index(label) for label in LABELS)
        for member in members
    )
    return LoadedEnsemble(
        manifest=manifest,
        members=members,
        class_indices=indices,
        artifact_size_bytes=5,
    )


def test_averages_probabilities_and_reorders_member_classes() -> None:
    canonical = [0.6, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
    regular_members = [ProbabilityModel(LABELS, canonical) for _ in range(4)]
    reversed_member = ProbabilityModel(list(reversed(LABELS)), list(reversed(canonical)))
    members = tuple([*regular_members, reversed_member])

    prediction = predict(_ensemble(members), "texto sintetico")

    assert prediction.predicted_genre == LABELS[0]
    assert prediction.scores == pytest.approx(dict(zip(LABELS, canonical, strict=True)))
    assert all(member.received_texts == ["texto sintetico"] for member in members)


def test_rejects_invalid_probabilities_without_exposing_input() -> None:
    secret_text = "entrada-sintetica-que-nao-pode-aparecer"
    invalid = [0.5] * len(LABELS)
    members = tuple(ProbabilityModel(LABELS, invalid) for _ in range(5))

    with pytest.raises(PredictionError) as captured:
        predict(_ensemble(members), secret_text)

    assert secret_text not in str(captured.value)


def test_wraps_member_failure_without_exposing_input() -> None:
    secret_text = "outra-entrada-sintetica-privada"
    probabilities = np.full(len(LABELS), 1 / len(LABELS)).tolist()
    members = tuple(
        [FailingModel(LABELS, probabilities)]
        + [ProbabilityModel(LABELS, probabilities) for _ in range(4)]
    )

    with pytest.raises(PredictionError) as captured:
        predict(_ensemble(members), secret_text)

    assert secret_text not in str(captured.value)
