"""Inference with the in-memory probability ensemble."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .loader import LoadedEnsemble
from .text import normalize_lyrics


@dataclass(frozen=True, slots=True)
class Prediction:
    """Prediction data that is safe to return to the API layer."""

    predicted_genre: str
    scores: dict[str, float]
    score_type: str


class PredictionError(RuntimeError):
    """Inference failure with a message that does not contain the submitted text."""


def predict(ensemble: LoadedEnsemble, lyrics: str) -> Prediction:
    """Average the five fold probabilities in the manifest class order."""

    labels = ensemble.manifest.labels
    lyrics = normalize_lyrics(lyrics)
    fold_scores: list[np.ndarray] = []

    for member, indices in zip(
        ensemble.members,
        ensemble.class_indices,
        strict=True,
    ):
        try:
            inference_method = (
                member.predict_proba
                if ensemble.manifest.output_kind == "probability"
                else member.decision_function
            )
            raw_scores = np.asarray(inference_method([lyrics]), dtype=float)
        except Exception as error:
            raise PredictionError(
                "Um membro do ensemble falhou durante a inferencia."
            ) from error

        if raw_scores.shape != (1, len(labels)):
            raise PredictionError(
                "Um membro do ensemble retornou um formato inesperado."
            )
        canonical_scores = raw_scores[0, list(indices)]
        _validate_scores(canonical_scores, ensemble.manifest.output_kind)
        fold_scores.append(canonical_scores)

    if len(fold_scores) != 5:
        raise PredictionError("O ensemble deve conter exatamente cinco membros.")

    mean_scores = np.mean(np.stack(fold_scores), axis=0)
    _validate_scores(mean_scores, ensemble.manifest.output_kind)
    predicted_index = int(np.argmax(mean_scores))
    return Prediction(
        predicted_genre=labels[predicted_index],
        scores={
            label: float(score)
            for label, score in zip(labels, mean_scores, strict=True)
        },
        score_type=ensemble.manifest.output_kind,
    )


def _validate_scores(scores: np.ndarray, output_kind: str) -> None:
    if not np.isfinite(scores).all():
        raise PredictionError("O ensemble retornou escores nao finitos.")
    if output_kind != "probability":
        return
    if (scores < -1e-7).any() or (scores > 1.0 + 1e-7).any():
        raise PredictionError("O ensemble retornou escores fora do intervalo esperado.")
    if not np.isclose(scores.sum(), 1.0, atol=1e-4):
        raise PredictionError("Os escores do ensemble nao somam um.")
