from __future__ import annotations

import numpy as np
import pytest

from app.inference.predictor import predict
from app.inference.text import normalize_lyrics

from .test_model_loader import LABELS
from .test_predictor import ProbabilityModel, _ensemble


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Coração, não!", "Coracao nao"),
        ("Você... e eu?", "Voce e eu"),
        ("linha um\n\nlinha  dois\t três", "linha um linha dois tres"),
        ("pé-de-moleque_ok", "pe de moleque ok"),
        ("ÇÃO Ñ ü", "CAO N u"),
        ("1980 é 2º lugar", "1980 e 2o lugar"),
        ("   ", ""),
    ],
)
def test_normalize_lyrics_matches_the_training_text_format(raw: str, expected: str) -> None:
    assert normalize_lyrics(raw) == expected


def test_normalize_lyrics_keeps_already_normalized_text() -> None:
    text = "texto sintetico para validar a demonstracao local"

    assert normalize_lyrics(text) == text


def test_predict_sends_normalized_text_to_every_member() -> None:
    probabilities = np.full(len(LABELS), 1 / len(LABELS)).tolist()
    members = tuple(ProbabilityModel(LABELS, probabilities) for _ in range(5))

    predict(_ensemble(members), "Canção sintética, não real!")

    assert all(member.received_texts == ["Cancao sintetica nao real"] for member in members)
