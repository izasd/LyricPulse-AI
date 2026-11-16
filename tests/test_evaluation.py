from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analytics import EvaluationArtifactError, load_evaluation_artifact


EXPECTED_MODEL_IDS = {
    "logreg_tfidf",
    "svm_linear_tfidf",
    "cnn",
    "bilstm_random",
    "bilstm_glove",
    "bertimbau_full",
}


def test_bundled_evaluation_artifact_is_valid_and_aggregate() -> None:
    artifact = load_evaluation_artifact()

    assert artifact.source.split == "frozen_test"
    assert artifact.source.rows == 1099
    assert artifact.source.groups == 129
    assert artifact.source.used_for_selection is False
    assert artifact.source.audit_all_checks_passed is True
    assert len(artifact.labels) == 9
    assert set(artifact.models) == EXPECTED_MODEL_IDS
    for evaluation in artifact.models.values():
        assert len(evaluation.confusion_matrix) == 9
        assert sum(map(sum, evaluation.confusion_matrix)) == 1099
        assert evaluation.top_confusions
        for row in evaluation.normalized_confusion_matrix:
            assert sum(row) == pytest.approx(1.0, abs=1e-5)


def test_invalid_evaluation_artifact_is_rejected(tmp_path: Path) -> None:
    invalid_path = tmp_path / "evaluation.json"
    invalid_path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")

    with pytest.raises(EvaluationArtifactError) as captured:
        load_evaluation_artifact(invalid_path)

    assert captured.value.code == "evaluation_invalid"
