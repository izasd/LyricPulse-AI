from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analytics import SimilarityArtifactError, load_similarity_artifact


def test_bundled_similarity_artifact_is_valid_and_aggregate() -> None:
    artifact = load_similarity_artifact()

    assert artifact.source.split == "development"
    assert artifact.source.documents == 4273
    assert artifact.source.ignored_test_rows == 1099
    assert len(artifact.genres) == 9
    assert len(artifact.ranking) == 36
    assert sum(artifact.documents_by_genre.values()) == 4273
    for row_index, row in enumerate(artifact.matrix):
        assert row[row_index] == pytest.approx(1.0)
        for column_index, value in enumerate(row):
            assert value == pytest.approx(
                artifact.matrix[column_index][row_index],
                abs=1e-6,
            )


def test_invalid_similarity_artifact_is_rejected(tmp_path: Path) -> None:
    invalid_path = tmp_path / "similarity.json"
    invalid_path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")

    with pytest.raises(SimilarityArtifactError) as captured:
        load_similarity_artifact(invalid_path)

    assert captured.value.code == "similarity_invalid"
