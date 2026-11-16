"""Import approved aggregate metrics and confusion matrices for the web app."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


EXPECTED_OUTPUT_MANIFEST_SHA256 = (
    "57c3c3c16c29bdf90789bf445014c7af4b13cf73523981a8358376c59ac95152"
)
MODEL_SOURCES = {
    "logreg_tfidf": "logreg_tfidf",
    "svm_linear_tfidf": "svm_linear_tfidf",
    "cnn": "cnn",
    "bilstm_random": "bilstm_random",
    "bilstm_glove": "bilstm_glove",
    "bertimbau_full": "bertimbau_full_finetuning",
}
GENRES = (
    "forró",
    "gospel/religioso",
    "mpb",
    "pop",
    "rap",
    "rock",
    "romântico",
    "samba",
    "sertanejo",
)
OUTPUT_PATH = Path("app/analytics/experimental_evaluation_v1.json")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def build_confusion_matrix(path: Path) -> tuple[list[list[int]], int]:
    label_indices = {label: index for index, label in enumerate(GENRES)}
    matrix = [[0 for _ in GENRES] for _ in GENRES]
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"genre", "prediction"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Predictions are missing columns: {sorted(missing)}")
        for row in reader:
            try:
                actual = label_indices[row["genre"]]
                predicted = label_indices[row["prediction"]]
            except KeyError as error:
                raise ValueError(f"Unexpected label in {path}") from error
            matrix[actual][predicted] += 1
            row_count += 1
    return matrix, row_count


def normalized_matrix(matrix: list[list[int]]) -> list[list[float]]:
    normalized: list[list[float]] = []
    for row in matrix:
        support = sum(row)
        if support <= 0:
            raise ValueError("Confusion-matrix row has zero support")
        normalized.append([round(value / support, 6) for value in row])
    return normalized


def top_confusions(matrix: list[list[int]]) -> list[dict[str, object]]:
    rows = [
        {
            "actual": GENRES[actual],
            "predicted": GENRES[predicted],
            "count": matrix[actual][predicted],
            "rate": round(matrix[actual][predicted] / sum(matrix[actual]), 6),
        }
        for actual in range(len(GENRES))
        for predicted in range(len(GENRES))
        if actual != predicted and matrix[actual][predicted] > 0
    ]
    rows.sort(
        key=lambda item: (
            -int(item["count"]),
            -float(item["rate"]),
            str(item["actual"]),
            str(item["predicted"]),
        )
    )
    return rows[:10]


def import_model_result(
    model_id: str,
    source_name: str,
    metrics_root: Path,
    predictions_root: Path,
    expected_rows: int,
) -> dict[str, object]:
    metrics_path = metrics_root / source_name / "ensemble.json"
    predictions_path = predictions_root / source_name / "ensemble.csv"
    metrics = read_json(metrics_path)
    matrix, row_count = build_confusion_matrix(predictions_path)
    if row_count != expected_rows:
        raise ValueError(f"Unexpected prediction count for {model_id}: {row_count}")

    accuracy = sum(matrix[index][index] for index in range(len(GENRES))) / row_count
    if abs(accuracy - float(metrics["accuracy"])) > 1e-12:
        raise ValueError(f"Accuracy mismatch for {model_id}")

    report = metrics.get("classification_report")
    if not isinstance(report, dict):
        raise ValueError(f"Missing classification report for {model_id}")
    per_class = {}
    for genre in GENRES:
        class_metrics = report.get(genre)
        if not isinstance(class_metrics, dict):
            raise ValueError(f"Missing class metrics for {model_id}/{genre}")
        per_class[genre] = {
            "precision": float(class_metrics["precision"]),
            "recall": float(class_metrics["recall"]),
            "f1_macro_component": float(class_metrics["f1-score"]),
            "support": int(class_metrics["support"]),
        }

    return {
        "evaluation_configuration": source_name,
        "metrics": {
            "accuracy": float(metrics["accuracy"]),
            "precision_macro": float(metrics["precision_macro"]),
            "recall_macro": float(metrics["recall_macro"]),
            "f1_macro": float(metrics["f1_macro"]),
            "f1_weighted": float(metrics["f1_weighted"]),
        },
        "per_class": per_class,
        "confusion_matrix": matrix,
        "normalized_confusion_matrix": normalized_matrix(matrix),
        "top_confusions": top_confusions(matrix),
        "source_sha256": {
            "metrics": file_sha256(metrics_path),
            "predictions": file_sha256(predictions_path),
        },
    }


def build_artifact(
    output_manifest_path: Path,
    metrics_root: Path,
    predictions_root: Path,
) -> dict[str, object]:
    output_manifest_hash = file_sha256(output_manifest_path)
    if output_manifest_hash != EXPECTED_OUTPUT_MANIFEST_SHA256:
        raise ValueError("Final-output manifest hash does not match the audited evaluation")
    output_manifest = read_json(output_manifest_path)
    audit = output_manifest.get("audit")
    if not isinstance(audit, dict) or audit.get("all_checks_passed") is not True:
        raise ValueError("Final evaluation audit is not approved")
    expected_rows = int(output_manifest["test_rows"])

    models = {
        model_id: import_model_result(
            model_id,
            source_name,
            metrics_root,
            predictions_root,
            expected_rows,
        )
        for model_id, source_name in MODEL_SOURCES.items()
    }
    return {
        "schema_version": 1,
        "artifact_id": "ufmg_frozen_test_ensemble_evaluation_v1",
        "source": {
            "evaluation_id": str(output_manifest["experiment"]),
            "output_manifest_sha256": output_manifest_hash,
            "split": "frozen_test",
            "rows": expected_rows,
            "groups": int(output_manifest["test_groups"]),
            "used_for_selection": bool(output_manifest["test_used_for_selection"]),
            "audit_all_checks_passed": True,
        },
        "labels": list(GENRES),
        "models": models,
        "notice": (
            "Resultados da avaliação final congelada. As linhas representam o gênero real "
            "e as colunas o gênero previsto; os valores normalizados são percentuais por linha."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_artifact(
        args.output_manifest,
        args.metrics_root,
        args.predictions_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {args.output} with {len(artifact['models'])} models and "
        f"{artifact['source']['rows']} frozen-test rows."
    )


if __name__ == "__main__":
    main()
