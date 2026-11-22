"""Compare lexical similarity between genres with aggregate confusion rates.

Descriptive analysis used in the TCC text. For each of the 36 genre pairs, it relates the
cosine similarity between TF-IDF centroids (development split) to the mean confusion rate of
each ensemble on the frozen test, taken from the aggregate normalized confusion matrices.

Only the two published aggregate artifacts are read. No lyrics, models or individual
predictions are loaded, and the result is not used to select models, thresholds or
configurations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

from scipy.stats import spearmanr


SIMILARITY_PATH = Path("app/analytics/lexical_similarity_v1.json")
EVALUATION_PATH = Path("app/analytics/experimental_evaluation_v1.json")
OUTPUT_PATH = Path("results/analysis/similarity_confusion_v1.json")
TOP_PAIRS = 5


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_confusion_rates(
    normalized_matrix: list[list[float]],
) -> dict[tuple[int, int], float]:
    """Mean of the two directional rates of each pair in a row-normalized matrix."""
    size = len(normalized_matrix)
    if any(len(row) != size for row in normalized_matrix):
        raise ValueError("Confusion matrix must be square")
    return {
        (i, j): (normalized_matrix[i][j] + normalized_matrix[j][i]) / 2
        for i, j in combinations(range(size), 2)
    }


def compare(similarity: dict, evaluation: dict) -> dict:
    genres = list(similarity["genres"])
    if list(evaluation["labels"]) != genres:
        raise ValueError("Genre order differs between the similarity and evaluation artifacts")
    matrix = similarity["matrix"]
    pairs = list(combinations(range(len(genres)), 2))
    pair_similarity = [matrix[i][j] for i, j in pairs]

    models = {}
    for model_id, model in evaluation["models"].items():
        rates = pair_confusion_rates(model["normalized_confusion_matrix"])
        rho, p_value = spearmanr(pair_similarity, [rates[pair] for pair in pairs])
        ranked = sorted(pairs, key=lambda pair: rates[pair], reverse=True)
        models[model_id] = {
            "spearman_rho": round(float(rho), 6),
            "p_value": float(p_value),
            "top_confused_pairs": [
                {
                    "genre_a": genres[i],
                    "genre_b": genres[j],
                    "mean_confusion_rate": round(rates[(i, j)], 6),
                    "similarity": round(matrix[i][j], 6),
                }
                for i, j in ranked[:TOP_PAIRS]
            ],
        }

    return {
        "schema_version": 1,
        "artifact_id": "similarity_confusion_spearman_v1",
        "method": {
            "pairs": len(pairs),
            "similarity": "cosseno entre centroides TF-IDF no desenvolvimento",
            "confusion_rate": (
                "media das duas taxas direcionais da matriz de confusao normalizada por "
                "genero verdadeiro no teste congelado"
            ),
            "correlation": "Spearman entre os pares de generos",
        },
        "notice": (
            "Analise descritiva: os pares nao sao observacoes independentes e a similaridade "
            "foi calculada em outra particao; a correlacao nao indica causalidade e nao foi "
            "usada para selecionar modelos."
        ),
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--similarity", type=Path, default=SIMILARITY_PATH)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    similarity = json.loads(args.similarity.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    result = compare(similarity, evaluation)
    result["inputs"] = {
        "similarity_artifact_sha256": file_sha256(args.similarity),
        "evaluation_artifact_sha256": file_sha256(args.evaluation),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for model_id, model in result["models"].items():
        print(f"{model_id}: rho={model['spearman_rho']:.3f} p={model['p_value']:.2e}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
