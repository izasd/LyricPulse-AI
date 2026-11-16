"""Generate the aggregate lexical-similarity artifact used by the web app."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


EXPECTED_DATASET_SHA256 = (
    "e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e"
)
EXPECTED_MANIFEST_SHA256 = (
    "c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be"
)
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
OUTPUT_PATH = Path("app/analytics/lexical_similarity_v1.json")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_sha256(values: list[str]) -> str:
    payload = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_manifest(path: Path) -> dict[str, tuple[str, str]]:
    controls: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"lyric_id", "genre", "split"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        for row in reader:
            lyric_id = row["lyric_id"]
            if lyric_id in controls:
                raise ValueError(f"Duplicate lyric_id in manifest: {lyric_id}")
            controls[lyric_id] = (row["genre"], row["split"])
    return controls


def read_development_texts(
    dataset_path: Path,
    manifest_controls: dict[str, tuple[str, str]],
) -> tuple[list[str], list[str], list[str], int]:
    texts: list[str] = []
    genres: list[str] = []
    development_ids: list[str] = []
    observed_ids: set[str] = set()
    ignored_test_rows = 0

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"lyrics", "genre", "lyric_id", "split"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

        for row in reader:
            lyric_id = row["lyric_id"]
            if lyric_id in observed_ids:
                raise ValueError(f"Duplicate lyric_id in dataset: {lyric_id}")
            observed_ids.add(lyric_id)

            expected = manifest_controls.get(lyric_id)
            controls = (row["genre"], row["split"])
            if expected != controls:
                raise ValueError(f"Dataset/manifest mismatch for lyric_id: {lyric_id}")

            if row["split"] != "development":
                ignored_test_rows += 1
                continue
            if not row["lyrics"].strip():
                raise ValueError(f"Blank development lyrics for lyric_id: {lyric_id}")
            texts.append(row["lyrics"])
            genres.append(row["genre"])
            development_ids.append(lyric_id)

    if observed_ids != set(manifest_controls):
        raise ValueError("Dataset and manifest lyric_id sets differ")
    if set(genres) != set(GENRES):
        raise ValueError("Development genres do not match the nine expected classes")
    return texts, genres, development_ids, ignored_test_rows


def build_artifact(dataset_path: Path, manifest_path: Path) -> dict[str, object]:
    dataset_hash = file_sha256(dataset_path)
    manifest_hash = file_sha256(manifest_path)
    if dataset_hash != EXPECTED_DATASET_SHA256:
        raise ValueError("Dataset hash does not match the frozen UFMG benchmark")
    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Manifest hash does not match the frozen UFMG benchmark")

    manifest_controls = read_manifest(manifest_path)
    texts, labels, development_ids, ignored_test_rows = read_development_texts(
        dataset_path,
        manifest_controls,
    )

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=50_000,
        sublinear_tf=True,
    )
    vectors = vectorizer.fit_transform(texts)
    label_array = np.asarray(labels)
    centroids = np.vstack(
        [
            np.asarray(vectors[label_array == genre].mean(axis=0)).ravel()
            for genre in GENRES
        ]
    )
    similarities = cosine_similarity(centroids)
    similarities = (similarities + similarities.T) / 2
    np.fill_diagonal(similarities, 1.0)

    if not np.allclose(similarities, similarities.T, atol=1e-12):
        raise ValueError("Cosine-similarity matrix is not symmetric")
    if not np.allclose(np.diag(similarities), 1.0, atol=1e-12):
        raise ValueError("Cosine-similarity matrix diagonal is not one")

    ranking = [
        {
            "genre_a": GENRES[left],
            "genre_b": GENRES[right],
            "similarity": round(float(similarities[left, right]), 6),
        }
        for left in range(len(GENRES))
        for right in range(left + 1, len(GENRES))
    ]
    ranking.sort(key=lambda pair: (-float(pair["similarity"]), pair["genre_a"], pair["genre_b"]))
    counts = Counter(labels)

    return {
        "schema_version": 1,
        "artifact_id": "ufmg_development_tfidf_centroid_cosine_v1",
        "source": {
            "dataset_id": "ufmg_benchmark_cv5",
            "dataset_sha256": dataset_hash,
            "manifest_sha256": manifest_hash,
            "split": "development",
            "documents": len(texts),
            "genres": len(GENRES),
            "ignored_test_rows": ignored_test_rows,
            "development_ids_sha256": sequence_sha256(development_ids),
        },
        "method": {
            "representation": "TF-IDF de palavras e bigramas",
            "aggregation": "centroide aritmetico por genero",
            "metric": "similaridade do cosseno entre centroides",
            "vectorizer": {
                "analyzer": "word",
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.95,
                "max_features": 50_000,
                "sublinear_tf": True,
                "norm": "l2",
            },
            "vocabulary_size": len(vectorizer.vocabulary_),
        },
        "genres": list(GENRES),
        "documents_by_genre": {genre: counts[genre] for genre in GENRES},
        "matrix": [
            [round(float(value), 6) for value in row]
            for row in similarities
        ],
        "ranking": ranking,
        "notice": (
            "Os valores medem proximidade lexical nas letras de desenvolvimento; "
            "nao representam similaridade musical entre os generos."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_artifact(args.dataset, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {args.output} with {artifact['source']['documents']} "
        f"development documents and {len(artifact['ranking'])} genre pairs."
    )


if __name__ == "__main__":
    main()
