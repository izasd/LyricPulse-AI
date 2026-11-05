"""Self-contained inference adapter for the CNN and BiLSTM checkpoints."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch

from .errors import ModelSetupError


TOKEN_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)
PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"


def tokenize(text: str) -> list[str]:
    """Apply the same word tokenization used during model training."""

    return TOKEN_RE.findall(text.lower())


def encode_text(text: str, vocabulary: dict[str, int], max_len: int) -> list[int]:
    """Encode and right-pad one text with the fold-specific vocabulary."""

    encoded = [
        vocabulary.get(token, vocabulary[OOV_TOKEN])
        for token in tokenize(text)[:max_len]
    ]
    encoded.extend([vocabulary[PAD_TOKEN]] * (max_len - len(encoded)))
    return encoded


def build_torch_text_model(
    model_kind: str,
    *,
    vocab_size: int,
    num_classes: int,
    embedding_dim: int,
    hidden_dim: int,
    dropout: float,
) -> torch.nn.Module:
    """Rebuild the architecture stored by the training project."""

    nn = torch.nn

    if model_kind == "cnn":

        class TextCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(
                    vocab_size,
                    embedding_dim,
                    padding_idx=0,
                )
                self.convolutions = nn.ModuleList(
                    [
                        nn.Conv1d(embedding_dim, hidden_dim, kernel_size=size)
                        for size in (3, 4, 5)
                    ]
                )
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(
                    hidden_dim * len(self.convolutions),
                    num_classes,
                )

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                embedded = self.embedding(inputs).transpose(1, 2)
                pooled = [
                    torch.relu(convolution(embedded)).amax(dim=2)
                    for convolution in self.convolutions
                ]
                features = torch.cat(pooled, dim=1)
                return self.classifier(self.dropout(features))

        return TextCNN()

    if model_kind == "lstm":

        class TextBiLSTM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(
                    vocab_size,
                    embedding_dim,
                    padding_idx=0,
                )
                self.lstm = nn.LSTM(
                    embedding_dim,
                    hidden_dim,
                    batch_first=True,
                    bidirectional=True,
                )
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(hidden_dim * 2, num_classes)

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                embedded = self.embedding(inputs)
                lengths = inputs.ne(0).sum(dim=1).clamp(min=1).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(
                    embedded,
                    lengths,
                    batch_first=True,
                    enforce_sorted=False,
                )
                _, (hidden, _) = self.lstm(packed)
                features = torch.cat((hidden[-2], hidden[-1]), dim=1)
                return self.classifier(self.dropout(features))

        return TextBiLSTM()

    raise ModelSetupError(
        "artifact_interface_invalid",
        "O checkpoint PyTorch usa uma arquitetura nao suportada.",
    )


@dataclass(slots=True)
class TorchTextMember:
    """One fold model exposing the probability interface used by the ensemble."""

    model: torch.nn.Module
    vocabulary: dict[str, int]
    labels: tuple[str, ...]
    max_len: int
    batch_size: int
    _lock: Lock = field(default_factory=Lock, repr=False)

    @property
    def classes_(self) -> tuple[str, ...]:
        return self.labels

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.labels)), dtype=float)

        encoded = np.asarray(
            [encode_text(text, self.vocabulary, self.max_len) for text in texts],
            dtype=np.int64,
        )
        inputs = torch.from_numpy(encoded)
        probabilities: list[torch.Tensor] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(inputs), self.batch_size):
                logits = self.model(inputs[start : start + self.batch_size])
                probabilities.append(torch.softmax(logits.float(), dim=1))
        return torch.cat(probabilities).cpu().numpy()


def load_torch_text_member(
    artifact_paths: dict[str, Path],
    *,
    fold: int,
    expected_labels: tuple[str, ...],
    expected_configuration: str,
    batch_size: int,
) -> TorchTextMember:
    """Load and validate one fold without exposing local paths in public errors."""

    try:
        checkpoint = torch.load(
            artifact_paths["model"],
            map_location="cpu",
            weights_only=True,
        )
        vocabulary_document = _read_json(artifact_paths["vocabulary"])
        labels_document = _read_json(artifact_paths["labels"])
        return _member_from_documents(
            checkpoint,
            vocabulary_document,
            labels_document,
            fold=fold,
            expected_labels=expected_labels,
            expected_configuration=expected_configuration,
            batch_size=batch_size,
        )
    except ModelSetupError:
        raise
    except Exception as error:
        raise ModelSetupError(
            "artifact_unreadable",
            "Um dos artefatos PyTorch do ensemble nao pode ser carregado.",
        ) from error


def _member_from_documents(
    checkpoint: Any,
    vocabulary_document: Any,
    labels_document: Any,
    *,
    fold: int,
    expected_labels: tuple[str, ...],
    expected_configuration: str,
    batch_size: int,
) -> TorchTextMember:
    required_checkpoint_fields = {
        "model_state_dict",
        "model_kind",
        "vocab_size",
        "num_classes",
        "embedding_dim",
        "hidden_dim",
        "dropout",
        "max_len",
        "configuration_name",
        "fold",
    }
    if not isinstance(checkpoint, dict) or not required_checkpoint_fields.issubset(
        checkpoint
    ):
        raise _invalid_torch_artifact("o checkpoint esta incompleto")
    if checkpoint["fold"] != fold:
        raise _invalid_torch_artifact("o fold do checkpoint nao corresponde ao manifesto")
    if checkpoint["configuration_name"] != expected_configuration:
        raise _invalid_torch_artifact("a configuracao do checkpoint nao corresponde ao manifesto")

    labels = labels_document.get("labels") if isinstance(labels_document, dict) else None
    if labels != list(expected_labels):
        raise _invalid_torch_artifact("a ordem dos rotulos nao corresponde ao manifesto")

    vocabulary = (
        vocabulary_document.get("vocabulary")
        if isinstance(vocabulary_document, dict)
        else None
    )
    if not isinstance(vocabulary, dict) or any(
        not isinstance(token, str)
        or not isinstance(index, int)
        or isinstance(index, bool)
        for token, index in vocabulary.items()
    ):
        raise _invalid_torch_artifact("o vocabulario e invalido")
    if vocabulary.get(PAD_TOKEN) != 0 or vocabulary.get(OOV_TOKEN) != 1:
        raise _invalid_torch_artifact("os identificadores de padding e OOV sao invalidos")

    vocab_size = _positive_int(checkpoint["vocab_size"], "vocab_size")
    num_classes = _positive_int(checkpoint["num_classes"], "num_classes")
    embedding_dim = _positive_int(checkpoint["embedding_dim"], "embedding_dim")
    hidden_dim = _positive_int(checkpoint["hidden_dim"], "hidden_dim")
    max_len = _positive_int(checkpoint["max_len"], "max_len")
    dropout = checkpoint["dropout"]
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
        raise _invalid_torch_artifact("dropout deve ser numerico")
    if vocab_size != len(vocabulary) or set(vocabulary.values()) != set(range(vocab_size)):
        raise _invalid_torch_artifact("o vocabulario nao corresponde ao checkpoint")
    if num_classes != len(expected_labels):
        raise _invalid_torch_artifact("a quantidade de classes nao corresponde ao manifesto")

    model = build_torch_text_model(
        str(checkpoint["model_kind"]),
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=float(dropout),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return TorchTextMember(
        model=model,
        vocabulary=vocabulary,
        labels=expected_labels,
        max_len=max_len,
        batch_size=batch_size,
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise _invalid_torch_artifact(f"{field_name} deve ser um inteiro positivo")
    return value


def _invalid_torch_artifact(detail: str) -> ModelSetupError:
    return ModelSetupError(
        "artifact_interface_invalid",
        f"Um artefato PyTorch do ensemble e invalido: {detail}.",
    )
