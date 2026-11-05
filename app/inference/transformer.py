"""Memory-conscious inference for the fully fine-tuned BERTimbau ensemble."""

from __future__ import annotations

import copy
import gc
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .errors import ModelSetupError


@dataclass(slots=True)
class TransformerRuntime:
    """Shared tokenizer and serialized fold execution for one ensemble."""

    torch: Any
    transformers: Any
    tokenizer: Any
    config: Any
    labels: tuple[str, ...]
    expected_configuration: str
    expected_model_name: str
    expected_revision: str
    expected_benchmark_sha256: str
    expected_manifest_sha256: str
    max_len: int
    batch_size: int
    device_preference: str
    lock: Lock = field(default_factory=Lock, repr=False)

    def predict_fold(
        self,
        checkpoint_path: Path,
        fold: int,
        texts: list[str],
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.labels)), dtype=float)
        with self.lock:
            return self._predict_fold_locked(checkpoint_path, fold, texts)

    def _predict_fold_locked(
        self,
        checkpoint_path: Path,
        fold: int,
        texts: list[str],
    ) -> np.ndarray:
        torch = self.torch
        device = _resolve_device(torch, self.device_preference)
        checkpoint = None
        model = None
        encoded = None
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            state = _validated_state(
                checkpoint,
                fold=fold,
                labels=self.labels,
                expected_configuration=self.expected_configuration,
                expected_model_name=self.expected_model_name,
                expected_revision=self.expected_revision,
                expected_benchmark_sha256=self.expected_benchmark_sha256,
                expected_manifest_sha256=self.expected_manifest_sha256,
                max_len=self.max_len,
            )
            config = copy.deepcopy(self.config)
            with torch.device("meta"):
                model = self.transformers.AutoModelForSequenceClassification.from_config(
                    config
                )
            model.load_state_dict(state, strict=True, assign=True)
            _materialize_bert_buffers(model, torch, config.max_position_embeddings)
            del state, checkpoint
            checkpoint = None
            model = model.to(device)
            model.eval()

            encoded = self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt",
            )
            probabilities: list[Any] = []
            with torch.inference_mode():
                for start in range(0, len(texts), self.batch_size):
                    with (
                        torch.autocast(device_type="cuda", dtype=torch.float16)
                        if device.type == "cuda"
                        else nullcontext()
                    ):
                        output = model(
                            input_ids=encoded["input_ids"][
                                start : start + self.batch_size
                            ].to(device),
                            attention_mask=encoded["attention_mask"][
                                start : start + self.batch_size
                            ].to(device),
                        )
                    probabilities.append(
                        torch.softmax(output.logits.float(), dim=1).cpu()
                    )
            return torch.cat(probabilities).numpy()
        except ModelSetupError:
            raise
        except Exception as error:
            raise ModelSetupError(
                "artifact_unreadable",
                "Um checkpoint do BERTimbau nao pode ser usado na inferencia.",
            ) from error
        finally:
            del encoded, model, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()


@dataclass(frozen=True, slots=True)
class TransformerMember:
    """One fold exposed through the probability interface used by the ensemble."""

    runtime: TransformerRuntime
    checkpoint_path: Path
    fold: int

    @property
    def classes_(self) -> tuple[str, ...]:
        return self.runtime.labels

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.runtime.predict_fold(self.checkpoint_path, self.fold, texts)


def load_transformer_members(
    fold_artifact_paths: tuple[dict[str, Path], ...],
    shared_artifact_paths: dict[str, Path],
    *,
    folds: tuple[int, ...],
    expected_labels: tuple[str, ...],
    expected_configuration: str,
    expected_model_name: str,
    expected_revision: str,
    expected_benchmark_sha256: str,
    expected_manifest_sha256: str,
    max_len: int,
    batch_size: int,
    device_preference: str,
) -> tuple[TransformerMember, ...]:
    """Prepare lightweight members; checkpoints are streamed only during prediction."""

    if device_preference not in {"auto", "cpu", "cuda"}:
        raise ModelSetupError(
            "inference_device_invalid",
            "O dispositivo configurado para o Transformer e invalido.",
        )

    try:
        import torch
        import transformers

        labels_document = _read_json(shared_artifact_paths["labels"])
        if labels_document.get("labels") != list(expected_labels):
            raise _invalid_transformer("a ordem dos rotulos nao corresponde ao manifesto")

        tokenizer_directory = shared_artifact_paths["tokenizer"].parent
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            tokenizer_directory,
            do_lower_case=False,
            local_files_only=True,
        )
        config = transformers.AutoConfig.from_pretrained(
            shared_artifact_paths["base_config"].parent,
            local_files_only=True,
        )
        config.num_labels = len(expected_labels)
        config.id2label = {
            index: label for index, label in enumerate(expected_labels)
        }
        config.label2id = {
            label: index for index, label in enumerate(expected_labels)
        }
        config.problem_type = None
    except ModelSetupError:
        raise
    except Exception as error:
        raise ModelSetupError(
            "artifact_unreadable",
            "Os arquivos compartilhados do BERTimbau nao podem ser carregados.",
        ) from error

    runtime = TransformerRuntime(
        torch=torch,
        transformers=transformers,
        tokenizer=tokenizer,
        config=config,
        labels=expected_labels,
        expected_configuration=expected_configuration,
        expected_model_name=expected_model_name,
        expected_revision=expected_revision,
        expected_benchmark_sha256=expected_benchmark_sha256,
        expected_manifest_sha256=expected_manifest_sha256,
        max_len=max_len,
        batch_size=batch_size,
        device_preference=device_preference,
    )
    return tuple(
        TransformerMember(
            runtime=runtime,
            checkpoint_path=artifact_paths["model"],
            fold=fold,
        )
        for fold, artifact_paths in zip(folds, fold_artifact_paths, strict=True)
    )


def _validated_state(
    checkpoint: Any,
    *,
    fold: int,
    labels: tuple[str, ...],
    expected_configuration: str,
    expected_model_name: str,
    expected_revision: str,
    expected_benchmark_sha256: str,
    expected_manifest_sha256: str,
    max_len: int,
) -> dict[str, Any]:
    required = {
        "trainable_state_dict",
        "configuration",
        "fold",
        "labels",
        "base_model_revision",
        "benchmark_sha256",
        "manifest_sha256",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise _invalid_transformer("o checkpoint esta incompleto")
    configuration = checkpoint["configuration"]
    if not isinstance(configuration, dict):
        raise _invalid_transformer("a configuracao do checkpoint e invalida")
    expected_values = {
        "configuration": expected_configuration,
        "model_name": expected_model_name,
        "model_revision": expected_revision,
        "max_len": max_len,
    }
    if any(configuration.get(key) != value for key, value in expected_values.items()):
        raise _invalid_transformer("a configuracao do checkpoint diverge do manifesto")
    if checkpoint["fold"] != fold or checkpoint["labels"] != list(labels):
        raise _invalid_transformer("o fold ou os rotulos divergem do manifesto")
    if checkpoint["base_model_revision"] != expected_revision:
        raise _invalid_transformer("a revisao do modelo-base diverge do manifesto")
    if checkpoint["benchmark_sha256"] != expected_benchmark_sha256:
        raise _invalid_transformer("o hash do benchmark diverge do manifesto")
    if checkpoint["manifest_sha256"] != expected_manifest_sha256:
        raise _invalid_transformer("o hash dos folds diverge do manifesto")
    state = checkpoint["trainable_state_dict"]
    if not isinstance(state, dict) or not state:
        raise _invalid_transformer("o estado treinado esta vazio")
    return state


def _resolve_device(torch: Any, preference: str):
    if preference == "cuda" and not torch.cuda.is_available():
        raise ModelSetupError(
            "inference_device_unavailable",
            "A GPU configurada para o Transformer nao esta disponivel.",
        )
    if preference == "cuda" or (preference == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def _materialize_bert_buffers(model: Any, torch: Any, max_positions: int) -> None:
    """Restore the two non-persistent BERT buffers omitted from state dictionaries."""

    replacements = {
        "bert.embeddings.position_ids": torch.arange(max_positions).expand(
            (1, -1)
        ),
        "bert.embeddings.token_type_ids": torch.zeros(
            (1, max_positions),
            dtype=torch.long,
        ),
    }
    meta_buffers = {
        name for name, buffer in model.named_buffers() if buffer.device.type == "meta"
    }
    if meta_buffers != set(replacements):
        raise _invalid_transformer("o modelo possui buffers internos inesperados")
    for name, value in replacements.items():
        owner = model
        parts = name.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        setattr(owner, parts[-1], value)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _invalid_transformer(detail: str) -> ModelSetupError:
    return ModelSetupError(
        "artifact_interface_invalid",
        f"Um artefato Transformer do ensemble e invalido: {detail}.",
    )
