"""Command line validation for the locally configured model ensemble."""

from __future__ import annotations

import json
import sys

from .errors import ModelSetupError
from .registry import load_registry


def main() -> int:
    try:
        registry = load_registry()
    except ModelSetupError as error:
        print(f"Erro [{error.code}]: {error.public_message}", file=sys.stderr)
        return 1

    default_ensemble = registry.get()
    report = {
        "status": "ready",
        "default_model": registry.default_model_id,
        "models": [
            {
                "id": model_id,
                "display_name": manifest.display_name,
                "available": registry.is_available(model_id),
            }
            for model_id, manifest in registry.manifests.items()
        ],
        "members": len(default_ensemble.members),
        "classes": list(default_ensemble.manifest.labels),
        "default_artifact_size_bytes": default_ensemble.artifact_size_bytes,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
