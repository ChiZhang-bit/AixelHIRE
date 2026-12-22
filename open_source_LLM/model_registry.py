"""Paper-aligned local model names, paths, and ports."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPOSITORY_ROOT / "models"
RERANKER_MODELS_ROOT = MODELS_ROOT / "reranker_models"
BASE_RERANKER_PATH = RERANKER_MODELS_ROOT / "bge-reranker-v2-m3"
FINE_TUNED_RERANKER_PATH = RERANKER_MODELS_ROOT / "fine-tuned-reranker"

MODEL_SPECS = {
    "llama-scout": {
        "paper_name": "Llama-4-Scout",
        "path": MODELS_ROOT / "llama-scout",
        "port": 6666,
    },
    "qwen-plus": {
        "paper_name": "Qwen-3.5-Plus",
        "path": MODELS_ROOT / "qwen-plus",
        "port": 6671,
    },
}

PORT_MAP = {name: int(spec["port"]) for name, spec in MODEL_SPECS.items()}


def get_model_spec(name: str) -> dict:
    """Return a copy of a canonical local model specification."""
    try:
        return dict(MODEL_SPECS[name])
    except KeyError as error:
        choices = ", ".join(MODEL_SPECS)
        raise ValueError(f"Unknown local model '{name}'. Choose one of: {choices}") from error
