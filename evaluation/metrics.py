"""Retrieval, answer-quality, and efficiency metrics used in AixelHIRE."""

from __future__ import annotations

import re
import string
from typing import Iterable


def normalize_answer(value: str) -> str:
    value = str(value).lower()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def retrieval_hit(retrieved_aliases: list[set[str]], gold_ids: Iterable[str], k: int) -> float:
    gold = {str(value) for value in gold_ids}
    return float(any(gold & aliases for aliases in retrieved_aliases[:k]))


def rouge_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Return corpus-mean ROUGE F1 using the standard stemming implementation."""
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}
    for prediction, reference in zip(predictions, references):
        scores = scorer.score(reference, prediction)
        totals["rouge_1"] += scores["rouge1"].fmeasure
        totals["rouge_2"] += scores["rouge2"].fmeasure
        totals["rouge_l"] += scores["rougeL"].fmeasure
    return {key: value / max(1, len(predictions)) for key, value in totals.items()}


def bertscore_f1(predictions: list[str], references: list[str], model_type: str | None = None,
                 device: str | None = None, batch_size: int = 16) -> float:
    from bert_score import score

    kwargs = {"lang": "en", "verbose": False, "batch_size": batch_size}
    if model_type:
        kwargs["model_type"] = model_type
    if device:
        kwargs["device"] = device
    _, _, f1 = score(predictions, references, **kwargs)
    return float(f1.mean())
