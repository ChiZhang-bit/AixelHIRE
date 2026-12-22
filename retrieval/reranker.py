"""Reranker verification, correction, and fine-tuning data pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import math

from retrieval.coarse_to_fine import CoarseToFineRetriever, RetrievalResult


class Reranker(Protocol):
    def score(self, question: str, evidence: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Online scorer for checkpoints produced during AixelHIRE's offline stage."""

    def __init__(self, model_path: str, max_length: int = 512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device).eval()
        self.max_length = max_length

    def score(self, question: str, evidence: list[str]) -> list[float]:
        if not evidence:
            return []
        tokens = self.tokenizer([question] * len(evidence), evidence, padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**tokens).logits.flatten().cpu().tolist()
        probabilities = []
        for value in logits:
            value = float(value)
            if value >= 0:
                probabilities.append(1.0 / (1.0 + math.exp(-value)))
            else:
                exponential = math.exp(value)
                probabilities.append(exponential / (1.0 + exponential))
        return probabilities


def verify_and_correct(question: str, initial: list[RetrievalResult], retriever: CoarseToFineRetriever,
                       query_vector, reranker: Reranker | None, threshold: float = 0.5,
                       expansion: int = 3) -> tuple[list[RetrievalResult], bool | None]:
    if reranker is None:
        return initial, None
    if not initial:
        return initial, False
    scores = reranker.score(question, [x.item_content for x in initial])
    if max(scores, default=0.0) >= threshold:
        for result, score in zip(initial, scores):
            result.support_score = score
        return [x for _, x in sorted(zip(scores, initial), key=lambda pair: pair[0], reverse=True)], True
    expanded = retriever.retrieve(query_vector, retriever.top_k * expansion)
    expanded_scores = reranker.score(question, [x.item_content for x in expanded])
    for result, score in zip(expanded, expanded_scores):
        result.support_score = score
    corrected = [x for _, x in sorted(zip(expanded_scores, expanded), key=lambda pair: pair[0], reverse=True)[: retriever.top_k]]
    return corrected, False


@dataclass
class RankingExample:
    question: str
    positive: str
    negatives: list[str]


def write_training_examples(examples: list[RankingExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(x), ensure_ascii=False) + "\n" for x in examples), encoding="utf-8")
