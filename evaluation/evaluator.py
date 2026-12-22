"""Dataset-aware evaluation for AixelHIRE result JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from data_io import load_qa_samples
from evaluation.metrics import bertscore_f1, exact_match, retrieval_hit, rouge_scores


def _retrieved_aliases(row: dict[str, Any]) -> list[set[str]]:
    output = []
    for result in row.get("retrieval", []):
        aliases = result.get("item_aliases") or result.get("aliases") or []
        output.append({str(result.get("item_id")), *(str(value) for value in aliases)})
    if not output:
        output = [{str(value)} for value in row.get("retrieved_ids", [])]
    return output


def evaluate_predictions(dataset: str, qa_path: str | Path, predictions_path: str | Path,
                         hit_ks: tuple[int, ...] = (3, 5), compute_bertscore: bool = True,
                         bertscore_model: str | None = None, device: str | None = None,
                         offline_manifest: str | Path | None = None) -> dict[str, Any]:
    gold = {sample.question_id: sample for sample in load_qa_samples(dataset, qa_path)}
    rows = [json.loads(line) for line in Path(predictions_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    matched = [(row, gold[str(row.get("question_id") or row.get("id"))]) for row in rows
               if str(row.get("question_id") or row.get("id")) in gold]
    if not matched:
        raise ValueError("No prediction question ids match the QA file")
    summary: dict[str, Any] = {"dataset": dataset, "evaluated_questions": len(matched),
                               "qa_file_questions": len(gold),
                               "coverage": len(matched) / max(1, len(gold)) * 100}
    for k in hit_ks:
        summary[f"hit@{k}"] = mean(retrieval_hit(_retrieved_aliases(row), sample.gold_document_ids, k)
                                   for row, sample in matched) * 100

    answered = [(str(row.get("answer", "")), sample.answer) for row, sample in matched if "answer" in row]
    if answered and dataset in {"HybridQA", "HiTab"}:
        summary["exact_match"] = mean(exact_match(prediction, reference)
                                      for prediction, reference in answered) * 100
    elif answered and dataset == "FeTaQA":
        predictions, references = zip(*answered)
        summary.update({key: value * 100 for key, value in rouge_scores(list(predictions), list(references)).items()})
        if compute_bertscore:
            summary["bertscore_f1"] = bertscore_f1(list(predictions), list(references),
                                                   bertscore_model, device) * 100

    usage_rows = [row.get("usage", {}) for row, _ in matched]
    summary["online_efficiency"] = {
        "avg_input_tokens": mean(float(row.get("input_tokens", 0)) for row in usage_rows),
        "avg_output_tokens": mean(float(row.get("output_tokens", 0)) for row in usage_rows),
        "avg_latency_seconds": mean(float(row.get("latency_seconds", 0)) for row, _ in matched),
    }
    if offline_manifest:
        manifest = json.loads(Path(offline_manifest).read_text(encoding="utf-8"))
        count = max(1, int(manifest.get("items", 0)))
        usage = manifest.get("usage", {})
        summary["offline_efficiency"] = {
            "avg_input_tokens_per_item": float(usage.get("input_tokens", 0)) / count,
            "avg_output_tokens_per_item": float(usage.get("output_tokens", 0)) / count,
            "avg_latency_seconds_per_item": float(manifest.get("elapsed_seconds", 0)) / count,
        }
    return summary


def save_evaluation(summary: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
