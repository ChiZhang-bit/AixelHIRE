"""Dataset adapters for AixelHIRE's data-lake and QA formats."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DATASETS = ("HybridQA", "HiTab", "FeTaQA")


@dataclass(frozen=True)
class QASample:
    question_id: str
    question: str
    answer: str
    gold_document_ids: tuple[str, ...]
    metadata: dict[str, Any]


def _unique(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value is not None and str(value)))


def read_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return value


def load_qa_samples(dataset: str, path: str | Path) -> list[QASample]:
    samples: list[QASample] = []
    for index, row in enumerate(read_json_or_jsonl(path)):
        if dataset == "HybridQA":
            question_id = row.get("question_id")
            answer = row.get("answer-text", "")
            gold = _unique((row.get("document_uid"), row.get("table_id")))
        elif dataset == "HiTab":
            question_id = row.get("question_uid")
            answer = row.get("answer", "")
            gold = _unique((row.get("document_uid"),))
        elif dataset == "FeTaQA":
            question_id = row.get("feta_id")
            answer = row.get("answer", "")
            gold = _unique((row.get("document_id"), row.get("table_source_json")))
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")
        samples.append(QASample(str(question_id if question_id is not None else index), row["question"],
                                str(answer), tuple(gold), row))
    return samples


def normalize_data_item(dataset: str, raw: dict[str, Any], source: str | Path) -> dict[str, Any]:
    source = Path(source)
    item_id = str(raw.get("uid") or raw.get("document_uid") or raw.get("document_id") or source.stem)
    aliases = _unique((item_id, source.stem, raw.get("table_id"), raw.get("document_uid"),
                       raw.get("document_id"), raw.get("table_source_json")))
    common = {
        "uid": item_id,
        "_aliases": aliases,
        "_metadata": {"dataset": dataset, "source": source.name, "source_id": source.stem},
    }
    if dataset == "HybridQA":
        header_terms = [cell for row in raw.get("header", [])
                        for cell in (row if isinstance(row, list) else [row])]
        common.update({
            "table": raw.get("table") or raw.get("table_array") or [],
            "tables": raw.get("tables", []),
            "text": raw.get("text") or raw.get("context_text") or [raw.get("intro", ""), raw.get("section_text", "")],
            "semi_structured": raw.get("table_description") or (raw.get("hyperlink") if not raw.get("text") else {}) or {},
            "_schema_terms": _unique((raw.get("title"), raw.get("section_title"), *header_terms)),
        })
    elif dataset == "HiTab":
        common.update({
            "tables": raw.get("tables", []),
            "text": raw.get("text", []),
            "semi_structured": raw.get("table_description", {}),
            "_schema_terms": ["financial table", "table description"],
        })
    elif dataset == "FeTaQA":
        common.update({
            "table": raw.get("table") or raw.get("table_array") or [],
            "text": raw.get("text") or raw.get("context_text") or "",
            "_schema_terms": _unique((raw.get("table_page_title"), raw.get("table_section_title"))),
        })
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return common


def iter_data_lake(dataset: str, directory: str | Path, limit: int = 0):
    paths = sorted(Path(directory).glob("*.json"))
    if limit > 0:
        paths = paths[:limit]
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {"data": raw}
        yield normalize_data_item(dataset, raw, path), path.name


def default_qa_path(dataset: str, split: str) -> Path:
    mapping = {
        "HybridQA": Path("dataset/HybridQA/qa_data") / f"{split}.json",
        "HiTab": Path("dataset/HiTab") / f"1213_QA_{split}.json",
        "FeTaQA": Path("dataset/FeTaQA") / f"{split}_qa.jsonl",
    }
    path = mapping[dataset]
    if dataset == "HybridQA" and not path.is_file():
        flat_path = path.parent.parent / path.name
        if flat_path.is_file():
            return flat_path
    return path
