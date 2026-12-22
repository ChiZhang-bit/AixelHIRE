"""Modality-aware hierarchical chunking for AixelHIRE (paper Section 4.1.1)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class DataChunk:
    id: str
    parent_id: str
    item_id: str
    modality: str
    content: str
    schema: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataBlock:
    id: str
    parent_id: str
    modality: str
    content: str
    children: list[DataChunk] = field(default_factory=list)
    schema: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataItem:
    id: str
    source: str
    content: str
    children: list[DataBlock] = field(default_factory=list)
    schema: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hierarchy:
    items: list[DataItem]

    def iter_units(self) -> Iterable[DataItem | DataBlock | DataChunk]:
        for item in self.items:
            yield item
            for block in item.children:
                yield block
                yield from block.children

    def by_id(self) -> dict[str, DataItem | DataBlock | DataChunk]:
        return {unit.id: unit for unit in self.iter_units()}

    def to_dict(self) -> dict[str, Any]:
        return {"items": [asdict(item) for item in self.items]}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Hierarchy":
        items: list[DataItem] = []
        for raw_item in value["items"]:
            blocks: list[DataBlock] = []
            for raw_block in raw_item.pop("children", []):
                chunks = [DataChunk(**c) for c in raw_block.pop("children", [])]
                blocks.append(DataBlock(children=chunks, **raw_block))
            items.append(DataItem(children=blocks, **raw_item))
        return cls(items)


def _clean_text(value: Any) -> str:
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _text_passages(text: str, max_words: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages: list[str] = []
    for paragraph in paragraphs or [text]:
        words = paragraph.split()
        if len(words) <= max_words:
            passages.append(paragraph)
            continue
        step = max(1, max_words - overlap)
        passages.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), step))
    return [p for p in passages if p]


def _table_rows(table: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(table, dict) and isinstance(table.get("header"), list):
        headers = [str(x) for x in table["header"]]
        rows = table.get("rows") or table.get("data") or []
    elif isinstance(table, list) and table and all(isinstance(x, dict) for x in table):
        headers = list(dict.fromkeys(k for row in table for k in row))
        return headers, table
    elif isinstance(table, list) and table and isinstance(table[0], list):
        headers = [str(x) for x in table[0]]
        rows = table[1:]
    else:
        return [], []
    normalized = []
    for row in rows:
        normalized.append(row if isinstance(row, dict) else dict(zip(headers, row)))
    return headers, normalized


def _flatten_object(value: Any, prefix: str = "$") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        output: list[tuple[str, Any]] = []
        for key, child in value.items():
            output.extend(_flatten_object(child, f"{prefix}.{key}"))
        return output
    if isinstance(value, list):
        output = []
        for i, child in enumerate(value):
            output.extend(_flatten_object(child, f"{prefix}[{i}]"))
        return output
    return [(prefix, value)]


class HierarchicalChunker:
    """Build item -> modality block -> modality-specific chunk trees."""

    TABLE_KEYS = {"table", "tables", "rows", "tabular"}
    TEXT_KEYS = {"text", "passage", "paragraphs", "document", "documents"}
    SEMI_KEYS = {"semi_structured", "json", "records"}

    def __init__(self, text_chunk_words: int = 220, text_overlap_words: int = 30):
        self.text_chunk_words = text_chunk_words
        self.text_overlap_words = text_overlap_words

    def build(self, records: list[dict[str, Any]], sources: list[str] | None = None) -> Hierarchy:
        return Hierarchy([self._item(record, i, sources[i] if sources else str(i)) for i, record in enumerate(records)])

    def _item(self, record: dict[str, Any], index: int, source: str) -> DataItem:
        item_id = str(record.get("uid") or record.get("id") or f"item-{index:08d}")
        blocks: list[DataBlock] = []
        consumed: set[str] = set()
        for key, value in record.items():
            if key.startswith("_") or key in {"uid", "id"}:
                consumed.add(key)
                continue
            if value is None or value == "" or value == [] or value == {}:
                consumed.add(key)
                continue
            key_lower = key.lower()
            if key_lower in self.TABLE_KEYS:
                values = value if key_lower == "tables" and isinstance(value, list) else [value]
                for table in values:
                    blocks.append(self._table_block(item_id, len(blocks), table, key))
                consumed.add(key)
            elif key_lower in self.TEXT_KEYS:
                values = value if isinstance(value, list) else [value]
                for text in values:
                    blocks.append(self._text_block(item_id, len(blocks), _clean_text(text), key))
                consumed.add(key)
            elif key_lower in self.SEMI_KEYS:
                blocks.append(self._semi_block(item_id, len(blocks), value, key))
                consumed.add(key)
        remaining = {k: v for k, v in record.items() if k not in consumed and not k.startswith("_")}
        if remaining:
            blocks.append(self._semi_block(item_id, len(blocks), remaining, "record"))
        metadata = dict(record.get("_metadata", {}))
        metadata.update({"source": source, "aliases": list(record.get("_aliases", [item_id]))})
        item = DataItem(item_id, source, _clean_text({k: v for k, v in record.items() if not k.startswith("_")}),
                        blocks, metadata=metadata)
        item.schema = list(record.get("_schema_terms", []))
        return item

    def _table_block(self, item_id: str, number: int, table: Any, field: str) -> DataBlock:
        block_id = f"{item_id}::block::{number}"
        headers, rows = _table_rows(table)
        chunks = []
        for i, row in enumerate(rows):
            content = " | ".join(f"{h}: {row.get(h, '')}" for h in headers)
            chunks.append(DataChunk(f"{block_id}::chunk::{i}", block_id, item_id, "table", content,
                                    metadata={"headers": headers, "row": i}))
        if not chunks:
            chunks.append(DataChunk(f"{block_id}::chunk::0", block_id, item_id, "table", _clean_text(table),
                                    metadata={"headers": headers, "row": 0}))
        return DataBlock(block_id, item_id, "table", _clean_text(table), chunks, metadata={"field": field, "headers": headers})

    def _text_block(self, item_id: str, number: int, text: str, field: str) -> DataBlock:
        block_id = f"{item_id}::block::{number}"
        passages = _text_passages(text, self.text_chunk_words, self.text_overlap_words)
        chunks = [DataChunk(f"{block_id}::chunk::{i}", block_id, item_id, "text", p,
                            metadata={"passage": i}) for i, p in enumerate(passages)]
        return DataBlock(block_id, item_id, "text", text, chunks, metadata={"field": field})

    def _semi_block(self, item_id: str, number: int, value: Any, field: str) -> DataBlock:
        block_id = f"{item_id}::block::{number}"
        chunks = [DataChunk(f"{block_id}::chunk::{i}", block_id, item_id, "semi_structured",
                            f"{path}: {_clean_text(child)}", metadata={"path": path})
                  for i, (path, child) in enumerate(_flatten_object(value))]
        return DataBlock(block_id, item_id, "semi_structured", _clean_text(value), chunks,
                         metadata={"field": field})


def save_hierarchy(hierarchy: Hierarchy, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hierarchy.to_dict(), ensure_ascii=False), encoding="utf-8")


def load_hierarchy(path: str | Path) -> Hierarchy:
    return Hierarchy.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
