"""Schema-content dual-view representation (paper Section 4.1.2)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from preprocess import DataBlock, DataChunk, DataItem, Hierarchy


class Embedder(Protocol):
    def encode(self, texts: list[str], dimensions: int) -> np.ndarray: ...


class APIEmbedder:
    def __init__(self, model: str = "text-embedding-3-large"):
        self.model = model

    def encode(self, texts: list[str], dimensions: int) -> np.ndarray:
        """Encode a batch of texts with the configured embedding API."""
        from utils.request_gpt import request_gpt_embedding_batch

        vectors = request_gpt_embedding_batch(texts, model=self.model, dimensions=dimensions)
        if vectors is None or len(vectors) != len(texts):
            raise RuntimeError("Embedding API returned no or incomplete results")
        return np.asarray(vectors, dtype=np.float32)


class DeterministicEmbedder:
    """Deterministic local embedder used by the CLI dry-run mode."""

    def encode(self, texts: list[str], dimensions: int) -> np.ndarray:
        output = np.zeros((len(texts), dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                output[row, int.from_bytes(digest, "little") % dimensions] += 1
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        return output / np.maximum(norms, 1e-12)


@dataclass
class DualVector:
    schema: np.ndarray
    content: np.ndarray

    @property
    def concatenated(self) -> np.ndarray:
        return np.concatenate([self.schema, self.content]).astype(np.float32)


class SchemaExtractor:
    def __init__(self, use_llm: bool = True, model: str = "qwen-plus", spacy_model: str = "en_core_web_sm"):
        self.use_llm, self.model = use_llm, model
        self.template = Path("prompt_template/schema_extract.md").read_text(encoding="utf-8")
        try:
            import spacy
            self.nlp = spacy.load(spacy_model)
        except (ImportError, OSError):
            self.nlp = None

    def candidates(self, chunk: DataChunk) -> list[str]:
        """Collect candidate schema terms from metadata and chunk text."""
        terms = list(chunk.metadata.get("headers", []))
        if self.nlp is not None:
            document = self.nlp(chunk.content)
            terms.extend(span.text for span in document.noun_chunks)
            terms.extend(entity.text for entity in document.ents)
            terms.extend(token.lemma_ for token in document if token.is_alpha and not token.is_stop)
        terms.extend(re.findall(r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\b", chunk.content))
        terms.extend(t for t in re.findall(r"\b[\w-]{4,}\b", chunk.content.lower())[:30])
        return list(dict.fromkeys(str(x).strip() for x in terms if str(x).strip()))

    def extract(self, chunks: list[DataChunk], batch_size: int = 16) -> None:
        """Assign compact schema terms to chunks, optionally refined by an LLM."""
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            profiles = {chunk.id: self.candidates(chunk) for chunk in batch}
            if self.use_llm:
                from utils.request_gpt import request_gpt_json_openai

                payload = [{"id": chunk.id, "text": chunk.content, "candidates": profiles[chunk.id]} for chunk in batch]
                prompt = self.template.replace("{{batch}}", json.dumps(payload, ensure_ascii=False))
                parsed = request_gpt_json_openai(prompt, model=self.model, temperature=0.0)
                if isinstance(parsed, dict) and isinstance(parsed.get("profiles"), list):
                    for profile in parsed["profiles"]:
                        if profile.get("id") in profiles and isinstance(profile.get("schema_terms"), list):
                            profiles[profile["id"]] = [str(x) for x in profile["schema_terms"]]
            for chunk in batch:
                chunk.schema = list(dict.fromkeys(profiles[chunk.id]))


def propagate_schema(hierarchy: Hierarchy) -> None:
    """Propagate chunk schema terms upward to their blocks and items."""
    for item in hierarchy.items:
        for block in item.children:
            block.schema = list(dict.fromkeys(term for chunk in block.children for term in chunk.schema))
        item.schema = list(dict.fromkeys([*item.schema, *(term for block in item.children for term in block.schema)]))


def vectorize_hierarchy(hierarchy: Hierarchy, embedder: Embedder, schema_dim: int = 256,
                        content_dim: int = 768, batch_size: int = 64) -> dict[str, DualVector]:
    """Build schema-content dual vectors for every hierarchy unit."""
    units = list(hierarchy.iter_units())
    vectors: dict[str, DualVector] = {}
    for start in range(0, len(units), batch_size):
        batch = units[start : start + batch_size]
        schema_text = [", ".join(unit.schema) for unit in batch]
        content_text = [unit.content for unit in batch]
        sv = embedder.encode(schema_text, schema_dim)
        cv = embedder.encode(content_text, content_dim)
        vectors.update({unit.id: DualVector(s, c) for unit, s, c in zip(batch, sv, cv)})
    return vectors


def encode_query(question: str, schema: list[str], embedder: Embedder, schema_dim: int,
                 content_dim: int) -> DualVector:
    """Encode a question and its schema terms into a dual-view query vector."""
    return DualVector(embedder.encode([", ".join(schema)], schema_dim)[0],
                      embedder.encode([question], content_dim)[0])


def save_vectors(vectors: dict[str, DualVector], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: vector.concatenated for key, vector in vectors.items()})


def load_vectors(path: str | Path, schema_dim: int) -> dict[str, DualVector]:
    with np.load(path) as data:
        return {key: DualVector(data[key][:schema_dim], data[key][schema_dim:]) for key in data.files}
