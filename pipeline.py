"""Offline construction and online execution pipelines for AixelHIRE."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from data_io import QASample, iter_data_lake, load_qa_samples
from indexing import BLOCK, CHUNK, ITEM, HierarchyAwareIndex
from preprocess import HierarchicalChunker, Hierarchy, load_hierarchy, save_hierarchy
from reasoning import PromptLLM, Reasoner, retrieval_to_evidence
from retrieval import CoarseToFineRetriever, CrossEncoderReranker, verify_and_correct
from training import RerankerTrainingConfig, train_reranker
from vector_representation import (APIEmbedder, DeterministicEmbedder, SchemaExtractor, encode_query,
                                   propagate_schema, save_vectors, vectorize_hierarchy)


def _query_vector(question: str, extractor: SchemaExtractor, embedder, schema_dim: int, content_dim: int):
    query_chunk = type("QueryChunk", (), {"id": "query", "content": question, "metadata": {}, "schema": []})()
    extractor.extract([query_chunk], batch_size=1)
    return encode_query(question, query_chunk.schema, embedder, schema_dim, content_dim)


def _alias_index(hierarchy: Hierarchy) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for item in hierarchy.items:
        for alias in [item.id, *item.metadata.get("aliases", [])]:
            aliases[str(alias)] = item.id
    return aliases


def build_reranker_examples(samples: list[QASample], hierarchy: Hierarchy,
                            retriever: CoarseToFineRetriever, extractor: SchemaExtractor,
                            embedder, schema_dim: int, content_dim: int, output_path: str | Path,
                            hard_negatives: int, random_negatives: int, candidate_pool: int,
                            seed: int = 42) -> int:
    rng = random.Random(seed)
    units, aliases = hierarchy.by_id(), _alias_index(hierarchy)
    item_ids = [item.id for item in hierarchy.items]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            positive_ids = list(dict.fromkeys(aliases[gold] for gold in sample.gold_document_ids if gold in aliases))
            if not positive_ids:
                continue
            query = _query_vector(sample.question, extractor, embedder, schema_dim, content_dim)
            retrieved = retriever.retrieve(query, candidate_pool)
            hard_ids = [result.item_id for result in retrieved if result.item_id not in positive_ids][:hard_negatives]
            excluded = set(positive_ids + hard_ids)
            random_pool = [item_id for item_id in item_ids if item_id not in excluded]
            random_ids = rng.sample(random_pool, min(random_negatives, len(random_pool)))
            negatives = [units[item_id].content for item_id in hard_ids + random_ids]
            for positive_id in positive_ids:
                row = {"question_id": sample.question_id, "question": sample.question,
                       "positive_id": positive_id, "positive": units[positive_id].content,
                       "negative_ids": hard_ids + random_ids, "negatives": negatives}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count


def run_offline(dataset: str, data_lake_dir: str | Path, train_qa_path: str | Path | None,
                artifact_dir: str | Path, config: dict[str, Any], max_items: int = 0,
                max_training_questions: int = 0, reranker_stage: str = "train",
                dry_run: bool = False, heuristic_schema: bool = False) -> dict[str, Any]:
    from utils.request_gpt import get_usage, reset_usage

    reset_usage()
    started = time.perf_counter()
    representation, index_config = config["representation"], config["index"]
    schema_dim, content_dim = representation["schema_dim"], representation["content_dim"]
    if not 0 < schema_dim < content_dim:
        raise ValueError("Require 0 < schema_dim < content_dim")
    records_and_sources = list(iter_data_lake(dataset, data_lake_dir, max_items))
    records, sources = zip(*records_and_sources) if records_and_sources else ([], [])
    hierarchy = HierarchicalChunker(representation["text_chunk_words"], representation["text_overlap_words"]).build(
        list(records), list(sources))
    chunks = [chunk for item in hierarchy.items for block in item.children for chunk in block.children]
    extractor = SchemaExtractor(not heuristic_schema, representation["schema_model"], representation["spacy_model"])
    extractor.extract(chunks, representation["schema_batch_size"])
    propagate_schema(hierarchy)
    embedder = DeterministicEmbedder() if dry_run else APIEmbedder(representation["embedding_model"])
    vectors = vectorize_hierarchy(hierarchy, embedder, schema_dim, content_dim,
                                  representation["embedding_batch_size"])
    degrees = {ITEM: index_config["m_item"], BLOCK: index_config["m_block"], CHUNK: index_config["m_chunk"]}
    index = HierarchyAwareIndex.build(hierarchy, vectors, degrees, index_config["gamma"],
                                      index_config["ef_construction"])

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_hierarchy(hierarchy, artifact_dir / "hierarchy.json")
    save_vectors(vectors, artifact_dir / "dual_vectors.npz")
    index.save(artifact_dir / "hierarchy_index.pkl")

    reranker_summary: dict[str, Any] = {"stage": reranker_stage}
    if reranker_stage != "skip":
        if not train_qa_path:
            raise ValueError("A training QA file is required unless --reranker-stage skip is used")
        samples = load_qa_samples(dataset, train_qa_path)
        if max_training_questions > 0:
            samples = samples[:max_training_questions]
        retrieval_config, reranker_config = config["retrieval"], config["reranker"]
        retriever = CoarseToFineRetriever(index, hierarchy, reranker_config["candidate_pool"],
                                          retrieval_config["ef_block"], retrieval_config["ef_chunk"],
                                          retrieval_config["chunk_candidate_multiplier"])
        training_file = artifact_dir / "reranker" / "train.jsonl"
        example_count = build_reranker_examples(
            samples, hierarchy, retriever, extractor, embedder, schema_dim, content_dim, training_file,
            reranker_config["hard_negatives"], reranker_config["random_negatives"],
            reranker_config["candidate_pool"], config["seed"])
        reranker_summary.update({"training_file": str(training_file), "training_examples": example_count})
        if reranker_stage == "train":
            training_config = RerankerTrainingConfig(
                model_name=reranker_config["base_model"], epochs=reranker_config["epochs"],
                learning_rate=reranker_config["learning_rate"], weight_decay=reranker_config["weight_decay"],
                warmup_ratio=reranker_config["warmup_ratio"], batch_size=reranker_config["batch_size"],
                max_length=reranker_config["max_length"],
                gradient_accumulation_steps=reranker_config["gradient_accumulation_steps"], seed=config["seed"])
            reranker_summary.update(train_reranker(training_file, artifact_dir / "reranker" / "model",
                                                   training_config))

    manifest = {
        "dataset": dataset, "items": len(hierarchy.items), "blocks": len(index.graphs[BLOCK]),
        "chunks": len(index.graphs[CHUNK]),
        "index_files": [
            name for name in (
                "hierarchy_index.pkl",
                "hierarchy_index.item.hnsw",
                "hierarchy_index.block.hnsw",
                "hierarchy_index.chunk.hnsw",
            ) if (artifact_dir / name).is_file()
        ],
        "config": config, "reranker": reranker_summary,
        "usage": get_usage(), "elapsed_seconds": time.perf_counter() - started,
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class OnlineEngine:
    """Load offline artifacts once and answer a QA workload without repeated initialization."""

    def __init__(self, dataset: str, artifact_dir: str | Path, config: dict[str, Any],
                 dry_run: bool = False, heuristic_schema: bool = False,
                 reranker_model: str | Path | None = None):
        self.dataset, self.config = dataset, config
        artifact_dir = Path(artifact_dir)
        self.hierarchy = load_hierarchy(artifact_dir / "hierarchy.json")
        self.index = HierarchyAwareIndex.load(artifact_dir / "hierarchy_index.pkl")
        representation = config["representation"]
        self.schema_dim, self.content_dim = representation["schema_dim"], representation["content_dim"]
        self.embedder = DeterministicEmbedder() if dry_run else APIEmbedder(representation["embedding_model"])
        self.extractor = SchemaExtractor(not heuristic_schema, representation["schema_model"],
                                         representation["spacy_model"])
        retrieval = config["retrieval"]
        self.retriever = CoarseToFineRetriever(self.index, self.hierarchy, retrieval["top_k"],
                                               retrieval["ef_block"], retrieval["ef_chunk"],
                                               retrieval["chunk_candidate_multiplier"])
        if dry_run and not reranker_model:
            model_path = None
        elif reranker_model:
            model_path = Path(reranker_model)
            if not model_path.is_dir():
                raise FileNotFoundError(f"Reranker directory not found: {model_path}")
        else:
            from open_source_LLM.model_registry import FINE_TUNED_RERANKER_PATH
            trained_path = artifact_dir / "reranker" / "model"
            model_path = trained_path if trained_path.exists() else FINE_TUNED_RERANKER_PATH
        self.reranker = CrossEncoderReranker(str(model_path), config["reranker"]["max_length"]) if model_path is not None and model_path.exists() else None
        reasoning = config["reasoning"]
        self.reasoner = Reasoner(PromptLLM(reasoning["model"], reasoning["temperature"],
                                           reasoning.get("backend", "openai")),
                                 reasoning["filter_threshold"])

    def run(self, sample: QASample, task: str = "qa", include_content: bool = False) -> dict[str, Any]:
        from utils.request_gpt import get_usage, reset_usage

        reset_usage()
        started = time.perf_counter()
        query = _query_vector(sample.question, self.extractor, self.embedder, self.schema_dim, self.content_dim)
        retrieval = self.config["retrieval"]
        results = self.retriever.retrieve(query)
        results, verified = verify_and_correct(
            sample.question, results, self.retriever, query, self.reranker,
            self.config["reranker"]["verification_threshold"],
            self.config["reranker"]["correction_expansion"])
        row: dict[str, Any] = {
            "question_id": sample.question_id, "question": sample.question,
            "gold_answer": sample.answer, "gold_document_ids": list(sample.gold_document_ids),
            "retrieved_ids": [result.item_id for result in results],
            "retrieval": [self._result_record(rank, result, include_content) for rank, result in enumerate(results, 1)],
            "retrieval_verified": verified,
        }
        if task == "qa":
            reasoning_result = self.reasoner.run(
                sample.question, retrieval_to_evidence(results, self.hierarchy.by_id(), self.index, query))
            row.update(reasoning_result)
        row["latency_seconds"] = time.perf_counter() - started
        row["usage"] = get_usage()
        return row

    @staticmethod
    def _result_record(rank: int, result, include_content: bool) -> dict[str, Any]:
        value = {"rank": rank, "item_id": result.item_id, "item_aliases": result.item_aliases,
                 "chunk_id": result.chunk_id, "distance": result.distance,
                 "support_score": result.support_score}
        if include_content:
            value.update({"item_content": result.item_content, "chunk_content": result.chunk_content})
        return value


def run_online_file(dataset: str, qa_path: str | Path, output_path: str | Path,
                    artifact_dir: str | Path, config: dict[str, Any], task: str = "qa",
                    max_questions: int = 0, include_content: bool = False,
                    dry_run: bool = False, heuristic_schema: bool = False,
                    reranker_model: str | Path | None = None) -> int:
    samples = load_qa_samples(dataset, qa_path)
    if max_questions > 0:
        samples = samples[:max_questions]
    engine = OnlineEngine(dataset, artifact_dir, config, dry_run, heuristic_schema, reranker_model)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(engine.run(sample, task, include_content), ensure_ascii=False) + "\n")
    return len(samples)
