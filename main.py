"""Command-line interface for AixelHIRE offline, online, and evaluation workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data_io import DATASETS, default_qa_path
from evaluation.evaluator import evaluate_predictions, save_evaluation
from pipeline import run_offline, run_online_file


DEFAULT_CONFIG = "configs/hire.json"


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("Install PyYAML to load YAML configs, or use configs/hire.json") from error
    return yaml.safe_load(text)


def _override(config: dict[str, Any], section: str, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if value is not None:
            config[section][key] = value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="AixelHIRE", description="AixelHIRE data-lake question answering")
    subparsers = parser.add_subparsers(dest="command", required=True)

    offline = subparsers.add_parser("offline", help="Build representations/index and train the reranker")
    offline.add_argument("--config", default=DEFAULT_CONFIG)
    offline.add_argument("--dataset", choices=DATASETS, required=True)
    offline.add_argument("--data-lake-dir")
    offline.add_argument("--train-qa")
    offline.add_argument("--artifact-dir")
    offline.add_argument("--max-items", type=int, default=0)
    offline.add_argument("--max-training-questions", type=int, default=0)
    offline.add_argument("--reranker-stage", choices=("train", "prepare", "skip"), default="train")
    offline.add_argument("--embedding-model")
    offline.add_argument("--schema-model")
    offline.add_argument("--schema-dim", type=int)
    offline.add_argument("--content-dim", type=int)
    offline.add_argument("--schema-batch-size", type=int)
    offline.add_argument("--embedding-batch-size", type=int)
    offline.add_argument("--text-chunk-words", type=int)
    offline.add_argument("--text-overlap-words", type=int)
    offline.add_argument("--m-item", type=int)
    offline.add_argument("--m-block", type=int)
    offline.add_argument("--m-chunk", type=int)
    offline.add_argument("--gamma", type=float)
    offline.add_argument("--ef-construction", type=int)
    offline.add_argument("--reranker-base-model")
    offline.add_argument("--reranker-epochs", type=int)
    offline.add_argument("--reranker-learning-rate", type=float)
    offline.add_argument("--reranker-weight-decay", type=float)
    offline.add_argument("--reranker-warmup-ratio", type=float)
    offline.add_argument("--reranker-batch-size", type=int)
    offline.add_argument("--reranker-max-length", type=int)
    offline.add_argument("--hard-negatives", type=int)
    offline.add_argument("--random-negatives", type=int)
    offline.add_argument("--candidate-pool", type=int)
    offline.add_argument("--dry-run", action="store_true", help="Use local deterministic embeddings and no API schema calls")
    offline.add_argument("--heuristic-schema", action="store_true", help=argparse.SUPPRESS)

    online = subparsers.add_parser("online", help="Run retrieval or end-to-end QA over a QA split")
    online.add_argument("--config", default=DEFAULT_CONFIG)
    online.add_argument("--dataset", choices=DATASETS, required=True)
    online.add_argument("--qa-file")
    online.add_argument("--artifact-dir")
    online.add_argument("--output")
    online.add_argument("--task", choices=("retrieval", "qa"), default="qa")
    online.add_argument("--max-questions", type=int, default=0)
    online.add_argument("--include-content", action="store_true")
    online.add_argument("--top-k", type=int)
    online.add_argument("--ef-block", type=int)
    online.add_argument("--ef-chunk", type=int)
    online.add_argument("--chunk-candidate-multiplier", type=int)
    online.add_argument("--verification-threshold", type=float)
    online.add_argument("--correction-expansion", type=int)
    online.add_argument("--reranker-model")
    online.add_argument("--llm-backend", choices=("openai", "local"))
    online.add_argument("--llm-model")
    online.add_argument("--temperature", type=float)
    online.add_argument("--filter-threshold", type=float)
    online.add_argument("--dry-run", action="store_true", help="Use local deterministic embeddings and no API schema calls")
    online.add_argument("--heuristic-schema", action="store_true", help=argparse.SUPPRESS)

    evaluate = subparsers.add_parser("evaluate", help="Compute retrieval, QA, and efficiency metrics")
    evaluate.add_argument("--config", default=DEFAULT_CONFIG)
    evaluate.add_argument("--dataset", choices=DATASETS, required=True)
    evaluate.add_argument("--qa-file")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--output")
    evaluate.add_argument("--hit-k", nargs="+", type=int)
    evaluate.add_argument("--offline-manifest")
    evaluate.add_argument("--bertscore-model")
    evaluate.add_argument("--device")
    evaluate.add_argument("--skip-bertscore", action="store_true")
    return parser


def _offline(args: argparse.Namespace, config: dict[str, Any]) -> None:
    _override(config, "representation", {key: getattr(args, key) for key in (
        "embedding_model", "schema_model", "schema_dim", "content_dim", "schema_batch_size",
        "embedding_batch_size", "text_chunk_words", "text_overlap_words")})
    _override(config, "index", {key: getattr(args, key) for key in (
        "m_item", "m_block", "m_chunk", "gamma", "ef_construction")})
    _override(config, "reranker", {
        "base_model": args.reranker_base_model, "epochs": args.reranker_epochs,
        "learning_rate": args.reranker_learning_rate, "weight_decay": args.reranker_weight_decay,
        "warmup_ratio": args.reranker_warmup_ratio, "batch_size": args.reranker_batch_size,
        "max_length": args.reranker_max_length, "hard_negatives": args.hard_negatives,
        "random_negatives": args.random_negatives, "candidate_pool": args.candidate_pool})
    result = run_offline(
        args.dataset, args.data_lake_dir or f"dataset/{args.dataset}/data_lake",
        args.train_qa or default_qa_path(args.dataset, "train"),
        args.artifact_dir or f"artifacts/{args.dataset}", config, args.max_items,
        args.max_training_questions, args.reranker_stage, args.dry_run, args.heuristic_schema or args.dry_run)
    print(json.dumps(result, indent=2))


def _online(args: argparse.Namespace, config: dict[str, Any]) -> None:
    _override(config, "retrieval", {key: getattr(args, key) for key in (
        "top_k", "ef_block", "ef_chunk", "chunk_candidate_multiplier")})
    _override(config, "reranker", {"verification_threshold": args.verification_threshold,
                                   "correction_expansion": args.correction_expansion})
    _override(config, "reasoning", {"backend": args.llm_backend, "model": args.llm_model, "temperature": args.temperature,
                                    "filter_threshold": args.filter_threshold})
    output = args.output or f"results/{args.dataset}/{args.task}.jsonl"
    count = run_online_file(
        args.dataset, args.qa_file or default_qa_path(args.dataset, "test"), output,
        args.artifact_dir or f"artifacts/{args.dataset}", config, args.task,
        args.max_questions, args.include_content, args.dry_run, args.heuristic_schema or args.dry_run,
        args.reranker_model)
    print(f"Wrote {count} predictions to {output}")


def _evaluate(args: argparse.Namespace, config: dict[str, Any]) -> None:
    summary = evaluate_predictions(
        args.dataset, args.qa_file or default_qa_path(args.dataset, "test"), args.predictions,
        tuple(args.hit_k or config["evaluation"]["hit_k"]), not args.skip_bertscore,
        args.bertscore_model or config["evaluation"].get("bertscore_model"), args.device,
        args.offline_manifest)
    output = args.output or f"results/{args.dataset}/metrics.json"
    save_evaluation(summary, output)
    print(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    {"offline": _offline, "online": _online, "evaluate": _evaluate}[args.command](args, config)


if __name__ == "__main__":
    main()
