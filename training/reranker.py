"""Listwise fine-tuning for AixelHIRE's retrieval verifier (paper Eq. 13)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RerankerTrainingConfig:
    model_name: str = "BAAI/bge-reranker-v2-m3"
    epochs: int = 3
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    batch_size: int = 16
    max_length: int = 8192
    gradient_accumulation_steps: int = 1
    seed: int = 42


def train_reranker(train_file: str | Path, output_dir: str | Path,
                   config: RerankerTrainingConfig) -> dict[str, float | int | str]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    rows = [json.loads(line) for line in Path(train_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Reranker training file contains no examples")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=1, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.train()

    loader = DataLoader(rows, batch_size=config.batch_size, shuffle=True, collate_fn=lambda batch: batch)
    updates_per_epoch = math.ceil(len(loader) / config.gradient_accumulation_steps)
    total_updates = updates_per_epoch * config.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_updates * config.warmup_ratio), total_updates)
    optimizer.zero_grad(set_to_none=True)
    total_loss, steps = 0.0, 0
    for epoch in range(config.epochs):
        for batch_index, batch in enumerate(loader):
            questions: list[str] = []
            evidence: list[str] = []
            group_sizes: list[int] = []
            for row in batch:
                candidates = [row["positive"], *row["negatives"]]
                questions.extend([row["question"]] * len(candidates))
                evidence.extend(candidates)
                group_sizes.append(len(candidates))
            encoded = tokenizer(questions, evidence, padding=True, truncation=True,
                                max_length=config.max_length, return_tensors="pt").to(device)
            logits = model(**encoded).logits.flatten()
            losses, offset = [], 0
            for group_size in group_sizes:
                losses.append(-torch.log_softmax(logits[offset : offset + group_size], dim=0)[0])
                offset += group_size
            loss = torch.stack(losses).mean() / config.gradient_accumulation_steps
            loss.backward()
            total_loss += float(loss.detach()) * config.gradient_accumulation_steps
            steps += 1
            should_update = ((batch_index + 1) % config.gradient_accumulation_steps == 0
                             or batch_index + 1 == len(loader))
            if should_update:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"reranker epoch {epoch + 1}/{config.epochs}: loss={total_loss / steps:.6f}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.save_pretrained(output)
    tokenizer.save_pretrained(output)
    summary = {"training_examples": len(rows), "epochs": config.epochs,
               "mean_loss": total_loss / steps, "model_name": config.model_name}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
