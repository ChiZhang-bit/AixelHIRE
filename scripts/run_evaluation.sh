#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-HybridQA}"
python main.py evaluate \
  --dataset "$DATASET" \
  --predictions "results/${DATASET}/qa.jsonl" \
  --offline-manifest "artifacts/${DATASET}/manifest.json"
