#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-HybridQA}"
python main.py offline --dataset "$DATASET" --reranker-stage train
