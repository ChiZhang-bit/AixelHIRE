#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-HybridQA}"
python main.py online --dataset "$DATASET" --task qa
