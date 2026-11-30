#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

WORKSPACE="${1:-baseline}"
NAME="${2:-original-seed0}"
PY="${PROJECT_ROOT}/environments/${WORKSPACE}/bin/python"

for scheduler in ddpm ddim; do
  for steps in 5 10 20; do
    echo "=== ${scheduler} / ${steps} denoising steps ==="
    "$PY" scripts/evaluate_inference.py \
      --workspace "$WORKSPACE" \
      --name "$NAME" \
      --scheduler "$scheduler" \
      --steps "$steps" \
      --eval-seed 12345 \
      --batch-size 16
  done
done

"$PY" scripts/aggregate_results.py --output-dir results/comparison
