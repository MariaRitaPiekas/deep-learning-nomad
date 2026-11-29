#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs
environments/baseline/bin/python scripts/validate_data.py > logs/validate-data.log 2>&1
for variant in baseline experiments; do
  PY="$PROJECT_ROOT/environments/$variant/bin/python"
  uv pip check --python "$PY" > "logs/check-$variant.log" 2>&1
  "$PY" scripts/check_environment.py --workspace "$variant" > "logs/imports-$variant.log" 2>&1
  (cd "workspaces/$variant/train" && "$PY" train.py --help) > "logs/cli-$variant.log" 2>&1
  "$PY" -u scripts/run_nomad.py --workspace "$variant" --smoke > "logs/smoke-$variant.log" 2>&1
done
