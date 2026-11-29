#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
uv pip freeze --python environments/baseline/bin/python --exclude-editable > environments/requirements.lock
uv pip freeze --python environments/experiments/bin/python --exclude-editable > environments/experiments.freeze
if ! cmp -s environments/requirements.lock environments/experiments.freeze; then
  diff -u environments/requirements.lock environments/experiments.freeze
  exit 1
fi
