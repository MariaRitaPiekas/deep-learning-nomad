#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export UV_HTTP_TIMEOUT=600
mkdir -p environments workspaces vendor logs
uv python install 3.10.20
if [[ ! -d visualnav-transformer/.git ]]; then
  git clone https://github.com/robodhruv/visualnav-transformer.git visualnav-transformer
fi
SOURCE_COMMIT=$(cat environments/source-commit.txt)
for variant in baseline experiments; do
  if [[ ! -e "workspaces/$variant/.git" ]]; then
    if [[ "$variant" == baseline ]]; then
      git -C visualnav-transformer worktree add --detach "../workspaces/$variant" "$SOURCE_COMMIT"
    else
      if git -C visualnav-transformer show-ref --verify --quiet refs/heads/final/experiments; then
        git -C visualnav-transformer worktree add "../workspaces/$variant" final/experiments
      else
        git -C visualnav-transformer worktree add -b final/experiments "../workspaces/$variant" "$SOURCE_COMMIT"
      fi
    fi
  fi
  if [[ ! -f "environments/$variant/pyvenv.cfg" ]]; then
    uv venv --python 3.10.20 "environments/$variant"
  fi
done
if [[ ! -d vendor/diffusion_policy/.git ]]; then
  git clone https://github.com/real-stanford/diffusion_policy.git vendor/diffusion_policy
  git -C vendor/diffusion_policy checkout "$(cat environments/diffusion-policy-commit.txt)"
fi
REQ=environments/requirements.lock
[[ -f "$REQ" ]] || REQ=environments/requirements.in
for variant in baseline experiments; do
  PY="environments/$variant/bin/python"
  uv pip install --python "$PY" -r "$REQ" --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
  uv pip install --python "$PY" --no-deps -e "workspaces/$variant/train"
  uv pip install --python "$PY" --no-deps -e vendor/diffusion_policy --config-settings editable_mode=compat
  uv pip check --python "$PY"
done
