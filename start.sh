#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-action-space}"
shift || true

case "${MODE}" in
  action-space)
    python "${ROOT_DIR}/main.py" action-space --output "${ROOT_DIR}/data/action_space.json"
    ;;
  build-acc)
    python "${ROOT_DIR}/main.py" build-acc "$@"
    ;;
  render)
    python "${ROOT_DIR}/main.py" render "$@"
    ;;
  train-acc)
    bash "${ROOT_DIR}/ACC/train_ms_swift.sh"
    ;;
  *)
    echo "Usage: bash start.sh {action-space|render|build-acc|train-acc} [args...]"
    exit 2
    ;;
esac
