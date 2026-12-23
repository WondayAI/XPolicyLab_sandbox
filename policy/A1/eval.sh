#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/A1${PYTHONPATH:+:$PYTHONPATH}"
export DATA_DIR="${DATA_DIR:-$PWD/../../../../models}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
