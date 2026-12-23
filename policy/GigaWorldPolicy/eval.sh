#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/giga_world_policy/src:$PWD/giga_world_policy${PYTHONPATH:+:$PYTHONPATH}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
