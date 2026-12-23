#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/gr00t_n17${PYTHONPATH:+:$PYTHONPATH}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
