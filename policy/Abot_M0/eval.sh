#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/abot_m0${PYTHONPATH:+:$PYTHONPATH}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
