#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/GalaxeaVLA/src${PYTHONPATH:+:$PYTHONPATH}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
