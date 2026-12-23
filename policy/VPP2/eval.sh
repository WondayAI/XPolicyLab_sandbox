#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export VPP2_TORCH_LOAD_MMAP=1
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
