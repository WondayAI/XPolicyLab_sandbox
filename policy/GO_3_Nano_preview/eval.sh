#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
POLICY_DIR=$PWD
source configs/runtime.conf
export STAT_PATH="$PWD/assets/stats/robotwin.json" WAM_policy_INFER_LEGACY_STATE_LAYOUT=identity
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
