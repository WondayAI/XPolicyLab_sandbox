#!/usr/bin/env bash
# Usage: eval.sh BENCH TASK CHECKPOINT ROBOT SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV
set -euo pipefail

policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$policy_dir/../../scripts/run_eval.sh" "$(basename "$policy_dir")" "$@"
