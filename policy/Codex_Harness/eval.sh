#!/usr/bin/env bash
# Usage: eval.sh BENCH TASK MODEL ROBOT SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$root/scripts/run_eval.sh" Codex_Harness "$@"
