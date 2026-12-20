#!/usr/bin/env bash
set -euo pipefail

policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$policy_dir/../../scripts/run_eval.sh" "$(basename "$policy_dir")" "$@"
