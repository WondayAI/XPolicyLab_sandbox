#!/usr/bin/env bash
# Usage: run_eval.sh POLICY BENCH TASK CHECKPOINT ROBOT ACTION SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$script_dir/.." && pwd)"
sdk="$root/third_party/robosandbox_api"
if [[ ! -f "$sdk/src/robosandbox_api/__init__.py" ]]; then
    echo "Initialize the SDK with git submodule update --init third_party/robosandbox_api" >&2
    exit 1
fi

activate_eval_python() {
    if [[ "$1" == current ]]; then
        eval_python="$XPL_CALLER_PYTHON"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$1"
        eval_python="$CONDA_PREFIX/bin/python"
    fi
}

# The candidate receives grants on stdin or an inherited socket for repeated rounds.
if [[ "${1:-}" == --candidate ]]; then
    activate_eval_python "$2"
    export CUDA_VISIBLE_DEVICES="$3"
    shift 3
    exec "$eval_python" -m XPolicyLab.evaluation.runner "$@"
fi

if [[ $# -ne 11 ]]; then
    echo "Usage: $0 POLICY BENCH TASK CHECKPOINT ROBOT ACTION SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV" >&2
    exit 2
fi

# Resolve "current" before the examiner changes PATH for both processes.
if [[ "${10}" == current || "${11}" == current ]]; then
    XPL_CALLER_PYTHON="$(command -v python)"
    export XPL_CALLER_PYTHON
fi
activate_eval_python "${11}"
export CUDA_VISIBLE_DEVICES="$9"
options=(--mode "${EVAL_ENV_TYPE:-sim}" --benchmark "$2" --task "$3" --robot "$5" --seed "$7")
if [[ -n "${NUM_ENVS:-}" ]]; then options+=(--num-envs "$NUM_ENVS"); fi
if [[ -n "${EVAL_MAX_STEPS:-}" ]]; then options+=(--max-steps "$EVAL_MAX_STEPS"); fi
if [[ -n "${EVAL_EPISODES:-}" ]]; then options+=(--episodes "$EVAL_EPISODES"); fi
if [[ -n "${EVAL_TIMEOUT_S:-}" ]]; then options+=(--timeout-s "$EVAL_TIMEOUT_S"); fi
candidate=(bash "$script_dir/run_eval.sh" --candidate "${10}" "$8" --policy "$1")
if [[ -n "$4" && "$4" != null ]]; then candidate+=(--checkpoint "$4"); fi
if [[ -n "$6" && "$6" != null ]]; then candidate+=(--action-type "$6"); fi
exec "$eval_python" -m XPolicyLab.evaluation.examiner "${options[@]}" --command "${candidate[@]}"
