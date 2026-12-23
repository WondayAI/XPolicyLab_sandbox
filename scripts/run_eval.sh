#!/usr/bin/env bash
# Usage: run_eval.sh POLICY BENCH TASK CHECKPOINT ROBOT SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV
set -euo pipefail

if [[ "${1:-}" != --candidate && $# -ne 10 ]]; then
    echo "Usage: $0 POLICY BENCH TASK CHECKPOINT ROBOT SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$script_dir/.." && pwd)"
sdk="$root/third_party/robosandbox_api"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -f "$sdk/src/robosandbox_api/__init__.py" ]]; then
    echo "Initialize the SDK with git submodule update --init third_party/robosandbox_api" >&2
    exit 1
fi

activate_eval_python() {
    if [[ "$1" == current ]]; then
        eval_python="$XPL_CALLER_PYTHON"
    elif [[ -x "$1/bin/python" ]]; then
        eval_python="$1/bin/python"
    elif [[ -x "$1/.venv/bin/python" ]]; then
        eval_python="$1/.venv/bin/python"
    elif [[ -f "$1" && -x "$1" ]]; then
        eval_python="$1"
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

# Resolve "current" before the examiner changes PATH for both processes.
if [[ "$9" == current || "${10}" == current ]]; then
    XPL_CALLER_PYTHON="$(command -v python)"
    export XPL_CALLER_PYTHON
fi
activate_eval_python "${10}"
policy_env=$9
if [[ $policy_env == uv ]]; then
    policy_env=$("$eval_python" - "$root/policy/$1" <<'PYENV'
from pathlib import Path
import sys, yaml
adapter = Path(sys.argv[1])
project = yaml.safe_load((adapter / "deploy.yml").read_text())["policy_uv_env_path"]
print((adapter / Path(project).expanduser()).resolve())
PYENV
    )
fi
export CUDA_VISIBLE_DEVICES="$8"
options=(--mode "${EVAL_ENV_TYPE:-sim}" --benchmark "$2" --task "$3" --robot "$5" --seed "$6")
if [[ ${EVAL_DEPTH:-0} == 1 ]]; then options+=(--depth); fi
if [[ -n "${NUM_ENVS:-}" ]]; then options+=(--num-envs "$NUM_ENVS"); fi
if [[ -n "${EVAL_MAX_STEPS:-}" ]]; then options+=(--max-steps "$EVAL_MAX_STEPS"); fi
if [[ -n "${EVAL_EPISODES:-}" ]]; then options+=(--episodes "$EVAL_EPISODES"); fi
if [[ "${EVAL_ENV_TYPE:-sim}" == sim && "$2" == RoboDojo && "${EVAL_NUM:-native}" != native ]]; then
    options+=(--eval-num "$EVAL_NUM")
fi
if [[ -n "${EVAL_TIMEOUT_S:-}" ]]; then options+=(--timeout-s "$EVAL_TIMEOUT_S"); fi
candidate=(bash "$script_dir/run_eval.sh" --candidate "$policy_env" "$7" --policy "$1")
if [[ -n "$4" && "$4" != null ]]; then candidate+=("--checkpoint=$4"); fi
exec "$eval_python" -m XPolicyLab.evaluation.examiner "${options[@]}" --command "${candidate[@]}"
