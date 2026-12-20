#!/bin/bash
set -euo pipefail

if [[ $# -ne 9 || -z "$1" || -z "$2" || -z "$4" || -z "$5" || -z "$6" || -z "$7" || -z "$8" || -z "$9" ]]; then
    echo "Usage: bash eval.sh BENCH TASK CHECKPOINT ROBOT SEED POLICY_GPU ENV_GPU POLICY_ENV ENV_ENV" >&2
    exit 2
fi

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
seed=${5}
policy_gpu_id=${6}
env_gpu_id=${7}
policy_conda_env=${8}
eval_env_conda_env=${9}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"

exec bash "${XPL_ROOT}/scripts/run_eval.sh" \
    "${policy_name}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${env_gpu_id}" \
    "${policy_conda_env}" \
    "${eval_env_conda_env}"
