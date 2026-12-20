#!/bin/bash
set -e

if [[ $# -ne 5 || -z "$1" || -z "$2" || -z "$3" || -z "$4" || -z "$5" ]]; then
  echo "Usage: bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <seed> <gpu_id>" >&2
  exit 2
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
seed=$4

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${seed}"
ckpt_dir="${POLICY_DIR}/checkpoints/${ckpt_setting}"

mkdir -p "${ckpt_dir}"
echo "[demo_policy] train stub: would write to ${ckpt_dir}"
echo "[demo_policy] Implement training and invoke it from this script."
