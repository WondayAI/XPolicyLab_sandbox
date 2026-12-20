#!/bin/bash
set -e

# Output convention: data/<bench_name>-<ckpt_name>-<env_cfg_type>
bench_name=$1
ckpt_name=$2
env_cfg_type=$3
expert_data_num=${4:-}

if [[ $# -lt 3 || $# -gt 4 || -z "${bench_name}" || -z "${ckpt_name}" || -z "${env_cfg_type}" ||
      ( $# -eq 4 && ! ${expert_data_num} =~ ^[0-9]+$ ) ]]; then
  echo "Usage: bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> [expert_data_num]" >&2
  exit 2
fi

data_setting="${bench_name}-${ckpt_name}-${env_cfg_type}"
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[demo_policy] process_data stub: would write to ${POLICY_DIR}/data/${data_setting}"
echo "[demo_policy] Implement process_data.py and invoke it from this script."
