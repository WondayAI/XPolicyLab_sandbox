#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="${COGWAM_ROOT:-$PWD/CogWAM}${PYTHONPATH:+:$PYTHONPATH}"
: "${COGWAM_BASE_VLM:?export COGWAM_BASE_VLM=/path/to/RynnBrain1.1-2B (backbone weights are not redistributed; see download_checkpoint.py)}"
: "${COGWAM_DINO_MODEL:?export COGWAM_DINO_MODEL=/path/to/dinov3-vitb16 (backbone weights are not redistributed; see download_checkpoint.py)}"
export COGWAM_RUN_ROOT="${COGWAM_RUN_ROOT:-/tmp/hwm_cogwam_scratch/run_root}"
export COGWAM_DATA_ROOT="${COGWAM_DATA_ROOT:-/tmp/hwm_cogwam_scratch/data_root}"
mkdir -p "${COGWAM_RUN_ROOT}" "${COGWAM_DATA_ROOT}"
export COGWAM_QWEN35_DISABLE_CAUSAL_CONV1D="${COGWAM_QWEN35_DISABLE_CAUSAL_CONV1D:-1}"
export COGWAM_QWEN35_DISABLE_FLA="${COGWAM_QWEN35_DISABLE_FLA:-1}"
export COGWAM_QWEN35_ATTN_IMPLEMENTATION="${COGWAM_QWEN35_ATTN_IMPLEMENTATION:-sdpa}"
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
