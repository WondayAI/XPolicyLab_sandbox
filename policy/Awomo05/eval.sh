#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
weights_dir=${AWOMO05_WEIGHTS:-$PWD/weights}
export AWOMO05_QWEN_VL=${AWOMO05_QWEN_VL:-$weights_dir/Qwen3-VL-4B-Instruct}
export AWOMO05_FLUX2_VAE=${AWOMO05_FLUX2_VAE:-$weights_dir/FLUX.2-klein-base-4B/vae}
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
