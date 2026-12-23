#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MASTER_ADDR=127.0.0.1 MASTER_PORT="$(bash ../../utils/get_free_port.sh)" RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
exec bash ../../scripts/run_eval.sh "${PWD##*/}" "$@"
