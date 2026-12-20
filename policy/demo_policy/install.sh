#!/bin/bash
set -euo pipefail

# Keep the SDK editable so both checkouts can be developed together.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SDK="${XPL_ROOT}/third_party/robosandbox_api"

if [[ ! -f "$SDK/pyproject.toml" ]]; then
    echo "From the XPolicyLab root, run git submodule update --init third_party/robosandbox_api" >&2
    exit 1
fi
python -m pip install -e "$XPL_ROOT" -e "${SDK}[rpc,adapters]"
