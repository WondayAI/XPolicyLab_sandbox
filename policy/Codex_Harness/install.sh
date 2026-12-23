#!/usr/bin/env bash
# Install XPolicyLab and the pinned SDK into the active Python environment.
set -euo pipefail

bash "$(dirname "${BASH_SOURCE[0]}")/../demo_policy/install.sh"
if ! command -v codex >/dev/null; then
    echo "Install the Codex CLI too, for example with: npm install -g @openai/codex" >&2
    exit 1
fi
codex --version
