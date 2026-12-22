#!/usr/bin/env bash
set -euo pipefail

bash "$(dirname "${BASH_SOURCE[0]}")/../demo_policy/install.sh"
python -m pip install 'openai>=2.37'
