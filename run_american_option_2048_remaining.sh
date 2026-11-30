#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export RUN_NAME=american_option_2048_remaining
exec bash run_american_option_remaining.sh --sims 2048 "$@"
