#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export RUN_NAME=frozen_lake_2048_remaining
exec bash run_frozen_lake_remaining.sh --sims 2048 "$@"
