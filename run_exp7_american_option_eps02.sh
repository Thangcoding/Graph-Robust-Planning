#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export EXP7_ENV=american_option
exec bash run_exp7_gambler_eps02.sh
