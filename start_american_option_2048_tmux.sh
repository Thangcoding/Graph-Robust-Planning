#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

session="${SESSION_NAME:-robustmcgs-american-option-2048}"
command -v tmux >/dev/null || { printf 'Cần cài tmux trên máy này.\n' >&2; exit 1; }

if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'Phiên %s đã tồn tại.\n' "$session"
else
    conda_exe="${CONDA_EXE:-}"
    if [[ -z "$conda_exe" ]]; then
        conda_exe=$(type -P conda || true)
    fi
    if [[ -z "$conda_exe" ]]; then
        printf 'Cần cài Conda và đưa lệnh conda vào PATH.\n' >&2
        exit 1
    fi

    if ! "$conda_exe" run -n robustmcgs python --version >/dev/null 2>&1; then
        "$conda_exe" env create --file environment.yml
    fi

    tmux new-session -d -s "$session" -c "$PWD" \
        "$conda_exe" run --no-capture-output -n robustmcgs \
        bash run_american_option_2048_remaining.sh "$@"
    printf 'Đã khởi động phiên %s.\n' "$session"
fi

printf 'Xem tiến độ: tmux attach -t %q\n' "=$session"
