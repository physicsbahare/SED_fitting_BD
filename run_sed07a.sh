#!/usr/bin/env bash
# Independent jobs: a failed self-test in one never prevents the other.
set -u
set -o pipefail
BD=/mnt/bahareh/projects/Brown_Dwarf_Search
ASSETS=/mnt/E_202/SED_Comparison_Assets
PY=/mnt/bahareh/miniforge3/envs/phd/bin/python
CODE="$(cd "$(dirname "$0")" && pwd)"
SELF="$CODE/run_sed07a.sh"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUTF8=1
cd "$CODE" || exit 1

configure() {
    MODE="$1"
    SESSION="bd07_$MODE"
    case "$MODE" in
        evolution)
            OUT="$BD/results/sed06f_evolution_v2"
            SCRIPT=bd_sed06f_evolution_review_v2.py
            ZIP=review_sed06f_evolution.zip
            ARGS=(--bd "$BD" --assets "$ASSETS")
            ;;
        posterior)
            OUT="$BD/results/sed07a_posterior_v1"
            SCRIPT=bd_sed07a_grid_posterior.py
            ZIP=review_sed07a_posterior.zip
            ARGS=(--bd "$BD" --draws 256)
            ;;
        *) return 2 ;;
    esac
}
complete() {
    [ -s "$OUT/$ZIP" ] &&
    { [ ! -f "$OUT/exit_code.txt" ] || [ "$(cat "$OUT/exit_code.txt")" = 0 ]; } &&
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status") in ("COMPLETE","COMPLETE_WITH_REVIEW") else 1)' "$OUT/summary.json" 2>/dev/null
}
if [ "${1:-}" = --worker ]; then
    configure "${2:-}" || exit 2
    mkdir -p "$OUT" || exit 1
    (
        echo "===== START $MODE $(date -Is) ====="
        "$PY" -m py_compile "$SCRIPT" &&
        "$PY" -u "$SCRIPT" "${ARGS[@]}"
    ) 2>&1 | tee -a "$OUT/run.log"
    rc=$?
    printf '%s\n' "$rc" > "$OUT/exit_code.tmp"
    mv "$OUT/exit_code.tmp" "$OUT/exit_code.txt"
    exit "$rc"
fi

for mode in evolution posterior; do
    configure "$mode" || exit 2
    mkdir -p "$OUT" || exit 1
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "$MODE already running"
        continue
    fi
    if complete; then
        echo "$MODE already complete"
        continue
    fi
    # Clear only this launcher's status marker, never old science outputs.
    rm -f "$OUT/exit_code.txt"
    printf -v cmd 'bash %q --worker %q' "$SELF" "$mode"
    if ! tmux new-session -d -s "$SESSION" "$cmd"; then
        echo 125 > "$OUT/exit_code.txt"
        echo "FAILED TO LAUNCH $MODE" >&2
    fi
done

while :; do
    printf '\033[2J\033[H'
    date
    active=0
    for mode in evolution posterior; do
        configure "$mode"
        printf '\n===== %s =====\n' "$mode"
        if tmux has-session -t "=$SESSION" 2>/dev/null; then
            active=1
            echo RUNNING
        elif complete; then
            echo COMPLETE
        else
            echo "FAILED OR INCOMPLETE (exit: $(cat "$OUT/exit_code.txt" 2>/dev/null || echo unknown))"
        fi
        cat "$OUT/progress.json" 2>/dev/null || :
        printf '\n'
        tail -n 8 "$OUT/run.log" 2>/dev/null || :
    done
    [ "$active" -eq 0 ] && break
    sleep 5
done

rc=0
for mode in evolution posterior; do
    configure "$mode"
    printf '\n===== FINAL: %s =====\n' "$mode"
    if complete; then
        echo COMPLETE
        cat "$OUT/summary.json"
        ls -lh "$OUT/$ZIP"
    else
        echo "FAILED OR INCOMPLETE"
        echo "Log: $OUT/run.log"
        tail -n 30 "$OUT/run.log" 2>/dev/null || :
        rc=1
    fi
done
exit "$rc"
