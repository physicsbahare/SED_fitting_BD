#!/usr/bin/env bash
set -u
set -o pipefail
BD=/mnt/bahareh/projects/Brown_Dwarf_Search
ASSETS=/mnt/E_202/SED_Comparison_Assets
PY=/mnt/bahareh/miniforge3/envs/phd/bin/python
CODE="$(cd "$(dirname "$0")" && pwd)"
SESSION=bd07c_scale_tracks
SCRIPT=bd_sed07c_scale_tracks.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$CODE" || exit 1
complete() {
    local out="$BD/results/sed07c_${1}_v1"
    [ -s "$out/review_sed07c_${1}.zip" ] &&
    [ "$(cat "$out/exit_code.txt" 2>/dev/null)" = 0 ] &&
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status")=="COMPLETE_WITH_REVIEW" else 1)' "$out/summary.json" 2>/dev/null
}
if [ "${1:-}" = --worker ]; then
    for mode in scale tracks; do
        OUT="$BD/results/sed07c_${mode}_v1"
        mkdir -p "$OUT" || exit 1
        if complete "$mode"; then continue; fi
        rm -f "$OUT/exit_code.txt"
        (
            echo "===== START $mode $(date -Is) ====="
            "$PY" -m py_compile "$SCRIPT" &&
            "$PY" -u "$SCRIPT" --bd "$BD" --assets "$ASSETS" --mode "$mode"
        ) 2>&1 | tee -a "$OUT/run.log"
        rc=$?
        printf '%s\n' "$rc" > "$OUT/exit_code.tmp"
        mv "$OUT/exit_code.tmp" "$OUT/exit_code.txt"
        if [ "$rc" -ne 0 ]; then exit "$rc"; fi
    done
    exit 0
fi
if ! tmux has-session -t "=$SESSION" 2>/dev/null; then
    if ! complete scale || ! complete tracks; then
        printf -v cmd 'bash %q --worker' "$CODE/run_sed07c.sh"
        tmux new-session -d -s "$SESSION" "$cmd" || exit 1
    fi
fi
while tmux has-session -t "=$SESSION" 2>/dev/null; do
    printf '\033[2J\033[H'
    date
    for mode in scale tracks; do
        OUT="$BD/results/sed07c_${mode}_v1"
        printf '\n===== %s =====\n' "$mode"
        if complete "$mode"; then echo COMPLETE
        elif [ -f "$OUT/exit_code.txt" ]; then echo "FAILED OR INCOMPLETE (exit $(cat "$OUT/exit_code.txt"))"
        elif [ -f "$OUT/run.log" ]; then echo "STARTED OR IN PROGRESS"
        else echo "NOT STARTED"; fi
        cat "$OUT/progress.json" 2>/dev/null || :
        printf '\n'
        tail -n 7 "$OUT/run.log" 2>/dev/null || :
    done
    sleep 5
done
rc=0
for mode in scale tracks; do
    OUT="$BD/results/sed07c_${mode}_v1"
    printf '\n===== FINAL %s =====\n' "$mode"
    if complete "$mode"; then
        echo COMPLETE
        cat "$OUT/summary.json"
        ls -lh "$OUT/review_sed07c_${mode}.zip"
    else
        echo "FAILED OR NOT STARTED"
        tail -n 30 "$OUT/run.log" 2>/dev/null || :
        rc=1
    fi
done
exit "$rc"
