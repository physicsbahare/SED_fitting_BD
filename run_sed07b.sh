#!/usr/bin/env bash
set -u
set -o pipefail
BD=/mnt/bahareh/projects/Brown_Dwarf_Search
PY=/mnt/bahareh/miniforge3/envs/phd/bin/python
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT="$BD/results/sed07b_scale_v1"
SESSION=bd07b_scale
SCRIPT=bd_sed07b_posterior_scale.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
mkdir -p "$OUT" || exit 1
cd "$CODE" || exit 1
complete() {
    [ -s "$OUT/review_sed07b_scale.zip" ] &&
    [ "$(cat "$OUT/exit_code.txt" 2>/dev/null)" = 0 ] &&
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status") in ("COMPLETE","COMPLETE_WITH_REVIEW") else 1)' "$OUT/summary.json" 2>/dev/null
}
if [ "${1:-}" = --worker ]; then
    (
        echo "===== START $(date -Is) ====="
        "$PY" -m py_compile "$SCRIPT" && "$PY" -u "$SCRIPT" --bd "$BD"
    ) 2>&1 | tee -a "$OUT/run.log"
    rc=$?
    printf '%s\n' "$rc" > "$OUT/exit_code.tmp"
    mv "$OUT/exit_code.tmp" "$OUT/exit_code.txt"
    exit "$rc"
fi
if ! tmux has-session -t "=$SESSION" 2>/dev/null && ! complete; then
    rm -f "$OUT/exit_code.txt"
    printf -v cmd 'bash %q --worker' "$CODE/run_sed07b.sh"
    tmux new-session -d -s "$SESSION" "$cmd" || exit 1
fi
while tmux has-session -t "=$SESSION" 2>/dev/null; do
    printf '\033[2J\033[H'
    date
    echo "===== SED07b RUNNING ====="
    cat "$OUT/progress.json" 2>/dev/null || :
    echo
    tail -n 10 "$OUT/run.log" 2>/dev/null || :
    sleep 5
done
if complete; then
    echo "===== SED07b COMPLETE ====="
    cat "$OUT/summary.json"
    ls -lh "$OUT/review_sed07b_scale.zip"
    rc=0
else
    echo "===== SED07b FAILED OR INCOMPLETE ====="
    tail -n 30 "$OUT/run.log" 2>/dev/null || :
    cat "$OUT/summary.json" 2>/dev/null || :
    rc=1
fi
echo
echo "===== PREVIOUS EVOLUTION JOB STATUS (READ ONLY) ====="
EV="$BD/results/sed06f_evolution_v2"
if tmux has-session -t '=bd07_evolution' 2>/dev/null; then echo RUNNING; fi
cat "$EV/summary.json" 2>/dev/null || :
ls -lh "$EV/review_sed06f_evolution.zip" 2>/dev/null || :
exit "$rc"
