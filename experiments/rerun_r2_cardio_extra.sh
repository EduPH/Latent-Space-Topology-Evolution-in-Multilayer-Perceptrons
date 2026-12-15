#!/usr/bin/env bash
# Follow-up to rerun_r2.sh: the three cardiotocography outputs of the R2 supplement that
# rerun_r2.sh does not regenerate, on the current code (guarded H0 ladder, B=100 bootstrap,
# alpha=0.05, delta-net of 300 points, 2000 epochs):
#   single  one trained network: collapse-validation table (tab:cardio_single: full /
#           collapsed / control-one-more) and the bi-persistence band (diag_biband.png +
#           biband.json, Fig. cardio_biband -> CARDIO/diag_biband.png). One run gives both.
#   funnel  funnel control (32,16,8,4), iterative collapse over 5 seeds (sup:cardio_funnel).
#
# Run from the repository root, in the TensorFlow environment (see README):
#     bash experiments/rerun_r2_cardio_extra.sh            # both
#     bash experiments/rerun_r2_cardio_extra.sh funnel     # only some groups: single funnel
# Logs go to logs_r2/<timestamp>_cardio_extra/; the runner also writes its usual timestamped
# folder under results/cardio/. The script stops at the first error.
set -euo pipefail

PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$ROOT/logs_r2/${STAMP}_cardio_extra
mkdir -p "$LOG"
SEL=${*:-single funnel}
N_STEP=0
export LTEP_LADDER=guarded     # the default; set explicitly so the logs record it

step() {                       # step <name> <command...>
    local name=$1; shift
    N_STEP=$((N_STEP + 1))
    local f; f=$(printf "%s/%02d_%s.log" "$LOG" "$N_STEP" "$name")
    echo "[$(date '+%F %T')] START $name  ->  $f" | tee -a "$LOG/progress.txt"
    local t0=$SECONDS
    if ! "$@" > "$f" 2>&1; then
        echo "[$(date '+%F %T')] FAILED $name (see $f)" | tee -a "$LOG/progress.txt"
        tail -n 30 "$f"
        exit 1
    fi
    echo "[$(date '+%F %T')] DONE  $name  ($((SECONDS - t0)) s)" | tee -a "$LOG/progress.txt"
}
want() { [[ " $SEL " == *" $1 "* ]]; }

{ echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)";
  git status --short 2>/dev/null || true; echo "python: $($PY -V 2>&1)";
  echo "groups: $SEL"; echo "LTEP_LADDER=$LTEP_LADDER"; } > "$LOG/env.txt"

if want single; then
    step cardio_single_biband  $PY -m experiments.cardio --full --biband --n-boot 100 \
        --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05 --analysis-points 300
fi

if want funnel; then
    step cardio_funnel  $PY -m experiments.cardio --full --iterative --trials 5 --n-boot 100 \
        --hidden-widths 32,16,8,4 --epochs 2000 --alpha 0.05 --analysis-points 300
fi

echo "[$(date '+%F %T')] ALL DONE. Logs: $LOG" | tee -a "$LOG/progress.txt"
