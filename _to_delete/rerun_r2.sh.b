#!/usr/bin/env bash
# Regenerate every number of the R2 package affected by the Dec-2026 alignment of the tower
# reading with the paper (H0-only active transitions for H0 readings, a death at the last
# tracked layer counted as a death, R = m+1 - #active), in sequence.
#
# Run from the repository root, in an environment with tensorflow, torch/torchvision,
# transformers/datasets/pandas and gudhi (see README):
#     bash experiments/rerun_r2.sh                 # everything
#     bash experiments/rerun_r2.sh vit tables      # only some groups: resnet cardio coil vit tables
# Every step writes its own log under logs_r2/<timestamp>/; the script stops at the first error.
# The ltep runners also write their usual timestamped folders under results/<dataset>/;
# the ViT runs write to transformer_study/server_results_r2/<run>/.
set -euo pipefail

PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$ROOT/logs_r2/$STAMP
mkdir -p "$LOG"
GROUPS=${*:-resnet cardio coil vit tables}
VITB=aaraki/vit-base-patch16-224-in21k-finetuned-cifar10
VITS=MF21377197/vit-small-patch16-224-finetuned-Cifar10
N_STEP=0

step() {                       # step <name> <command...>; run from the current directory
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
want() { [[ " $GROUPS " == *" $1 "* ]]; }

{ echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)";
  git status --short 2>/dev/null || true; echo "python: $($PY -V 2>&1)"; echo "groups: $GROUPS"; } > "$LOG/env.txt"

if want resnet; then
    step resnet_family_guarded   env LTEP_LADDER=guarded  $PY -m ltep.datasets.resnet --all --seeds 5 --no-scaling
    step resnet_family_original  env LTEP_LADDER=original $PY -m ltep.datasets.resnet --all --seeds 5 --no-scaling
    step resnet_guard_sweep      env PYTHON="$PY" bash -c 'for F in 0.05 0.10 0.15 0.25 0.35 0.45 0.55; do
            echo "=== NOISE_FRAC=$F SPLIT_Q=0.5"
            LTEP_LADDER=guarded LTEP_NOISE_FRAC=$F LTEP_SPLIT_Q=0.5 $PYTHON -m ltep.datasets.resnet --seeds 3 --no-scaling 2>&1 | grep -E "^  -> ResNet"
        done
        for Q in 0.0 0.25 0.75; do
            echo "=== NOISE_FRAC=0.25 SPLIT_Q=$Q"
            LTEP_LADDER=guarded LTEP_NOISE_FRAC=0.25 LTEP_SPLIT_Q=$Q $PYTHON -m ltep.datasets.resnet --seeds 3 --no-scaling 2>&1 | grep -E "^  -> ResNet"
        done'
fi

if want cardio; then
    step cardio_iterative  $PY -m experiments.cardio --full --iterative --trials 5 \
        --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05
    step cardio_baselines  $PY -m experiments.cardio --full --baseline-trials --trials 5 --n-random 5 \
        --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05
fi

if want coil; then
    step coil_depth3       $PY -m experiments.coil100 --select-by-loop --objects 5 --enc-depth 3 \
        --bottleneck 32 --ae-width 256 --angles 24 --epochs 500
    step coil_collapse     $PY -m experiments.coil100 --collapse-ae --baselines --select-by-loop \
        --objects 5 --enc-depth 5 --bottleneck 32 --ae-width 256 --angles 24 --epochs 200 --seeds 5
fi

if want vit; then
    cd "$ROOT/transformer_study"
    OUT=server_results_r2
    step vitB_n200   $PY run.py --arch vit --subsamples 5 --clamp edge --ladder guarded --out $OUT/results_vit_guarded
    step vitB_n500   $PY run.py --arch vit --n 500 --subsamples 5 --clamp edge --ladder guarded --out $OUT/results_vitB_n500
    step vitB_n500_s2 $PY run.py --arch vit --n 500 --subsamples 5 --clamp edge --ladder guarded --read-stride 2 --skip-drop \
        --out $OUT/results_vitB_n500_s2
    step vitS_n200   $PY run.py --arch vit --model $VITS --subsamples 5 --clamp edge --ladder guarded --out $OUT/results_vitS_guarded
    step vitS_n500   $PY run.py --arch vit --model $VITS --n 500 --subsamples 5 --clamp edge --ladder guarded --out $OUT/results_vitS_n500
    cd "$ROOT"
fi

if want tables; then
    cd "$ROOT/transformer_study"
    step vit_tables  $PY tables_vit.py --root server_results_r2
    cd "$ROOT"
fi

echo "[$(date '+%F %T')] ALL DONE. Logs: $LOG" | tee -a "$LOG/progress.txt"
