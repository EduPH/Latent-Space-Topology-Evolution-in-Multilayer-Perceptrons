#!/bin/bash
# Sensitivity of the ResNet reading to the two guard thresholds (proofs supplement, sweep table).
# Run from the repository root (PyTorch environment):  bash experiments/sweep_guards.sh | tee sweep_guards.log
for F in 0.05 0.10 0.15 0.25 0.35 0.45 0.55; do
  echo "=== NOISE_FRAC=$F SPLIT_Q=0.5"
  LTEP_LADDER=guarded LTEP_NOISE_FRAC=$F LTEP_SPLIT_Q=0.5 python -m ltep.datasets.resnet --seeds 3 2>&1 | grep -E "^  -> ResNet"
done
for Q in 0.0 0.25 0.75; do
  echo "=== NOISE_FRAC=0.25 SPLIT_Q=$Q"
  LTEP_LADDER=guarded LTEP_NOISE_FRAC=0.25 LTEP_SPLIT_Q=$Q python -m ltep.datasets.resnet --seeds 3 2>&1 | grep -E "^  -> ResNet"
done
echo SWEEP DONE
