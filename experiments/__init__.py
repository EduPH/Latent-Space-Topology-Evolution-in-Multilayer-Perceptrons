"""Per-dataset experiments. Each module = data loading + that dataset's PARAMS
block + run logic, built on the shared `ltep` core. Run from the repo root:

    python -m experiments.cardio --full
    python -m experiments.coil100 --select-by-loop --objects 5
    python -m experiments.circles
"""
