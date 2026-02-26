# AO Prediction Experiment Loop

Run the full regression experiment pipeline (both datasets, log-target training) with:

```bash
make experiment
```

This writes artifacts to `runs/<timestamp>/` with per-dataset folders (`baseline/`, `x/`) and a `comparison.md` summary.

Run RidgeCV-only mode (single run folder with OOF metrics, final model, and coefficient feature-importance artifacts) with:

```bash
PYTHONPATH=. python scripts/run_ridge.py
```

Run GradientBoosting-only grid-search mode (logs full GB config leaderboard, saves best model, OOF diagnostics, and both tree/permutation feature importance) with:

```bash
PYTHONPATH=. python scripts/run_experiment.py --model gb
```
