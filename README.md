# AO Prediction Experiment Loop

Run the full regression experiment pipeline (both datasets, log-target training) with:

```bash
make experiment
```

This writes artifacts to `runs/<timestamp>/` with per-dataset folders (`baseline/`, `x/`) and a `comparison.md` summary.
