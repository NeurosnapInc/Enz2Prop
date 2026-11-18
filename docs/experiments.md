# Ablations and metrics

Keep `configs/reference/d01.toml` fixed. New TOML files may extend it and override
declared fields. Unknown keys fail. Inheritance is resolved before execution;
cycles fail. The complete resolved configuration and differences are saved.

Examples in `configs/ablations/` are definitions only. No ablations were launched
while creating this repository. Each future campaign needs its own finite seeds,
endpoints, resource allocation and operation budget before execution.

## Explicit plans

An experiment plan lists every run, avoiding implicit expansion:

```json
{
  "reference": "../configs/reference/d01.toml",
  "runs": [
    {
      "id": "no-skips-km-seed0",
      "config": "../configs/ablations/no-global-skips.toml",
      "dataset": "/remote/data/km.json",
      "chemeleon": "/remote/assets/chemeleon_mp.pt",
      "seed": 0,
      "device": "cuda:0",
      "output": "/remote/runs/no-skips-km-seed0"
    }
  ]
}
```

Paths resolve relative to the plan. Resolve first, inspect the resulting receipt,
then execute on the allocated remote machine:

```bash
enz2prop plan /remote/plans/ablation.json /remote/plans/resolved.json
enz2prop run-plan /remote/plans/resolved.json --receipt /remote/plans/execution.json
```

Source hashes and dataset/asset hashes must still match. Duplicate run IDs/output
directories fail. Runs execute serially and stop on the first failure. No retries,
resumption, GPU provisioning, host leases or process supervision are hidden in the
runner. Use the existing external resource controller for those responsibilities.
Do not launch competing campaigns merely because a device has spare memory.

One run writes `run.json`, `model.json`, `history.json`, `counts.json`, `best.pt`,
`last.pt`, `best-val.json`, and either `COMPLETE.json` or `FAILED.json`.
`run.json` records the finite forward/backward/update caps before model construction.
Budgets include validation at each epoch plus one selected replay; TEST budget is0.
Every fit uses a fresh model/optimizer and the pinned public pretrained trunk.

## Add metrics

Implement a function accepting observed target and prediction sequences, returning
a finite number or `None` for an undefined statistic. Register it before invoking
the Python training/evaluation interface:

```python
from enz2prop.metrics import register_metric

def max_absolute_error(targets, predictions):
    return max(abs(y-p) for y, p in zip(targets, predictions))

register_metric("max_absolute_error", max_absolute_error, direction="min", version="1")
```

For built-ins usable directly from the CLI, register the function in `metrics.py`
and add tests. Increment the metric version when its meaning changes. Add its name
to `training.metrics` to report it. Checkpoint selection separately uses
`selection_metric` and `selection_mode`; changing those is an explicit training
ablation. Undefined selection statistics fail the run. Reporting an undefined R²
or Spearman produces JSON null, never fabricated zero or nonstandard NaN.

Masking is shared across metrics. Spearman uses average ranks for ties. Ensemble
means use Decimal precision50; built-in MAE/MSE/RMSE/R² receive an independent
Decimal50 check. Custom metrics need their own numerical validation tests.

## Compare

```bash
enz2prop compare /remote/results/reference-km-val.json /remote/results/ablation-km-val.json
```

Both files are compact outputs of `aggregate`. Comparison requires identical
endpoint, dataset identity, split, rows, labels and masks; shared metric definitions
must match. Deltas are candidate minus reference. Report all relevant metrics and
tradeoffs. Use validation for design/promotion; terminal results are reports only.
The initial repository does not automatically redesign, promote, sweep or select seeds.
