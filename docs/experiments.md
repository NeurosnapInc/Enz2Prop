# Ablations and metrics

Use [the reference joint model](../configs/reference/enz2prop.toml) and its [15 ablations](../configs/ablations/joint) for the measured encoder and architecture comparisons. The train command takes a dataset directory containing the three endpoint manifests. Explicit joint plans use this directory for `dataset` and omit the molecule checkpoint field.

## Archived independent-endpoint recipes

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
uv run --locked enz2prop plan /remote/plans/ablation.json /remote/plans/resolved.json
uv run --locked enz2prop run-plan /remote/plans/resolved.json --receipt /remote/plans/execution.json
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
uv run --locked enz2prop compare /remote/results/reference-km-val.json /remote/results/ablation-km-val.json
```

Both files are compact outputs of `aggregate`. Comparison requires identical
endpoint, dataset identity, split, rows, labels and masks; shared metric definitions
must match. Deltas are candidate minus reference. Report all relevant metrics and
tradeoffs. Use validation for design/promotion; terminal results are reports only.
The initial repository does not automatically redesign, promote, sweep or select seeds.

## ESM Cambrian 600M

Use `configs/ablations/esmc-600m.toml` to replace the frozen ESM2 residue
encoder. Both local blocks, both atom–residue exchange blocks, the global
skip connections, and the training recipe follow D01. The protein input
projections accept 1,152 channels. Install the `esmc` optional dependency
on the execution host to prepare the features.

```bash
uv run --locked --extra esmc python scripts/cache_esmc.py /remote/data/manifests /remote/encoder /remote/esmc-cache
```

Supply the local snapshot of `biohub/ESMC-600M` at revision
`5e366569e675ad5ae3512f66bf0b53ffe80ee83e`. The command checks the model
weight digest and sequence identities, encodes the first 1,023 residues in
BF16, and saves the final normalized residue states in FP32. Use the generated
endpoint manifests for training. Compare equal-weight ensembles with seeds
0, 10, and 20 on matched validation rows using MAE, RMSE, R², and Spearman.

## Cached KERMT atom embeddings

The `configs/ablations/esmc-kermt.toml` member consumes frozen ESM Cambrian
600M residues and frozen NV-KERMT-70M-v2 atom states. It retains both original
256-wide, four-head bidirectional exchange blocks, both local protein blocks,
the global skips, and the D01 readout. KERMT runs separately on each molecule
with its released RDKit graph settings. The arithmetic mean of its atom-from-atom
and atom-from-bond states gives one 800-dimensional vector per real atom.
The trainable checkpoint contains the two input projections, interaction network,
skips and readout. Each encoder can be shared across members.

On the execution host, put NVIDIA's KERMT v2.0.0 source and its extraction
dependencies on the Python path. Supply the published v2 checkpoint to
`python scripts/cache_kermt.py ESMC_MANIFEST_DIR KERMT_CHECKPOINT OUTPUT_DIR`.
Use the output endpoint manifests and the same checkpoint with
`enz2prop train --molecule-checkpoint ...`. Model weights stay on the execution
host. The run uses FP32 and full batches of 32, including the final short batch.
The campaign verifies each frozen bank once, uploads both in contiguous slabs,
and reuses their device-resident tensors across all nine fits. The trainer writes completed batch counts to `progress.json`.

The width ablation uses `configs/ablations/esmc-kermt-width64.toml` and the
same published train/validation memberships as the 256-wide model. Train
seeds 0, 10, and 20 once for each endpoint, then average their validation
predictions with equal weights. Compare against the saved 256-wide KERMT and
D01 three-member results. The three seeds measure initialization variability
on this one split.

## Shared first exchange

This variant trains one network per seed for all three endpoints. It shares the
first atom–residue exchange and gives each endpoint its own second exchange,
global skips and scalar readout. The three endpoints have equal weight in the
training loss. Each seed contributes one checkpoint, selected by the lowest
mean validation MAE across endpoints, with the earliest epoch breaking ties.

For inference, use the exported ensemble checkpoint on a host with the harness,
the `esmc` dependency, KERMT v2.0.0 and its RDKit dependencies installed.
The checkpoint contains both encoders, the tokenizer, the three trained networks
and their target scalers. Pass a raw protein sequence and substrate SMILES to
get the three ensemble predictions in log10 units.

```bash
uv run --locked --extra inference python -m enz2prop.joint_inference "$CHECKPOINT" "$PROTEIN_SEQUENCE" "$SUBSTRATE_SMILES" --device cuda
```
