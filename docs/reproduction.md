# Checkpoints and ensembles

The released raw-input ensemble loads through `Predictor.from_checkpoint`. Verify its digest against [the reference manifest](../manifests/enz2prop.json). Training from the reference config writes one joint `best.pt` per seed with three scalers. To freeze new joint fits, list the same selected checkpoint once per endpoint for each seed. The freeze, evaluate and aggregate commands below accept those entries.

## Archived independent-endpoint weights

Selected pretrained weights are in the private Hugging Face repository
[Enz2Prop D01 weights](https://huggingface.co/dn-gh/EnzPred-D01).
Use the revision in `manifests/d01.json` when downloading on the execution machine:

```bash
hf download dn-gh/EnzPred-D01 --revision REVISION --local-dir /remote/models/Enz2Prop-D01
```

Load `/remote/models/Enz2Prop-D01/ensemble.json` with `Predictor.from_manifest`.
All 30 checkpoint paths are relative. Each bundle includes its endpoint scaler
and fine-tuned CheMeleon weights; cached ESM2 features remain external.

## Portable bundles

New `best.pt`/`last.pt` bundles embed schema version, full model state, resolved
model/training configuration, endpoint, TRAIN scaler, CheMeleon hyperparameters,
selection information and source/input/runtime provenance. They load with
`weights_only=True` and strict state dictionaries. Loading requires the expected
SHA256. Inference needs neither optimizer state nor historical pod paths.

## Freeze and terminal evaluation

Create a selection spec listing every intended endpoint/seed/checkpoint. Example
below illustrates the schema with two seeds, not the full D01 selection. The
historical full D01 ensemble uses all three endpoints and seeds0..90 by10.

```json
{
  "dataset_id": "the-exact-release-id",
  "endpoints": ["km"], "seeds": [0, 10],
  "members": [
    {"endpoint": "km", "seed": 0, "checkpoint": {"path": "/remote/bundles/km-seed0.pt", "sha256": "actual-sha256"}},
    {"endpoint": "km", "seed": 10, "checkpoint": {"path": "/remote/bundles/km-seed10.pt", "sha256": "actual-sha256"}}
  ]
}
```

```bash
uv run --locked enz2prop freeze /remote/specs/selection.json /remote/ensembles/frozen.json
uv run --locked enz2prop evaluate --checkpoint /remote/bundles/km-seed0.pt --sha256 ACTUAL_SHA256 \
  --dataset /remote/data/km.json --split test --device cuda:0 \
  --frozen-manifest /remote/ensembles/frozen.json --output /remote/predictions/km-seed0-test.json
```

Freeze checks exact membership, endpoint/seed identity, common recipe and scaler,
and writes exact uniform1/N weights. TEST/OOD evaluation requires membership in a
frozen manifest before reading those labels. Evaluate each selected member using
its hash and then pass all saved prediction files to aggregation:

```bash
uv run --locked enz2prop aggregate --manifest /remote/ensembles/frozen.json --endpoint km \
  --output /remote/results/km-test.json \
  /remote/predictions/km-seed0-test.json /remote/predictions/km-seed10-test.json
```

For validation, aggregate each training run's existing `best-val.json`; no new
validation inference is necessary. Aggregation validates every row/label/mask,
requires exactly one vector per selected checkpoint, averages log predictions,
and writes compact metrics plus an audit and input hashes. It does not average
member metrics or derive efficiency from Km and kcat.
